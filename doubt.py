"""Experiment 32. Test uncertain passage predictions under noisy readings and rule changes."""
import csv
import random
from dataclasses import dataclass

import numpy as np

from causes import (ALL, OUTPUT, FEATURES, VALUES, HYPOTHESES, pattern, ROOT, pg, watch,
                    BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE)

PILOT, RUNS, LENGTH = 16, 128, 96
BUDGET, WINDOW, HOLD = 24, 20, 3
NOISE, HAZARD, TRUST = .10, .01, .80
MODES = ('adaptive', 'periodic', 'random_probe', 'no_probe', 'static', 'hard', 'fast')
MATRIX = np.array(OUTPUT, dtype=float)
FRESH = np.full(len(ALL), 1/len(ALL))


@dataclass(frozen=True)
class Stream:
    first: int
    second: int
    pivot: int
    inputs: tuple
    flips: tuple
    extra_flips: tuple
    random_queries: tuple

    def rule(self, tick):
        return self.first if tick < self.pivot else self.second


def generate(rep, changed):
    rng = random.Random(32000000+rep)
    a, b = rng.sample(ALL, 2)
    return Stream(a, b if changed else a, rng.randrange(40, 57),
                  tuple(rng.choice(VALUES) for _ in range(LENGTH)),
                  tuple(rng.random() < NOISE for _ in range(LENGTH)),
                  tuple(rng.random() < NOISE for _ in range(LENGTH)),
                  tuple(rng.choice(VALUES) for _ in range(LENGTH)))


def project(weights):
    return np.einsum('i,ij->j', weights, MATRIX).round(12)


def update(weights, x, y, hard=False):
    match = MATRIX[:, x] == y
    if hard:
        posterior = weights*match
        if not posterior.any():
            posterior = FRESH*match
    else:
        posterior = weights*np.where(match, 1-NOISE, NOISE)
    return posterior/posterior.sum()


class Learner:
    """Only observations and the round number are visible to the learner."""
    def __init__(self, mode):
        self.mode = mode
        self.weights = FRESH.copy()
        self.used = 0
        self.accepted = None

    def predict(self):
        rate = 0 if self.mode in ('hard', 'static') else (.10 if self.mode == 'fast' else HAZARD)
        self.weights = (1-rate)*self.weights+rate*FRESH
        return project(self.weights)

    def observe(self, x, y):
        self.weights = update(self.weights, x, y, self.mode == 'hard')

    def query(self, tick, random_x):
        if self.used >= BUDGET or self.mode == 'no_probe':
            return None
        if self.mode == 'periodic':
            if tick % (LENGTH//BUDGET):
                return None
        elif self.weights.max() >= TRUST:
            return None
        self.used += 1
        if self.mode == 'random_probe':
            return random_x
        return int(np.argmin(abs(project(self.weights)-.5)))

    def commit(self):
        top = int(self.weights.argmax())
        revision = False
        if self.weights[top] >= TRUST:
            revision = self.accepted is not None and self.accepted != top
            self.accepted = top
        return top, revision


@dataclass(frozen=True)
class Round:
    x: int
    actual: int
    reading: int
    prediction: float
    probe: int | None
    response: int | None
    after: float
    top: int
    mass: float
    accepted: int | None
    revised: bool
    accuracy: float
    brier: float
    used: int

    @property
    def confidence(self):
        return max(self.prediction, 1-self.prediction)

    @property
    def correct(self):
        return (self.prediction > .5) == self.actual

    @property
    def flagged(self):
        return (self.after > .5) != self.reading


def simulate(stream, mode):
    learner = Learner(mode)
    trace = []
    for tick, x in enumerate(stream.inputs):
        truth = OUTPUT[stream.rule(tick)]
        actual = truth[x]
        reading = actual ^ stream.flips[tick]
        probs = learner.predict()
        learner.observe(x, reading)
        probe = learner.query(tick, stream.random_queries[tick])
        response = None
        if probe is not None:
            response = truth[probe] ^ stream.extra_flips[tick]
            learner.observe(probe, response)
        top, revised = learner.commit()
        trace.append(Round(x, actual, reading, float(probs[x]), probe, response,
                           round(float(learner.weights @ MATRIX[:, x]), 12), top,
                           float(learner.weights[top]), learner.accepted, revised,
                           float(np.mean((probs > .5) == MATRIX[stream.rule(tick)])),
                           float(np.mean((probs-MATRIX[stream.rule(tick)])**2)), learner.used))
    return trace


def recovery(stream, trace):
    # First confirmation after HOLD consecutive high-confidence rounds.
    streak = 0
    for delay, r in enumerate(trace[stream.pivot:stream.pivot+WINDOW], 1):
        streak = streak+1 if r.top == stream.second and r.mass >= TRUST else 0
        if streak == HOLD:
            return delay
    return WINDOW+1


def summary(rep, mode, stream, trace):
    changed = stream.first != stream.second
    delay = recovery(stream, trace) if changed else None
    window = trace[stream.pivot:stream.pivot+WINDOW]
    return dict(rep=rep, mode=mode, changed=int(changed), pivot=stream.pivot+1,
                first=stream.first, second=stream.second, probes=trace[-1].used,
                correct=sum(r.correct for r in trace),
                accuracy=round(sum(r.accuracy for r in trace)/len(trace), 8),
                brier=round(sum(r.brier for r in trace)/len(trace), 8),
                window_accuracy=round(sum(r.accuracy for r in window)/len(window), 8),
                recovered=int(delay <= WINDOW) if changed else '', delay=delay if changed else '',
                revisions=sum(r.revised for r in trace),
                false_revisions=sum(r.revised and r.accepted != stream.rule(i)
                                    for i, r in enumerate(trace)),
                noisy=sum(stream.flips), flagged=sum(r.flagged for r in trace),
                detected=sum(r.flagged and r.reading != r.actual for r in trace),
                window_clean=sum(r.reading == r.actual for r in window),
                window_false_flags=sum(r.flagged and r.reading == r.actual for r in window),
                last_rule=int(trace[-1].top == stream.second))


def record(rep, changed, stream, trace):
    for i, r in enumerate(trace):
        yield dict(rep=rep, changed=int(changed), step=i+1, rule=stream.rule(i),
                   profile=pattern(r.x), truth=r.actual, reading=r.reading,
                   before_b=round(r.prediction, 8), after_b=round(r.after, 8),
                   probe=pattern(r.probe) if r.probe is not None else '', response=r.response,
                   top=r.top, mass=round(r.mass, 8), accepted=r.accepted,
                   revised=int(r.revised), flagged=int(r.flagged), probes=r.used)


def calibration(data):
    for (changed, mode, bucket), (count, confidence, correct) in sorted(data.items()):
        if count:
            yield dict(changed=changed, mode=mode, lower=bucket/10, upper=(bucket+1)/10,
                       count=count, confidence=round(confidence/count, 8),
                       accuracy=round(correct/count, 8))


def comparisons(rows, runs):
    draws = np.random.default_rng(3200).integers(runs, size=(10000, runs))
    for changed in (0, 1):
        groups = {m: [r for r in rows if r['changed'] == changed and r['mode'] == m]
                  for m in MODES}
        metrics = ['accuracy', 'brier', 'probes', 'window_accuracy', 'false_revisions']
        if changed:
            metrics.extend(('recovered', 'delay'))
        for key in metrics:
            for m in MODES[1:]:
                diff = np.array([a[key]-b[key] for a, b in zip(groups['adaptive'], groups[m])])
                lo, hi = np.quantile(diff[draws].mean(axis=1), (.025, .975))
                yield dict(changed=changed, left='adaptive', right=m, metric=key,
                           difference=round(diff.mean(), 8), low95=round(lo, 8),
                           high95=round(hi, 8))


def benchmark(start=PILOT, runs=RUNS, write=True):
    rows, logs, counts = [], [], {}
    for rep in range(start, start+runs):
        for changed in (0, 1):
            stream = generate(rep, changed)
            for mode in MODES:
                trace = simulate(stream, mode)
                rows.append(summary(rep, mode, stream, trace))
                if mode == 'adaptive':
                    logs.extend(record(rep, changed, stream, trace))
                for r in trace:
                    item = counts.setdefault((changed, mode, min(9, int(r.confidence*10))), [0, 0., 0])
                    item[0] += 1
                    item[1] += r.confidence
                    item[2] += r.correct
    paired = list(comparisons(rows, runs))
    bins = list(calibration(counts))
    if write:
        for name, batch in [('doubt', rows), ('doubt_trace', logs),
                            ('doubt_pairs', paired), ('doubt_calibration', bins)]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(batch[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(batch)
    for changed in (0, 1):
        for m in MODES:
            batch = [r for r in rows if r['changed'] == changed and r['mode'] == m]
            keys = ['probes', 'accuracy', 'brier', 'window_accuracy', 'false_revisions']
            if changed:
                keys += ['recovered', 'delay']
            print(changed, m, *(f'{k}={np.mean([r[k] for r in batch]):.4f}' for k in keys))
    return rows, logs, paired, bins


SIZE = (1140, 760)
TITLES = ('Adaptive checks', 'Fixed schedule', 'Random checks', 'No extra checks',
          'Fixed world', 'Strict elimination', 'Fast forgetting')


def rule_name(index):
    if index is None:
        return 'None'
    h = HYPOTHESES[index]
    return f'#{index}   '+(' + '.join(FEATURES[j] for j in h.features) or 'Constant')


def panel(screen, rep, mode, stream, trace, tick, paused):
    screen.fill(BG)
    r = trace[tick]
    visible = trace[:tick+1]
    shifted = stream.first != stream.second and tick >= stream.pivot

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, w, h, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, w, h), border_radius=radius)

    def prob(x, y, p):
        label(x, y, f'{"B" if p > .5 else "A"}    {max(p, 1-p):.1%}', BLUE if p > .5 else MINT, 29)

    label(26, 19, 'NEUROCATCH    /    32', MINT, 21)
    label(26, 45, 'Uncertain readings', INK, 35)
    label(351, 19, f'PAIR   {rep-PILOT+1:03d}     /     {"CHANGING" if stream.first != stream.second else "STABLE"}', MUTED, 19)
    label(351, 46, TITLES[MODES.index(mode)], GOLD, 28)
    label(700, 19, 'ROUND', MUTED, 19)
    label(700, 46, f'{tick+1:02d}  /  {LENGTH}', INK, 28)
    label(914, 19, 'EXTRA CHECKS', MUTED, 19)
    label(914, 46, f'{r.used:02d}  /  {BUDGET}', BLUE, 28)

    box(25, 100, 653, 255)
    label(47, 121, 'CURRENT SIGNAL', INK, 21)
    label(303, 121, 'Ring   Bars   Dot   Arc   Tile   Wave', MUTED, 18)
    label(541, 121, pattern(r.x), GOLD, 20)
    for x, title in ((47, 'FORECAST'), (255, 'READING'), (460, 'AFTER CHECKS')):
        label(x, 170, title, MUTED, 19)
    prob(47, 199, r.prediction)
    label(255, 199, 'AB'[r.reading], (MINT, BLUE)[r.reading], 29)
    prob(460, 199, r.after)
    pg.draw.line(screen, (57, 74, 97), (46, 246), (656, 246))
    label(47, 265, 'Sensor error suspected' if r.flagged else 'Reading accepted',
          PINK if r.flagged else MINT, 21)
    label(47, 304, 'Extra check skipped' if r.probe is None else
          f'Extra check    {pattern(r.probe)}    /    {"AB"[r.response]}', BLUE, 21)
    label(403, 265, 'OBSERVER ONLY', MUTED, 18)
    label(403, 304, f'Actual   {"AB"[r.actual]}    /    Rule #{stream.rule(tick)}', INK, 21)

    box(693, 100, 422, 255)
    label(715, 121, 'LEADING RULE', MUTED, 19)
    label(715, 151, rule_name(r.top), INK, 25)
    label(1005, 151, f'{r.mass:.1%}', GOLD, 24)
    box(715, 193, 375, 10, BG, 5)
    box(715, 193, max(3, round(375*r.mass)), 10, MINT if r.mass >= TRUST else GOLD, 5)
    pg.draw.line(screen, INK, (1015, 188), (1015, 208), 2)
    label(715, 228, 'LAST RULE ABOVE 80%', MUTED, 19)
    label(715, 254, rule_name(r.accepted), INK, 24)
    if r.revised:
        note = f'Revised from #{trace[tick-1].accepted} to #{r.accepted}'
    else:
        note = 'Below threshold' if r.mass < TRUST else 'Above threshold'
    label(715, 305, note, GOLD if r.revised else MUTED, 22)

    box(25, 371, 1090, 295)
    label(47, 391, 'RULE CONFIDENCE', MINT, 20)
    label(255, 391, 'FORECAST ACCURACY ON ALL 64 SETTINGS', BLUE, 19)
    label(738, 391, f'Actual change in round {stream.pivot+1}' if shifted else 'No change observed yet',
          PINK if shifted else MUTED, 19)
    label(1010, 391, 'Paused' if paused else 'End' if tick == LENGTH-1 else 'Playing', INK, 18)
    def xpos(i):
        return 128+i*10
    def ypos(value):
        return 568-round(value*126)
    for value in (0, .5, .8, 1):
        y = ypos(value)
        label(50, y-6, f'{value:.0%}', GOLD if value == TRUST else MUTED, 17)
        pg.draw.line(screen, (80, 78, 69) if value == TRUST else (52, 67, 87),
                     (119, y), (1090, y))
    if shifted:
        x = xpos(stream.pivot)
        pg.draw.line(screen, PINK, (x, 425), (x, 620), 2)
    for attr, color in [('accuracy', BLUE), ('mass', MINT)]:
        points = [(xpos(i), ypos(getattr(t, attr))) for i, t in enumerate(visible)]
        if len(points) > 1:
            pg.draw.lines(screen, color, False, points, 2)
        pg.draw.circle(screen, color, points[-1], 4)
    label(49, 587, 'Checks', GOLD, 17)
    label(49, 610, 'Noise', PINK, 17)
    for i, t in enumerate(visible):
        if t.probe is not None:
            box(xpos(i)-3, 588, 6, 10, GOLD, 2)
        if t.reading != t.actual:
            pg.draw.circle(screen, PINK, (xpos(i), 616), 3)
    for i in (0, 15, 31, 47, 63, 79, 95):
        label(xpos(i), 644, i+1, MUTED, 18, True)
    label(26, 688, 'D   Revision demo      C   Stable / changing      M   Method      LEFT / RIGHT   Pair      J   Comparison point', INK, 21)
    label(26, 722, 'SPACE   Pause / play      B / N   Previous / next round      R   Replay      ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Uncertain readings')
    rep, changed, mode = PILOT, True, 'adaptive'
    stream = generate(rep, changed)
    trace = simulate(stream, mode)
    tick, paused = 0, False
    last = pg.time.get_ticks()
    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return
            if event.type != pg.KEYDOWN:
                continue
            key = event.key
            if key == pg.K_ESCAPE:
                return
            if key == pg.K_SPACE:
                paused = not paused
            if key in (pg.K_n, pg.K_b):
                tick = max(0, min(LENGTH-1, tick+(1 if key == pg.K_n else -1)))
                paused = True
            if key == pg.K_j:
                tick, paused = stream.pivot, True
            if key == pg.K_r:
                tick, paused = 0, False
            if key in (pg.K_d, pg.K_c, pg.K_m, pg.K_LEFT, pg.K_RIGHT):
                if key == pg.K_d:
                    rep, changed, mode, tick, paused = PILOT, True, 'adaptive', 59, True
                if key == pg.K_c:
                    changed = not changed
                if key == pg.K_m:
                    mode = MODES[(MODES.index(mode)+1) % len(MODES)]
                if key in (pg.K_LEFT, pg.K_RIGHT):
                    rep = PILOT+(rep-PILOT+(1 if key == pg.K_RIGHT else -1)) % RUNS
                stream = generate(rep, changed)
                trace = simulate(stream, mode)
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 350:
            tick = min(LENGTH-1, tick+1)
            last = now
        panel(screen, rep, mode, stream, trace, tick, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
