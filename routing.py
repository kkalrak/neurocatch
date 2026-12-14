"""Experiment 37. Allocate a fixed budget across concurrent prediction tasks."""
import csv
import random
import sys
from dataclasses import dataclass
from itertools import combinations
from statistics import median
from time import perf_counter_ns

import numpy as np

import wiring as net
from wiring import s, MATRIX, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

PILOT, RUNS, OFFSET = 8, 64, 3700
BASE, EXTRA, QUOTA = 4, (1, 5), 4
TRIO = (BASE,)+EXTRA
ROUTES = ('difficulty', 'learned', 'risk', 'uncertain', 'recent', 'random', 'rotation', 'reverse',
          'quota2', 'quota6')
MODES = ROUTES+('fixed_two', 'base', 'trio', 'six')


@dataclass(frozen=True)
class Signals:
    forecast: np.ndarray
    likelihood: np.ndarray
    uncertainty: np.ndarray
    errors: np.ndarray
    features: np.ndarray


def screen_tasks(inputs, readings):
    # This learner runs independently on each task. Store its forecast before
    # the reading, and shift the error history by one round for routing.
    p, likelihood = net.sources(inputs, readings, (BASE,))[BASE]
    u = 1-2*abs(p-.5)
    losses = (p-readings)**2
    errors = np.zeros_like(losses)
    errors[:, 0] = .25
    for i in range(1, inputs.shape[1]):
        errors[:, i] = .875*errors[:, i-1]+.125*losses[:, i-1]
    e = errors
    features = np.stack([u, e, u*e, u*u, e*e], axis=2)
    return Signals(p, likelihood, u, e, features)


def priority(core, mode, coef, lottery):
    if mode in ('learned', 'risk'):
        return core.features @ coef[int(mode == 'risk')]
    if mode == 'uncertain':
        return core.uncertainty
    if mode == 'recent':
        return core.errors
    if mode == 'random':
        return lottery
    if mode == 'rotation':
        i, tick = np.indices(core.forecast.shape)
        return ((i+tick) % len(i)).astype(float)
    if mode in ('difficulty', 'reverse', 'quota2', 'quota6'):
        score = core.uncertainty+2*core.errors
        return -score if mode == 'reverse' else score
    raise ValueError(mode)


def route(core, mode, coef, lottery, quota):
    scores = priority(core, mode, coef, lottery)
    if not 0 <= quota <= len(scores):
        raise ValueError('Invalid quota')
    # Random tie-breaking is independent of task order and future feedback.
    return np.lexsort((lottery, -scores), axis=0)[:quota]


def assist(core, inputs, readings, selected):
    """Run two extra learners only for the selected rows. No catch-up readings."""
    size, length = inputs.shape
    state = np.full((size, len(EXTRA), len(s.ALL)), 1/len(s.ALL))
    rates = s.RATES[list(EXTRA)]
    noise = s.NOISE[list(EXTRA), None]
    previous = np.full(size, -1)
    count = np.zeros(size, dtype=int)
    costs = np.zeros((size, net.WINDOW, len(TRIO)))
    total = np.zeros((size, len(TRIO)))
    p, likelihood = core.forecast.copy(), core.likelihood.copy()
    if not len(selected):
        return p, likelihood
    for tick, ids in enumerate(selected.T):
        gap = tick-previous[ids]
        keep = ((1-rates)**gap[:, None])[:, :, None]
        weights = state[ids]*keep+(1-keep)/len(s.ALL)
        possible = MATRIX[:, inputs[ids, tick]].T
        extra = np.einsum('bph,bh->bp', weights, possible).round(12)
        blend = s.mix(total[ids], 1.)
        p[ids, tick] = blend[:, 0]*p[ids, tick]+(blend[:, 1:]*extra).sum(axis=1)
        # Only now may the selected learners consume the current reading.
        correct = possible == readings[ids, tick, None]
        weights *= np.where(correct[:, None, :], 1-noise, noise)
        normalizer = weights.sum(axis=2)
        state[ids] = weights/normalizer[:, :, None]
        probs = np.column_stack((core.likelihood[ids, tick], normalizer))
        likelihood[ids, tick] = (blend*probs).sum(axis=1)
        # Compare all three learners on the last 12 *shared* observations.
        slot = count[ids] % net.WINDOW
        new_cost = -np.log(probs)
        total[ids] += new_cost-costs[ids, slot]
        costs[ids, slot] = new_cost
        count[ids] += 1
        previous[ids] = tick
    return p.round(12), likelihood


def mask(shape, selected):
    flags = np.zeros(shape, dtype=bool)
    np.put_along_axis(flags, selected, True, axis=0)
    return flags


def fit(rep, inputs, readings):
    core = screen_tasks(inputs, readings)
    lottery = np.random.default_rng([3701, rep]).random(inputs.shape)
    ids = route(core, 'random', None, lottery, len(inputs)//2)
    _, joint = assist(core, inputs, readings, ids)
    granted = mask(inputs.shape, ids)
    # The target is the gain in sensor log likelihood, never the clean label.
    x = core.features[granted]
    gain = np.log(joint[granted]/core.likelihood[granted])
    x = x-x.mean(axis=0)
    risk = ((core.forecast-readings)**2)[granted]
    targets = np.column_stack([gain-gain.mean(), risk-risk.mean()])
    coef = np.linalg.solve(x.T@x+.001*len(x)*np.eye(x.shape[1]), x.T@targets).T
    signals = net.sources(inputs, readings, net.ALL)
    def cost(pair):
        _, prob = net.merge('recent', [signals[i] for i in pair])
        return -np.log(prob).mean()
    return coef, min(combinations(net.ALL, 2), key=cost)


def predict(mode, inputs, readings, coef, pair, lottery):
    if mode in ROUTES:
        core = screen_tasks(inputs, readings)
        ids = route(core, mode, coef, lottery, {'quota2': 2, 'quota6': 6}.get(mode, QUOTA))
        pred, _ = assist(core, inputs, readings, ids)
        return pred, mask(inputs.shape, ids)
    group = {'base': (BASE,), 'fixed_two': pair, 'trio': TRIO, 'six': net.ALL}[mode]
    pred = net.execute(net.graph('recent', group), inputs, readings)
    return pred, np.full(inputs.shape, mode == 'trio', dtype=bool)


def prepare(rep):
    train = s.generate(OFFSET+rep, True)
    coef, pair = fit(rep, train.inputs, train.readings)
    test = s.generate(OFFSET+rep, False)
    lottery = np.random.default_rng([3702, rep]).random(test.inputs.shape)
    return test, coef, pair, lottery


def run(rep):
    data, coef, pair, lottery = prepare(rep)
    truth = MATRIX[data.rules, data.inputs]
    core = screen_tasks(data.inputs, data.readings)
    score = priority(core, 'difficulty', coef, lottery)
    rows, trace = [], []
    for mode in MODES:
        pred, flags = predict(mode, data.inputs, data.readings, coef, pair, lottery)
        for case, (first, second) in enumerate(data.regimes):
            p, y, on = pred[case], truth[case], flags[case]
            loss = (p-y)**2
            calls = {'fixed_two': 2, 'base': 1, 'trio': 3, 'six': 6}.get(mode)
            work = calls*s.LENGTH if calls else s.LENGTH+len(EXTRA)*int(on.sum())
            rows.append(dict(rep=rep, case=case, group=s.GROUPS[int(first != second)], mode=mode,
                             first=s.WORLDS[first], second=s.WORLDS[second], calls=work,
                             grants=int(on.sum()) if mode in ROUTES else '',
                             pair='-'.join(map(str, pair)) if mode == 'fixed_two' else '',
                             brier=round(loss.mean(), 8), accuracy=round(((p > .5) == y).mean(), 8),
                             transition=round(loss[s.HALF:s.HALF+16].mean(), 8),
                             late=round(loss[-16:].mean(), 8)))
            if mode == 'difficulty':
                for i in range(s.LENGTH):
                    trace.append(dict(rep=rep, case=case, step=i+1, extra=int(on[i]),
                                      priority=round(score[case, i], 8), base=round(core.forecast[case, i], 8),
                                      error_history=round(core.errors[case, i], 8), result=round(p[i], 8),
                                      reading=data.readings[case, i], truth=int(y[i])))
    return rows, trace


def comparisons(rows, runs):
    draws = np.random.default_rng(3700).integers(runs, size=(10000, runs))
    for group in ('all',)+s.GROUPS:
        subset = [r for r in rows if group == 'all' or r['group'] == group]
        by_mode = {m: [r for r in subset if r['mode'] == m] for m in MODES}
        for metric in ('brier', 'accuracy', 'transition', 'late'):
            for mode in MODES[1:]:
                diff = np.array([a[metric]-b[metric] for a, b in zip(by_mode['difficulty'], by_mode[mode])])
                means = diff.reshape(runs, -1).mean(axis=1)
                lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
                yield dict(group=group, metric=metric, left='difficulty', right=mode, difference=round(means.mean(), 8),
                           low95=round(lo, 8), high95=round(hi, 8),
                           lower=int(sum(diff < 0)), equal=int(sum(diff == 0)), higher=int(sum(diff > 0)))


def benchmark(start=PILOT, runs=RUNS, write=True):
    rows, trace = [], []
    for rep in range(start, start+runs):
        data, steps = run(rep)
        rows.extend(data)
        trace.extend(steps)
    pairs = list(comparisons(rows, runs))
    if write:
        for name, batch in [('routing', rows), ('routing_trace', trace), ('routing_pairs', pairs)]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(batch[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(batch)
    for m in MODES:
        subset = [r for r in rows if r['mode'] == m]
        print(m, *(f"{k}={np.mean([r[k] for r in subset]):.5f}"
                   for k in ('brier', 'accuracy', 'calls')))
    return rows, trace, pairs


def timing():
    """Benchmark routing plus all active predictions and updates on eight streams."""
    methods = ('difficulty', 'random', 'fixed_two', 'base', 'trio', 'six')
    records = []
    for rep in range(PILOT, PILOT+RUNS):
        data, coef, pair, lottery = prepare(rep)
        samples = {m: [] for m in methods}
        order = list(methods)
        rng = random.Random(3700+rep)
        for i in range(8):
            rng.shuffle(order)
            for mode in order:
                start = perf_counter_ns()
                predict(mode, data.inputs, data.readings, coef, pair, lottery)
                ns = perf_counter_ns()-start
                if i:
                    samples[mode].append(ns)
        for m in methods:
            records.append(dict(rep=rep, mode=m, tasks=s.TEST, rounds=s.LENGTH, repeats=7,
                                median_ms=median(samples[m])/1e6))
    with open(ROOT/'routing_timing.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    for m in methods:
        print(m, median(r['median_ms'] for r in records if r['mode'] == m), 'ms')


SIZE = (1152, 780)
TITLES = ('Difficulty', 'Learned gain', 'Learned risk', 'Uncertainty', 'Recent errors',
          'Random', 'Rotation', 'Easy first', 'Difficulty / 2', 'Difficulty / 6')


def replay(rep, mode):
    data, coef, pair, lottery = prepare(rep)
    core = screen_tasks(data.inputs, data.readings)
    scores = priority(core, mode, coef, lottery)
    predictions, flags = predict(mode, data.inputs, data.readings, coef, pair, lottery)
    truth = MATRIX[data.rules, data.inputs]
    return core, scores, predictions, flags, truth


def panel(screen, episode, rep, mode, tick, paused):
    screen.fill(BG)
    core, scores, predictions, flags, truth = episode
    active = flags[:, tick]
    count = int(active.sum())

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    def carrier(p):
        return 'B' if p > .5 else 'A'

    def risk(p):
        return np.mean((p[:, :tick+1]-truth[:, :tick+1])**2)

    label(26, 19, 'NEUROCATCH    /    37', MINT, 21)
    label(26, 46, 'Conditional compute', INK, 35)
    label(361, 19, f'SET   {rep-PILOT+1:02d}', MUTED, 19)
    label(361, 46, TITLES[ROUTES.index(mode)], GOLD, 28)
    label(632, 19, 'ROUND', MUTED, 19)
    label(632, 46, f'{tick+1:02d}   /   {s.LENGTH}', INK, 26)
    label(810, 19, 'ASSISTED', MUTED, 19)
    label(810, 46, f'{count}  of  8', MINT, 26)
    label(982, 19, 'UPDATES', MUTED, 19)
    label(982, 46, f'{8+2*count}  /  24', BLUE, 26)

    box(25, 100, 756, 461)
    label(47, 122, 'LIVE ALLOCATION', INK, 20)
    label(304, 122, 'Base and final columns show the chance of B', MUTED, 18)
    for x, name in [(46, 'TASK'), (135, 'BASE'), (226, 'PAST ERROR'), (361, 'PRIORITY'),
                    (472, 'LEARNERS'), (591, 'FINAL'), (695, 'TRUE')]:
        label(x, 166, name, MUTED, 17)
    for i in range(s.TEST):
        y = 211+i*43
        if active[i]:
            box(38, y-15, 728, 37, (30, 64, 73), 6)
        p = predictions[i, tick]
        original = core.forecast[i, tick]
        actual = int(truth[i, tick])
        label(57, y-5, f'{i+1:02d}', MINT if active[i] else MUTED, 21)
        label(128, y-5, f'{original:.1%}', INK, 21)
        label(250, y-5, f'{core.errors[i, tick]:.3f}', MUTED, 20)
        label(364, y-5, f'{scores[i, tick]:.3f}', GOLD if active[i] else MUTED, 21)
        for j, on in enumerate((True, active[i], active[i])):
            px = 485+26*j
            pg.draw.circle(screen, (BLUE if j == 0 else MINT) if on else BG, (px, y+2), 9)
            if not on:
                pg.draw.circle(screen, (77, 96, 119), (px, y+2), 9, 1)
        if carrier(original) != carrier(p):
            label(573, y-5, '*', GOLD, 23)
        label(589, y-5, f'{p:.1%}', INK, 21)
        label(705, y-5, 'AB'[actual], MINT if carrier(p) == 'AB'[actual] else PINK, 21)

    box(797, 100, 330, 461)
    label(819, 122, 'ASSISTED ROUNDS', INK, 20)
    label(819, 154, 'Share of rounds with extra learners', MUTED, 18)
    for i in range(s.TEST):
        y = 207+i*34
        used = int(flags[i, :tick+1].sum())
        label(819, y-6, f'{i+1:02d}', MUTED, 18)
        box(858, y-3, 189, 10, BG, 4)
        if used:
            box(858, y-3, max(1, round(189*used/(tick+1))), 10, MINT, 4)
        label(1062, y-6, str(used), INK, 19)
    pg.draw.line(screen, (58, 76, 97), (817, 479), (1108, 479))
    label(819, 501, 'Blue   Base learner', BLUE, 18)
    label(819, 529, 'Green   Extra learners', MINT, 18)

    box(25, 577, 1102, 105)
    label(47, 598, 'MEAN BRIER SCORE', MUTED, 18)
    label(47, 634, f'Base   {risk(core.forecast):.4f}', INK, 23)
    label(261, 634, f'Routed   {risk(predictions):.4f}', MINT, 23)
    label(533, 598, 'PREDICTION KEY', MUTED, 18)
    label(533, 634, '*   Changed carrier', GOLD, 20)
    label(760, 634, 'Pink   Incorrect', PINK, 20)
    label(989, 634, 'Paused' if paused else 'Playing', INK, 21)
    label(27, 709, 'M   Method      G   Next set      D   Demo      B / N   Previous / next round      E   End', INK, 21)
    label(27, 742, 'SPACE   Pause / play      R   Replay      ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Conditional compute')
    rep, mode, tick, paused = PILOT, 'difficulty', 0, False
    episode = replay(rep, mode)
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
            if key in (pg.K_b, pg.K_n):
                tick = max(0, min(s.LENGTH-1, tick+(1 if key == pg.K_n else -1)))
                paused = True
            if key == pg.K_e:
                tick, paused = s.LENGTH-1, True
            if key == pg.K_r:
                tick, paused = 0, False
            if key in (pg.K_m, pg.K_g, pg.K_d):
                if key == pg.K_m:
                    mode = ROUTES[(ROUTES.index(mode)+1) % len(ROUTES)]
                if key == pg.K_g:
                    rep = PILOT+(rep-PILOT+1) % RUNS
                if key == pg.K_d:
                    rep, mode, tick, paused = PILOT, 'difficulty', 59, True
                episode = replay(rep, mode)
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 600:
            tick = min(s.LENGTH-1, tick+1)
            paused = tick == s.LENGTH-1
            last = now
        panel(screen, episode, rep, mode, tick, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    elif '--timing' in sys.argv:
        timing()
    else:
        benchmark()
    pg.quit()
