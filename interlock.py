"""Experiment 24. Who operates the switch and who returns the energy?"""
import csv
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from statistics import mean

import numpy as np

from social import N, ROOT, pg, g, watch, BG, INK, MINT, GOLD, MUTED, PINK, CARD, COLORS

PILOT = 128
RUNS = PILOT + 256
GENERATIONS = 12
TRAIN = 3
TEST = 4
ROUNDS = 24
START, CAPACITY = 24, 40
UPKEEP, PRESS, OUTPUT = 5, 2, 16
MODES = ('paired', 'drift', 'solo_trained', 'founders', 'amnesia', 'random_partner',
         'keep', 'split', 'solo', 'solo_drift', 'bypass')


def clip(x, bound=1.):
    return max(-bound, min(bound, x))


@dataclass(frozen=True)
class Policy:
    press: float
    share: float
    response: float
    choice: float

    def chance(self, operator, score):
        base = self.press if operator else self.share
        return max(0., min(1., base + self.response * score / 2))

    def choice_gap(self):
        # Against a neutral alternative, compare a +1 and a -1 partner.
        # The difference between two independent U(0,1) draws is triangular.
        return self.choice * (2 - abs(self.choice))

    def mutate(self, rng):
        def vary(x, signed=False):
            if rng.random() < .4:
                x += rng.gauss(0, .20 if signed else .10)
            return clip(x) if signed else max(0., min(1., x))
        return Policy(vary(self.press), vary(self.share),
                      vary(self.response, True), vary(self.choice, True))


def founders(rep):
    rng = random.Random(2400000 + rep)
    return [Policy(rng.random(), rng.random(), rng.uniform(-1, 1), rng.uniform(-1, 1))
            for _ in range(N)]


@dataclass(frozen=True)
class Event:
    operator: int | None
    collector: int | None
    pressed: bool
    produced: bool
    shared: bool


class Grid:
    """One simultaneous decision per agent per round on four two-pad stations."""
    def __init__(self, seed, population, mode):
        self.seed, self.population, self.mode = seed, population, mode
        self.solo = mode in ('solo', 'solo_drift', 'bypass')
        self.energy = [START] * N
        self.steps = [0] * N
        self.trust = [[0] * N for _ in range(N)]
        self.history = []
        self.round = 0
        self.order = random.Random(seed).sample(range(N), N)
        self.meetings = self.presses = self.refills = self.returns = 0
        self.helped = self.rematches = self.spill = 0
        self.met = set()

    def done(self):
        return self.round == ROUNDS or not any(self.energy)

    def pairs(self, priority, noise):
        # Two cohorts swap jobs each round. Operator priority and every
        # potential dyad's tie-breaking noise are fixed before any choice.
        operators = [i for i in self.order[self.round % 2::2] if self.energy[i]]
        pool = [i for i in self.order[1 - self.round % 2::2] if self.energy[i]]
        for i in sorted(operators, key=priority.__getitem__):
            weight = 0 if self.mode == 'random_partner' else self.population[i].choice
            j = max(pool, key=lambda j: noise[i][j] + weight*self.trust[i][j], default=None)
            if j is not None:
                pool.remove(j)
            yield i, j
        for j in pool:
            yield None, j

    def decide(self, i, j, draws):
        matched = i is not None and j is not None
        pressed = (matched and self.energy[i] >= PRESS and
                   draws[i] < self.population[i].chance(True, self.trust[i][j]))
        produced = j is not None and (self.solo or pressed)
        shared = (produced and matched and self.mode != 'keep' and
                  (self.mode == 'split' or
                   draws[j] < self.population[j].chance(False, self.trust[j][i])))
        return Event(i, j, pressed, produced, shared)

    def resolve(self, event, change):
        i, j = event.operator, event.collector
        if event.pressed:
            change[i] -= PRESS
            self.presses += 1
        if event.produced:
            change[j] += OUTPUT
            self.refills += 1
        if event.shared:
            change[j] -= OUTPUT // 2
            change[i] += OUTPUT // 2
            self.returns += 1
        if i is None or j is None:
            return
        self.meetings += 1
        self.rematches += int((i, j) in self.met)
        self.met.update(((i, j), (j, i)))
        self.helped += int(event.pressed and event.shared)
        if self.mode != 'amnesia':
            self.trust[j][i] = clip(self.trust[j][i] + (1 if event.pressed else -1), 2)
            if event.produced:
                self.trust[i][j] = clip(self.trust[i][j] + (1 if event.shared else -1), 2)

    def step(self):
        if self.done():
            return
        rng = random.Random(1000000000 + self.seed * ROUNDS + self.round)
        priority = rng.sample(range(N), N)
        draws = [rng.random() for _ in range(N)]
        noise = [[rng.random() for _ in range(N)] for _ in range(N)]
        events = [self.decide(i, j, draws) for i, j in self.pairs(priority, noise)]
        change = [0] * N
        for event in events:
            self.resolve(event, change)
        for i, energy in enumerate(self.energy):
            if energy:
                self.steps[i] += 1
                balance = energy + change[i] - UPKEEP
                self.spill += max(0, balance - CAPACITY)
                self.energy[i] = min(CAPACITY, max(0, balance))
        self.history.append(events)
        self.round += 1

    def finish(self):
        while not self.done():
            self.step()
        return self

    def row(self, rep, generation, phase):
        return dict(rep=rep, phase=phase, generation=generation, mode=self.mode, seed=self.seed,
                    alive=sum(bool(x) for x in self.energy), steps=sum(self.steps),
                    energy=sum(self.energy), spill=self.spill, meetings=self.meetings,
                    rematches=self.rematches, presses=self.presses, refills=self.refills,
                    returns=self.returns, both=self.helped, kept=self.presses-self.helped,
                    press_gap=mean(p.chance(True, 1) - p.chance(True, -1) for p in self.population),
                    share_gap=mean(p.chance(False, 1) - p.chance(False, -1) for p in self.population),
                    choice_gap=mean(p.choice_gap() for p in self.population),
                    **{name: mean(getattr(p, name) for p in self.population)
                       for name in ('press', 'share', 'response', 'choice')})


def breed(population, worlds, rep, generation, drift):
    fitness = [(sum(w.steps[i] for w in worlds), sum(w.energy[i] for w in worlds))
               for i in range(N)]
    rng = random.Random(2500000 + rep * GENERATIONS + generation)
    children = []
    for _ in range(N):
        candidates = rng.sample(range(N), 3)
        parent = candidates[0] if drift else max(candidates, key=fitness.__getitem__)
        children.append(population[parent].mutate(rng))
    return children


def train(rep):
    rows = []
    final = {'founders': founders(rep)}
    for mode in ('paired', 'solo', 'drift'):
        population = final['founders']
        for generation in range(GENERATIONS):
            base = 80000 if rep < PILOT else 100000
            seed = base + (rep * GENERATIONS + generation) * TRAIN
            worlds = [Grid(seed + k, population, mode).finish() for k in range(TRAIN)]
            rows.extend(w.row(rep, generation, 'train') for w in worlds)
            population = breed(population, worlds, rep, generation, mode == 'drift')
        final[mode] = population
    return rows, final


def held_out(rep, final, mode, index):
    source = {'solo_trained': 'solo', 'solo_drift': 'drift'}.get(mode, mode)
    return Grid(90000 + rep * TEST + index, final.get(source, final['paired']), mode)


def run(rep):
    rows, final = train(rep)
    for mode in MODES:
        for index in range(TEST):
            w = held_out(rep, final, mode, index).finish()
            rows.append(w.row(rep, GENERATIONS, 'test'))
    return rows


def scores(batch):
    def total(key):
        return sum(r[key] for r in batch)
    return dict(survival=total('alive') / (TEST*N), exchange=total('both') / (TEST*ROUNDS*(N//2)),
                **{key: batch[0][key] for key in ('press', 'share', 'press_gap', 'share_gap', 'choice_gap')})


def comparisons(rows, sample, reps):
    groups = {}
    for row in rows:
        if row['phase'] == 'test' and row['rep'] in reps:
            groups.setdefault((row['rep'], row['mode']), []).append(row)
    values = {key: scores(batch) for key, batch in groups.items()}
    rng = np.random.default_rng(2400)
    draws = rng.integers(len(reps), size=(10000, len(reps)))
    pairs = [('paired', mode) for mode in MODES[1:] if mode not in ('solo', 'solo_drift')]
    pairs.append(('solo', 'solo_drift'))
    for left, right in pairs:
        metrics = ['survival', 'exchange']
        if right in ('drift', 'solo_trained', 'founders', 'solo_drift'):
            metrics.extend(('press', 'share', 'press_gap', 'share_gap', 'choice_gap'))
        for metric in metrics:
            diff = np.array([100*(values[i, left][metric] - values[i, right][metric])
                             for i in reps])
            lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            yield dict(sample=sample, metric=metric, left=left, right=right,
                       difference_pp=round(float(diff.mean()), 4), low95=round(float(lo), 4),
                       high95=round(float(hi), 4), wins=int(sum(diff > 0)),
                       ties=int(sum(diff == 0)), losses=int(sum(diff < 0)))


def benchmark():
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(run, range(RUNS)) for row in batch]
    pairs = [*comparisons(rows, 'pilot', range(PILOT)),
             *comparisons(rows, 'replication', range(PILOT, RUNS))]
    for path, records in [('interlock.csv', rows), ('interlock_pairs.csv', pairs)]:
        with open(ROOT / path, 'w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    for mode in MODES:
        batch = [r for r in rows if r['phase'] == 'test' and r['mode'] == mode and r['rep'] >= PILOT]
        print(mode, sum(r['alive'] for r in batch), '/', len(batch)*N,
              'joint exchanges', sum(r['both'] for r in batch))


SIZE = (1140, 760)
TITLES = ('Two required', 'Random breeding', 'Solo-trained', 'Founders', 'No memory',
          'Random partners', 'Never return', 'Always split', 'Solo training & test',
          'Solo, random breeding', 'Switch bypass')


def outcome(event):
    if event.produced and not event.pressed:
        return ('SOLO + GIFT', COLORS[2]) if event.shared else ('SOLO', COLORS[2])
    if event.shared:
        return 'SHARED', MINT
    if event.produced:
        return 'KEPT ALL', PINK
    if event.operator is None or event.collector is None:
        return 'UNPAIRED', MUTED
    return 'SWITCH OFF', GOLD


def panel(screen, w, rep, paused, trust_view):
    screen.fill(BG)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, fill=CARD, radius=12):
        pg.draw.rect(screen, fill, (x, y, width, height), border_radius=radius)

    def badge(x, y, i):
        pg.draw.circle(screen, COLORS[i] if i is not None else MUTED, (x, y), 17)
        label(x, y, i+1 if i is not None else '-', BG, 24, True)

    def flow(x1, x2, y, color, text):
        direction = 1 if x2 > x1 else -1
        pg.draw.line(screen, color, (x1, y), (x2, y), 2)
        pg.draw.polygon(screen, color, [(x2, y), (x2-8*direction, y-5), (x2-8*direction, y+5)])
        box((x1+x2)//2-47, y-9, 94, 18, CARD, 0)
        label((x1+x2)//2, y, text, color, 18, True)

    label(28, 21, 'NEUROCATCH    /    24', MINT, 22)
    label(28, 49, 'Power exchange', INK, 38)
    label(349, 21, f'GROUP  {rep+1:03d}     /     TRIAL  {w.seed % TEST+1}', MUTED, 20)
    label(349, 51, TITLES[MODES.index(w.mode)], GOLD, 29)
    label(703, 21, 'FINISHED' if w.done() else 'PAUSED' if paused else 'LIVE', MINT, 21)
    label(703, 51, f'Round  {w.round:02d} / {ROUNDS}', INK, 29)
    label(940, 21, 'SURVIVORS', MUTED, 20)
    label(940, 51, f'{sum(bool(e) for e in w.energy)} of {N} agents', INK, 29)

    for x, name in [(31, 'PORT'), (106, 'OPERATOR'), (280, 'POWER FLOW'),
                    (449, 'COLLECTOR'), (569, 'OUTCOME')]:
        label(x, 109, name, MUTED, 18)
    events = w.history[-1] if w.history else []
    for k in range(N//2):
        y = 136 + 97*k
        box(27, y, 651, 88)
        label(53, y+43, f'{k+1:02d}', MUTED, 20, True)
        if k >= len(events):
            label(103, y+35, 'Waiting for the first round' if not w.history else 'Idle', MUTED)
            continue
        e = events[k]
        badge(141, y+31, e.operator)
        badge(488, y+31, e.collector)
        switch = 'Press  -2' if e.pressed else 'Off' if e.operator is not None else 'Empty'
        label(141, y+65, switch, MINT if e.pressed else MUTED, 19, True)
        take = 'Receives 16' if e.produced else 'No output' if e.collector is not None else 'Empty'
        label(488, y+65, take, INK if e.produced else MUTED, 19, True)
        flow(207, 419, y+29, GOLD if e.produced else MUTED,
             '16 released' if e.produced else 'No power')
        flow(419, 207, y+59, MINT if e.shared else PINK if e.produced and e.pressed else MUTED,
             '8 returned' if e.shared and e.pressed else '8 given' if e.shared else '0 returned')
        name, color = outcome(e)
        label(609, y+43, name, color, 20, True)

    box(700, 102, 414, 413)
    if trust_view:
        label(723, 125, 'TRUST', INK)
        label(830, 125, 'Row evaluates column', MUTED, 20)
        for i, row in enumerate(w.trust):
            y = 192 + i*37
            label(729, y, i+1, COLORS[i], 21, True)
            label(774+41*i, 165, i+1, COLORS[i], 21, True)
            for j, score in enumerate(row):
                if i != j:
                    x = 774 + 41*j
                    box(x-18, y-16, 36, 32, (36, 51, 72), 5)
                    color = MINT if score > 0 else PINK if score < 0 else MUTED
                    label(x, y, score, color, 21, True)
    else:
        label(723, 125, 'ENERGY', INK)
        label(889, 126, 'After upkeep  -5', MUTED, 20)
        for i, energy in enumerate(w.energy):
            y = 177 + 42*i
            label(735, y, i+1, COLORS[i] if energy else MUTED, 23, True)
            box(762, y-6, 271, 12, (45, 62, 85), 5)
            if energy:
                box(762, y-6, round(271*energy/CAPACITY), 12, COLORS[i], 5)
            label(1069, y, energy or 'OUT', INK if energy else MUTED, 20, True)

    box(27, 537, 1087, 145)
    label(48, 555, 'ROUND HISTORY', INK, 21)
    label(252, 555, 'Shared', MINT, 20)
    label(341, 555, 'Kept all', PINK, 20)
    label(429, 555, 'Off', GOLD, 20)
    label(490, 555, 'Solo', COLORS[2], 20)
    label(568, 555, 'Unpaired', MUTED, 20)
    for j in range(ROUNDS):
        x = 49 + j*29
        for k in range(N//2):
            color = (41, 55, 74)
            if j < len(w.history) and k < len(w.history[j]):
                color = outcome(w.history[j][k])[1]
            box(x, 585+k*16, 24, 12, color, 3)
        if j in (0, 5, 11, 17, 23):
            label(x+12, 660, j+1, MUTED, 18, True)
    for x, title, value, color in [(799, 'PRESSES', w.presses, GOLD),
                                    (913, 'SHARED', w.helped, MINT),
                                    (1036, 'KEPT ALL', w.presses-w.helped, PINK)]:
        label(x, 589, title, MUTED, 18, True)
        label(x, 628, value, color, 36, True)
    label(29, 714, 'M   Mode       T   Trust / energy       LEFT / RIGHT   Trial       G   Group       R   Replay       SPACE   Pause       N   Step       ESC   Close', INK, 21)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Power exchange')
    rep = mode = index = 0
    _, final = train(rep)
    w = held_out(rep, final, MODES[mode], index)
    paused = trust_view = False
    last = -1000
    while True:
        single = False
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
            if key == pg.K_t:
                trust_view = not trust_view
            if key == pg.K_n:
                paused = single = True
            if key in (pg.K_m, pg.K_g, pg.K_r, pg.K_LEFT, pg.K_RIGHT):
                target = w.round if key == pg.K_m else 0
                if key == pg.K_m:
                    mode = (mode + 1) % len(MODES)
                if key == pg.K_g:
                    rep = (rep + 1) % RUNS
                    _, final = train(rep)
                if key in (pg.K_LEFT, pg.K_RIGHT):
                    index = (index + (1 if key == pg.K_RIGHT else -1)) % TEST
                w = held_out(rep, final, MODES[mode], index)
                for _ in range(target):
                    w.step()
                last = pg.time.get_ticks() if target else -1000
        now = pg.time.get_ticks()
        if single or (not paused and now - last >= 950):
            w.step()
            last = now
        panel(screen, w, rep, paused, trust_view)
        pg.display.flip()
        g.clock.tick(20)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
