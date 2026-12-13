"""Experiment 23. Repeated encounters and the evolution of directed reporting."""
import csv
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from statistics import mean

import numpy as np

from social import (Commons, Forager, N, LIMIT, ROOT, pg, watch, g, draw_island,
                    BG, INK, MUTED, MINT, GOLD, PINK, CARD, COLORS, CAPACITY)

PILOT = 64
RUNS = PILOT + 192
GENERATIONS = 10
ROUNDS = 4
MODES = ('selected', 'drift', 'founders', 'reset', 'untargeted', 'permanent', 'silent')


@dataclass(frozen=True)
class Policy:
    negative: float
    neutral: float
    positive: float
    honest: float

    def chance(self, trust):
        if trust < 0:
            return self.negative
        return self.positive if trust > 0 else self.neutral

    def mutate(self, rng):
        def vary(x):
            if rng.random() < .4:
                return min(1., max(0., x + rng.gauss(0, .1)))
            return x
        return Policy(*(vary(x) for x in (self.negative, self.neutral, self.positive, self.honest)))


def founders(rep):
    rng = random.Random(230000 + rep)
    return [Policy(*(rng.random() for _ in range(4))) for _ in range(N)]


class Partner(Forager):
    def __init__(self, *args):
        super().__init__(*args)
        self.permanent = False
        self.breaks = self.repairs = 0
        self.sent = set()
        self.verified = set()
        self.changes = []

    def check(self, sender, accurate):
        old = self.trust[sender]
        new = min(2, max(-2, old + (1 if accurate else -1)))
        if self.permanent and old < 0:
            new = min(-1, new)
        self.breaks += int(old >= 0 > new)
        self.repairs += int(old < 0 <= new)
        self.trust[sender] = new
        self.checked += 1
        self.changes.append((sender, accurate, old, new))

    def observe(self, point, good, retry):
        # Only a report received BEFORE the first local observation can
        # count as new, subsequently confirmed information.
        if point not in self.known:
            for sender, claim in self.claims.get(point, {}).items():
                if claim == good:
                    self.verified.add(sender)
        super().observe(point, good, retry)


class Encounter(Commons):
    agent_class = Partner

    def __init__(self, seed, population, mode, previous=None):
        super().__init__(seed, population, mode)
        self.pending = []
        self.opportunities = 0
        for a in self.agents:
            if previous is not None and mode != 'reset':
                a.trust = previous.agents[a.index].trust.copy()
            a.permanent = mode == 'permanent'

    def broadcast(self, sender, point, good):
        if self.mode == 'silent' or not sender.energy:
            return
        # One directed report per station and receiver. Random draws belong
        # to a specific tick and ordered pair, even if other agents die.
        rng = random.Random((self.seed * LIMIT + self.time) * N + sender.index)
        eligible = [a for a in self.agents if a is not sender and a.energy
                    and (point, a.index) not in sender.sent]
        chances = {a.index: sender.traits.chance(sender.trust[a.index]) for a in eligible}
        self.opportunities += len(eligible)
        if self.mode == 'untargeted' and chances:
            flat = mean(chances.values())
            chances = dict.fromkeys(chances, flat)
        for other in self.agents:
            send, truth = rng.random(), rng.random()
            if send >= chances.get(other.index, 0):
                continue
            sender.sent.add((point, other.index))
            accurate = truth < sender.traits.honest
            sender.true += int(accurate)
            sender.false += int(not accurate)
            self.pending.append((other, sender.index, point, good if accurate else not good))

    def step(self):
        if self.done():
            return
        # Deliver after everyone has chosen recipients. Nobody can respond
        # to another sender's report within the same tick.
        super().step()
        for receiver, sender, point, claim in self.pending:
            receiver.hear(sender, point, claim)
        self.pending.clear()
        for a in self.agents:
            for change in a.changes:
                self.log.append((self.time, a.index, *change))
            a.changes.clear()


class Series:
    """Four fresh episodes with the same identities. Only trust crosses maps."""
    def __init__(self, seed, population, mode):
        self.seed, self.population, self.mode = seed, population, mode
        self.world = Encounter(seed, population, mode)
        self.round = 0
        self.totals = [(0, 0)] * N
        self.links = set()

    def done(self):
        return self.round == ROUNDS - 1 and self.world.done()

    def advance(self):
        if self.done() or not self.world.done():
            return
        self.round += 1
        self.world = Encounter(self.seed + self.round, self.population, self.mode, self.world)

    def step(self):
        if self.done():
            return
        if self.world.done():
            self.advance()
        self.world.step()
        if self.world.done():
            for a in self.world.agents:
                steps, energy = self.totals[a.index]
                self.totals[a.index] = (steps + a.steps, energy + a.energy)
                self.links.update((a.index, sender) for sender in a.verified)

    def row(self, rep, generation, phase):
        agents = self.world.agents
        return dict(rep=rep, phase=phase, generation=generation, mode=self.mode,
                    episode=self.round + 1, map=self.world.seed,
                    alive=sum(bool(a.energy) for a in agents),
                    steps=sum(a.steps for a in agents), energy=sum(a.energy for a in agents),
                    opportunities=self.world.opportunities,
                    **{name: sum(getattr(a, name) for a in agents)
                       for name in ('true', 'false', 'checked', 'breaks', 'repairs', 'hits')},
                    mutual_pairs=sum(i < j and (j, i) in self.links for i, j in self.links),
                    **{name: mean(getattr(p, name) for p in self.population)
                       for name in ('negative', 'neutral', 'positive', 'honest')},
                    preference=mean((p.positive - p.negative) * p.honest for p in self.population))

    def play(self, rep, generation, phase):
        while not self.done():
            self.step()
            if self.world.done():
                yield self.row(rep, generation, phase)


def breed(series, rep, generation):
    rng = random.Random(240000 + rep * GENERATIONS + generation)
    children = []
    for _ in range(N):
        candidates = rng.sample(range(N), 3)
        parent = (candidates[0] if series.mode == 'drift'
                  else max(candidates, key=series.totals.__getitem__))
        children.append(series.population[parent].mutate(rng))
    return children


def train(rep):
    rows = []
    final = {'founders': founders(rep)}
    for mode in ('selected', 'drift'):
        population = final['founders']
        for generation in range(GENERATIONS):
            base = 50000 if rep < PILOT else 70000
            seed = base + (rep * GENERATIONS + generation) * ROUNDS
            series = Series(seed, population, mode)
            rows.extend(series.play(rep, generation, 'train'))
            population = breed(series, rep, generation)
        final[mode] = population
    return rows, final


def held_out(rep, final, mode):
    return Series(60000 + rep * ROUNDS, final.get(mode, final['selected']), mode)


def run(rep):
    rows, final = train(rep)
    for mode in MODES:
        rows.extend(held_out(rep, final, mode).play(rep, GENERATIONS, 'test'))
    return rows


def scores(batch):
    opportunities = sum(r['opportunities'] for r in batch)
    return dict(survival=sum(r['alive'] for r in batch) / (N * ROUNDS),
                preference=batch[-1]['preference'],
                accurate=sum(r['true'] for r in batch) / opportunities if opportunities else 0.,
                mutual=batch[-1]['mutual_pairs'] / (N * (N - 1) // 2))


def comparisons(rows, sample, reps):
    """Paired bootstrap over populations, keeping all four islands together."""
    groups = {}
    for row in rows:
        if row['phase'] == 'test' and row['rep'] in reps:
            groups.setdefault((row['rep'], row['mode']), []).append(row)
    values = {key: scores(batch) for key, batch in groups.items()}
    rng = np.random.default_rng(2300)
    draws = rng.integers(len(reps), size=(10000, len(reps)))
    for mode in MODES[1:]:
        for metric in ('preference', 'accurate', 'mutual', 'survival'):
            if metric == 'preference' and mode not in ('drift', 'founders'):
                continue
            if metric == 'accurate' and mode == 'silent':
                continue
            diff = np.array([100 * (values[i, 'selected'][metric] - values[i, mode][metric])
                             for i in reps])
            lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            yield dict(sample=sample, metric=metric, left='selected', right=mode,
                       difference_pp=round(float(diff.mean()), 4), low95=round(float(lo), 4),
                       high95=round(float(hi), 4), wins=int(sum(diff > 0)),
                       ties=int(sum(diff == 0)), losses=int(sum(diff < 0)))


def benchmark():
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(run, range(RUNS)) for row in batch]
    pairs = [*comparisons(rows, 'pilot', range(PILOT)),
             *comparisons(rows, 'replication', range(PILOT, RUNS))]
    for path, records in [('reciprocity.csv', rows), ('reciprocity_pairs.csv', pairs)]:
        with open(ROOT / path, 'w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    for mode in MODES:
        batch = [r for r in rows if r['phase'] == 'test' and r['mode'] == mode and r['rep'] >= PILOT]
        print(mode, sum(r['alive'] for r in batch), '/', len(batch) * N,
              'repairs', sum(r['repairs'] for r in batch))


SIZE = (1180, 770)
TITLES = ('Survival selection', 'Random breeding', 'Founders', 'Reset trust',
          'Equal send probability', 'Permanent distrust', 'No messages')


def panel(screen, series, rep, paused):
    w = series.world
    screen.fill(BG)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    label(26, 18, 'NEUROCATCH    /    23', MINT, 23)
    label(26, 43, 'Partner memory', INK, 38)
    label(320, 18, f'GROUP  {rep + 1:03d}     /     MAP  {w.seed}', MUTED, 21)
    label(320, 46, TITLES[MODES.index(w.mode)], GOLD, 30)
    label(681, 18, f'ISLAND  {series.round + 1} / {ROUNDS}', MUTED, 21)
    for j in range(ROUNDS):
        color = MINT if j < series.round else GOLD if j == series.round else (49, 66, 89)
        pg.draw.rect(screen, color, (681 + j*39, 52, 34, 7), border_radius=3)
    state = 'FINISHED' if series.done() else 'PAUSED' if paused else 'LIVE'
    label(877, 18, f'{state}    {w.time:03d} / {LIMIT}', MINT, 21)
    label(877, 45, f'{sum(bool(a.energy) for a in w.agents)} of {N} alive', INK, 28)
    draw_island(screen, w, label)
    pg.draw.rect(screen, CARD, (678, 89, 477, 411), border_radius=14)
    label(698, 106, 'PRIVATE TRUST', INK, 23)
    label(864, 107, 'Row rates column', MUTED, 20)
    label(1045, 147, 'ENERGY', MUTED, 18)
    for i, a in enumerate(w.agents):
        cy = 183 + i*34
        label(708, cy, i+1, COLORS[i], 23, True)
        label(745 + 36*i, 154, i+1, COLORS[i], 23, True)
        pg.draw.rect(screen, (46, 63, 86), (1043, cy-4, 65, 8), border_radius=4)
        pg.draw.rect(screen, COLORS[i], (1043, cy-4, round(65*a.energy/CAPACITY), 8), border_radius=4)
        label(1129, cy, a.energy, INK if a.energy else MUTED, 19, True)
        for j, score in enumerate(a.trust):
            cx = 745 + j*36
            if i == j:
                continue
            fill = [(146, 53, 76), (90, 52, 71), (35, 49, 70), (26, 81, 79), (23, 120, 103)][score+2]
            pg.draw.rect(screen, fill, (cx-16, cy-15, 32, 30), border_radius=5)
            label(cx, cy, f'{score:+d}' if score else '0', INK if score else MUTED, 19, True)
    label(699, 463, 'Ignored  -2 / -1', PINK, 20)
    label(863, 463, 'Neutral  0', MUTED, 20)
    label(992, 463, 'Trusted  +1 / +2', MINT, 20)

    pg.draw.rect(screen, CARD, (678, 512, 477, 185), border_radius=14)
    label(698, 530, 'LOCAL CHECKS', INK, 22)
    label(970, 530, f'Trust restored   {sum(a.repairs for a in w.agents)}', GOLD, 20)
    if not w.log:
        label(698, 572, 'No reports verified on this island yet', MUTED, 21)
    for k, (tick, i, j, accurate, old, new) in enumerate(reversed(w.log[-5:])):
        y = 563 + 25*k
        label(698, y, f'{tick:03d}', MUTED, 20)
        label(750, y, f'#{i+1} checked #{j+1}', INK, 20)
        label(907, y, 'Correct' if accurate else 'Incorrect', MINT if accurate else PINK, 20)
        label(1046, y, f'{old}  to  {new}', GOLD if old < 0 <= new else INK, 20)
    for x, name, color in [(26, '+  Supply', MINT), (156, '!  Hazard', PINK),
                           (284, 'x  Offline', GOLD), (415, '12  Refill timer', MUTED)]:
        label(x, 636, name, color, 21)
    label(26, 673, 'Reports on this island', MUTED, 21)
    label(222, 673, f'{sum(a.true for a in w.agents)} accurate', MINT, 21)
    label(350, 673, f'{sum(a.false for a in w.agents)} inverted', PINK, 21)
    label(477, 673, f'{len(w.log)} verified', INK, 21)
    pg.draw.line(screen, (49, 65, 86), (26, 711), (1154, 711))
    label(26, 731, 'M   Mode       RIGHT   Next island       G   Next group       R   Replay       SPACE   Pause       N   Step       ESC   Close', INK, 22)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Partner memory')
    rep = mode = 0
    _, final = train(rep)
    series = held_out(rep, final, MODES[mode])
    paused = False
    while True:
        single = False
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return
            if event.type != pg.KEYDOWN:
                continue
            if event.key == pg.K_ESCAPE:
                return
            if event.key == pg.K_SPACE:
                paused = not paused
            if event.key == pg.K_n:
                paused = single = True
            if event.key == pg.K_RIGHT:
                while not series.world.done():
                    series.step()
                series.advance()
            if event.key in (pg.K_m, pg.K_g, pg.K_r):
                if event.key == pg.K_m:
                    mode = (mode + 1) % len(MODES)
                if event.key == pg.K_g:
                    rep = (rep + 1) % RUNS
                    _, final = train(rep)
                series = held_out(rep, final, MODES[mode])
        if not paused or single:
            series.step()
        panel(screen, series, rep, paused)
        pg.display.flip()
        g.clock.tick(12)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
