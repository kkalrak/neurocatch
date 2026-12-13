"""Experiment 22. Competition, local observation and fallible public reports."""
import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

from goals import Island, routes, CAPACITY, ROOT, pg, g, watch, BG, INK, MINT, GOLD, MUTED
from evolve import N

LIMIT = 200
DELAY = 15
GENERATIONS = 10
RUNS = 64
MODES = ('selected', 'drift', 'founders', 'silent', 'alone', 'honest', 'inverted', 'credulous')


@dataclass(frozen=True)
class Traits:
    share: float
    honest: float

    def mutate(self, rng):
        def vary(x):
            return max(0., min(1., x + rng.gauss(0, .10))) if rng.random() < .4 else x
        return Traits(vary(self.share), vary(self.honest))


def founders(rep):
    rng = random.Random(72000 + rep)
    return [Traits(rng.random(), rng.random()) for _ in range(N)]


class Forager:
    def __init__(self, index, pos, energy, traits):
        self.index, self.pos, self.energy, self.traits = index, pos, energy, traits
        self.known = {}
        self.retry = {}
        self.claims = defaultdict(dict)
        self.trust = [0] * N
        self.goal = None
        self.steps = self.charges = self.hits = self.misses = 0
        self.seen = self.checked = self.true = self.false = 0

    def check(self, sender, accurate):
        self.trust[sender] += 1 if accurate else -1
        self.checked += 1

    def hear(self, sender, point, claim):
        # The same source cannot earn reputation twice from one location.
        if sender in self.claims[point]:
            return
        self.claims[point][sender] = claim
        if point in self.known:
            self.check(sender, claim == self.known[point])

    def observe(self, point, good, retry):
        if point not in self.known:
            for sender, claim in self.claims.get(point, {}).items():
                self.check(sender, claim == good)
        self.known[point] = good
        self.retry[point] = retry

    def belief(self, point, credulous):
        if point in self.known:
            return 2 if self.known[point] else -2
        votes = sum(1 if claim else -1 for sender, claim in self.claims.get(point, {}).items()
                    if credulous or self.trust[sender] >= 0)
        return (votes > 0) - (votes < 0)

    def decide(self, paths, stations, time, credulous):
        self.goal = None
        if self.energy > 24:
            return self.pos, False
        best = float('inf')
        for point in stations:
            distance = len(paths[point])
            if distance >= self.energy or self.retry.get(point, 0) > time + distance:
                continue
            belief = self.belief(point, credulous)
            if belief == -2:
                continue
            cost = distance - 2.5 * belief
            if cost < best:
                self.goal, best = point, cost
        if self.goal is None:
            return self.pos, False
        path = paths[self.goal]
        return (path[0], False) if path else (self.pos, True)

    def fitness(self):
        return self.steps, self.energy


class Commons:
    agent_class = Forager

    def __init__(self, seed, population, mode):
        self.seed, self.mode, self.time = seed, mode, 0
        rng = random.Random(seed)
        island = Island(seed)
        self.stations = sorted(island.signals)
        self.sources = rng.sample(self.stations, 6)
        self.paths = {p: routes(p, island.cells) for p in sorted(island.cells)}
        starts = rng.sample(sorted(island.cells), N)
        self.agents = [self.agent_class(i, p, rng.randint(30, CAPACITY), population[i])
                       for i, p in enumerate(starts)]
        self.ready = dict.fromkeys(self.sources, 0)
        self.log = []
        self.contests = 0

    def offline(self):
        return self.sources[(self.time // 40) % len(self.sources)]

    def done(self):
        return self.time >= LIMIT or not any(a.energy for a in self.agents)

    def resolve(self, point, users, observers):
        # A station indicates its type even when empty or offline.
        good = point in self.ready
        available = good and self.ready[point] <= self.time and point != self.offline()
        if available:
            self.contests += int(len(users) > 1)
            # Stable random priority per tick and agent across matched worlds.
            # One request per agent makes this independent of station order.
            rng = random.Random(100000000 + self.seed * LIMIT + self.time)
            priority = rng.sample(range(N), N)
            winner = min(users, key=lambda a: priority[a.index])
            self.ready[point] = self.time + DELAY
        else:
            winner = None
        retry = self.time + (DELAY if available else 5)
        events = []
        for a in users:
            a.observe(point, good, retry)
            if not good:
                a.energy = max(0, a.energy - 5)
                a.hits += 1
            elif a is winner:
                a.energy = min(CAPACITY, a.energy + 28)
                a.charges += 1
            else:
                a.misses += 1
                continue
            events.append((a, point, good))
        if self.mode != 'alone':
            for a in observers:
                if a not in users and len(self.paths[a.pos][point]) <= 2:
                    a.observe(point, good, retry)
                    a.seen += 1
        return events

    def broadcast(self, sender, point, good):
        if self.mode in ('silent', 'alone'):
            return
        rng = random.Random((self.seed * LIMIT + self.time) * N + sender.index)
        send, accurate = rng.random(), rng.random()
        if self.mode in ('honest', 'inverted'):
            truthful = self.mode == 'honest'
        else:
            if send >= sender.traits.share:
                return
            truthful = accurate < sender.traits.honest
        claim = good if truthful else not good
        sender.true += int(truthful)
        sender.false += int(not truthful)
        self.log.append((self.time, sender.index, point, claim, truthful))
        for other in self.agents:
            if other is not sender and other.energy:
                other.hear(sender.index, point, claim)

    def step(self):
        if self.done():
            return
        living = [a for a in self.agents if a.energy]
        requests = defaultdict(list)
        # Decisions use private memories from the previous tick. Charge costs
        # before resolving requests, so the last unit can power a recharge.
        for a in living:
            a.pos, use = a.decide(self.paths[a.pos], self.stations, self.time,
                                  self.mode == 'credulous')
            a.energy -= 1
            a.steps += 1
            if use:
                requests[a.pos].append(a)
        events = []
        for point in sorted(requests):
            events.extend(self.resolve(point, requests[point], living))
        for event in events:
            self.broadcast(*event)
        self.time += 1

    def finish(self):
        while not self.done():
            self.step()
        return self

    def row(self, rep, phase, generation):
        agents = self.agents
        return [rep, phase, generation, self.seed, self.mode,
                mean(a.traits.share for a in agents), mean(a.traits.honest for a in agents),
                mean(a.traits.share * a.traits.honest for a in agents),
                sum(bool(a.energy) for a in agents), mean(a.steps for a in agents),
                self.contests, *[sum(getattr(a, key) for a in agents) for key in COUNTS]]


COUNTS = ['charges', 'misses', 'hits', 'seen', 'checked', 'true', 'false']
HEADER = ['rep', 'phase', 'generation', 'map', 'mode', 'share', 'honest', 'truth_propensity',
          'alive', 'mean_steps', 'contested_refills', *COUNTS]


def breed(world, rep, generation):
    rng = random.Random(91000 + rep * GENERATIONS + generation)
    children = []
    for _ in range(N):
        group = rng.sample(world.agents, 3)
        parent = group[0] if world.mode == 'drift' else max(group, key=Forager.fitness)
        children.append(parent.traits.mutate(rng))
    return children


def train_seed(rep, generation):
    return 30000 + rep * GENERATIONS + generation


def train(rep):
    rows = []
    final = {'founders': founders(rep)}
    for mode in ('selected', 'drift'):
        pop = founders(rep)
        for generation in range(GENERATIONS):
            world = Commons(train_seed(rep, generation), pop, mode).finish()
            rows.append(world.row(rep, 'train', generation))
            pop = breed(world, rep, generation)
        final[mode] = pop
    return rows, final


def held_out(final, index, mode):
    return Commons(40000 + index, final.get(mode, final['selected']), mode)


def comparisons(rows):
    """Resample whole runs, preserving the four maps and all modes together."""
    import numpy as np
    values = defaultdict(list)
    for row in rows:
        if row[1] == 'test':
            values[row[4], row[0]].append(dict(zip(HEADER, row)))

    def score(mode, rep, metric):
        batch = values[mode, rep]
        if metric == 'survival':
            return mean(r['alive'] for r in batch) / N
        if metric == 'true_per_event':
            return sum(r['true'] for r in batch) / sum(r['charges'] + r['hits'] for r in batch)
        return mean(r[metric] for r in batch)

    pairs = [('silent', 'alone'), ('honest', 'silent'), ('honest', 'inverted'),
             ('selected', 'silent'), ('selected', 'credulous'), ('selected', 'drift')]
    rng = np.random.default_rng(2200)
    samples = rng.integers(RUNS, size=(10000, RUNS))
    for metric in ('survival', 'truth_propensity', 'true_per_event'):
        for left, right in pairs if metric == 'survival' else [('selected', 'drift'), ('selected', 'founders')]:
            diff = np.array([100 * (score(left, i, metric) - score(right, i, metric))
                             for i in range(RUNS)])
            lo, hi = np.quantile(diff[samples].mean(axis=1), [.025, .975])
            yield [metric, left, right, round(float(diff.mean()), 4), round(float(lo), 4),
                   round(float(hi), 4), int(sum(diff > 0)), int(sum(diff == 0)), int(sum(diff < 0))]


def benchmark():
    rows = []
    for rep in range(RUNS):
        training, final = train(rep)
        rows.extend(training)
        for j in range(4):
            for mode in MODES:
                world = held_out(final, rep * 4 + j, mode).finish()
                rows.append(world.row(rep, 'test', GENERATIONS))
    with open(ROOT / 'social.csv', 'w', newline='') as output:
        csv.writer(output).writerows([HEADER, *rows])
    with open(ROOT / 'social_pairs.csv', 'w', newline='') as output:
        csv.writer(output).writerows([
            ['metric', 'left', 'right', 'difference_pp', 'low95', 'high95', 'wins', 'ties', 'losses'],
            *comparisons(rows)])
    for mode in MODES:
        batch = [r for r in rows if r[1] == 'test' and r[4] == mode]
        print(mode, sum(r[8] for r in batch), '/', len(batch) * N,
              'mean steps', round(mean(r[9] for r in batch), 2))


SIZE = (1080, 736)
PINK = (255, 116, 138)
CARD = (25, 37, 55)
COLORS = (MINT, GOLD, (121, 174, 255), (206, 159, 255),
          (249, 154, 124), (194, 228, 122), (120, 218, 248), (255, 164, 213))
TITLES = ('Selection', 'Random breeding', 'Founders', 'Watch only', 'Private experience',
          'Always accurate', 'Always inverted', 'Ignore reputation')


def draw_island(screen, world, label):
    def tile(p):
        return pg.Rect(26 + 57*p[0], 103 + 57*p[1], 54, 54)

    for x in range(11):
        label(49 + 57*x, 86, x, MUTED, 16)
    for y in range(9):
        label(9, 125 + 57*y, y, MUTED, 16)
    for p in world.paths:
        pg.draw.rect(screen, (35, 51, 72), tile(p), border_radius=6)
    for p in world.stations:
        r = tile(p)
        if p not in world.ready:
            icon, color = '!', PINK
        elif p == world.offline():
            icon, color = 'x', GOLD
        elif world.ready[p] > world.time:
            icon, color = str(world.ready[p] - world.time), MUTED
        else:
            icon, color = '+', MINT
        pg.draw.rect(screen, color, r, 2, border_radius=6)
        label(r.x + 6, r.y + 3, icon, color, 23)

    occupants = defaultdict(list)
    for a in world.agents:
        if a.energy:
            occupants[a.pos].append(a.index)
    for p, ids in occupants.items():
        r = tile(p)
        for j, i in enumerate(ids):
            if len(ids) == 1:
                center, radius = (r.x + 30, r.y + 32), 14
            else:
                center, radius = (r.x + 9 + (j+1) % 3 * 18, r.y + 12 + (j+1) // 3 * 16), 8
            pg.draw.circle(screen, COLORS[i], center, radius)
            glyph = pg.font.Font(None, radius+7).render(str(i+1), True, BG)
            screen.blit(glyph, glyph.get_rect(center=center))


def panel(screen, world, paused):
    screen.fill(BG)

    def label(x, y, text, color=INK, size=22):
        screen.blit(pg.font.Font(None, size).render(str(text), True, color), (x, y))

    label(26, 22, 'NEUROCATCH    /    22', MINT, 24)
    label(26, 49, 'Shared island', INK, 38)
    label(318, 23, f'MAP  {world.seed}     /     STEP  {world.time:03d} of {LIMIT}', MUTED)
    label(318, 50, TITLES[MODES.index(world.mode)], GOLD, 31)
    state = 'FINISHED' if world.done() else 'PAUSED' if paused else 'LIVE'
    label(688, 23, state, MINT)
    label(688, 51, f'{sum(bool(a.energy) for a in world.agents)} of 8 alive', INK, 30)
    label(880, 51, f'{world.contests} contested', MUTED, 26)

    draw_island(screen, world, label)

    pg.draw.rect(screen, CARD, (676, 103, 380, 301), border_radius=14)
    for x, name in zip((695, 731, 877, 936, 994), ('ID', 'ENERGY', 'SEEN', 'TRUE', 'FALSE')):
        label(x, 121, name, MUTED, 19)
    for i, a in enumerate(world.agents):
        y = 154 + 30*i
        label(697, y, i+1, COLORS[i] if a.energy else MUTED)
        pg.draw.rect(screen, (45, 61, 84), (731, y+3, 96, 9), border_radius=4)
        pg.draw.rect(screen, COLORS[i], (731, y+3, round(96*a.energy/CAPACITY), 9), border_radius=4)
        for x, value in zip((835, 889, 947, 1008), (a.energy, a.seen, a.true, a.false)):
            label(x, y, value, INK if value else MUTED, 20)

    pg.draw.rect(screen, CARD, (676, 418, 380, 196), border_radius=14)
    label(695, 438, 'PUBLIC REPORTS', MINT)
    label(926, 438, 'Viewer audit', MUTED)
    if not world.log:
        label(695, 479, 'No broadcasts', MUTED)
    for j, (tick, i, p, claim, truthful) in enumerate(reversed(world.log[-5:])):
        y = 471 + j*26
        label(695, y, f'{tick+1:03d}', MUTED, 20)
        label(740, y, f'#{i+1}', COLORS[i])
        label(782, y, f'{"Supply" if claim else "Hazard"}   {p}', INK, 20)
        label(951, y, 'True' if truthful else 'False', MINT if truthful else PINK, 20)

    for x, name, color in [(26, '+   Supply', MINT), (160, '!   Hazard', PINK),
                           (294, 'x   Offline', GOLD), (432, '12   Refill timer', MUTED)]:
        label(x, 638, name, color)
    label(685, 638, 'Seen = nearby station uses observed', MUTED)
    pg.draw.line(screen, (49, 65, 86), (26, 674), (1055, 674))
    label(26, 695, 'M   Change mode        RIGHT   Next map        R   Restart        SPACE   Pause        N   Single step        ESC   Close')


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Shared island')
    index = mode = 0
    _, final = train(0)
    world = held_out(final, index, MODES[mode])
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
            if event.key in (pg.K_m, pg.K_RIGHT, pg.K_r):
                if event.key == pg.K_m:
                    mode = (mode + 1) % len(MODES)
                if event.key == pg.K_RIGHT:
                    index = (index + 1) % (4 * RUNS)
                    if index % 4 == 0:
                        _, final = train(index // 4)
                world = held_out(final, index, MODES[mode])
                paused = False
        if not paused or single:
            world.step()
        panel(screen, world, paused)
        pg.display.flip()
        g.clock.tick(6)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
