"""Experiment 25. Unlabelled signals before a two-person power exchange."""
import csv
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from interlock import (N, OUTPUT, PRESS, CAPACITY, START, ROUNDS, ROOT, pg, g,
                       watch, BG, INK, MINT, GOLD, PINK, MUTED, CARD, COLORS)

PILOT = 128
RUNS = PILOT + 256
GENERATIONS = 5
LESSONS = 384
TRIALS = 6
UPKEEP = 5
TEST_BASE = 290000
TOKENS = ('A', 'B', 'C', 'D')
MODES = ('learned', 'silent', 'shuffled', 'no_tutor', 'continuous', 'permuted',
         'ancestors', 'unrelated', 'mimic', 'breach', 'ignore_breach', 'no_trust', 'oracle')
DERANGEMENTS = [p for p in permutations(range(N//2)) if all(i != j for i, j in enumerate(p))]


def best(values):
    return max(range(len(values)), key=values.__getitem__)


def choose(values, rng):
    return rng.randrange(len(values)) if rng.random() < .12 else best(values)


def update(values, action, payoff):
    values[action] += .15 * (payoff - values[action])


class Learner:
    def __init__(self, rng):
        # Independent jitter only breaks ties. There is no common dictionary.
        self.send = [[rng.uniform(-.01, .01) for _ in TOKENS] for _ in range(4)]
        self.use = [[rng.uniform(-.01, .01) for _ in range(2)] for _ in TOKENS]
        self.split = [1] * len(TOKENS)
        self.opened = [2] * len(TOKENS)

    def observe(self, teacher, rng, names):
        # Watch the teacher act in both roles. No access to values or beliefs.
        for _ in range(32):
            state = rng.randrange(4)
            token = best(teacher.send[state])
            self.send[state][names[token]] += .5
            symbol = rng.randrange(4)
            key = best(teacher.use[symbol])
            self.use[names[symbol]][key] += .5

    def predicts_share(self, symbol):
        return self.split[symbol] / self.opened[symbol]

    def learn(self, state, symbol, operator, key):
        success = key == state // 2
        shared = success and state % 2 == 1
        gift = OUTPUT // 2 if shared else 0
        update(self.send[state], symbol, OUTPUT*success - gift)
        update(operator.use[symbol], key, gift - PRESS)
        if success:
            operator.opened[symbol] += 1
            operator.split[symbol] += int(shared)


def teach(seed, teachers=None, *, continuing=None, permute=False):
    # Separate random streams keep the tasks and exploration matched.
    rng = random.Random(seed)
    group = [Learner(rng) for _ in range(N)]
    if continuing is not None:
        group = continuing
    if teachers is not None:
        imitation = random.Random(100000 + seed)
        labels = random.Random(200000 + seed)
        for student, teacher in zip(group, teachers):
            names = labels.sample(range(4), 4) if permute else range(4)
            student.observe(teacher, imitation, names)
    for _ in range(LESSONS):
        roles = rng.sample(range(N), N)
        for i, j in zip(roles[::2], roles[1::2]):
            sender, operator = group[i], group[j]
            state = rng.randrange(4)
            symbol = choose(sender.send[state], rng)
            key = choose(operator.use[symbol], rng)
            sender.learn(state, symbol, operator, key)
    return group


def probe(senders, listeners):
    """Frozen, balanced probes. Include every ordered non-self pair and state."""
    correct = intends = 0
    for i, sender in enumerate(senders):
        for j, operator in enumerate(listeners):
            if i == j:
                continue
            for state in range(4):
                symbol = best(sender.send[state])
                correct += int(best(operator.use[symbol]) == state // 2)
                belief = operator.predicts_share(symbol)
                intends += .5 if belief == .5 else int((belief > .5) == bool(state % 2))
    count = N*(N-1)*4
    return correct/count, intends/count


def train(rep):
    rows = []
    group = continuous = permuted = unrelated = None
    for generation in range(GENERATIONS):
        seed = 250000 + rep*GENERATIONS + generation
        group = teach(seed, group)
        continuous = teach(seed, continuing=continuous)
        permuted = teach(seed, permuted, permute=True)
        unrelated = teach(270000 + rep*GENERATIONS + generation, unrelated)
        if generation == 0:
            first = group
        route, intent = probe(group, group)
        groups = dict(learned=group, ancestors=first, no_tutor=teach(seed),
                      continuous=continuous, permuted=permuted, unrelated=unrelated)
        row = dict(rep=rep, generation=generation, seed=seed, route=route, intent=intent)
        for mode in ('no_tutor', 'continuous', 'permuted', 'ancestors', 'unrelated'):
            sender = group if mode in ('ancestors', 'unrelated') else groups[mode]
            row[mode+'_route'], row[mode+'_intent'] = probe(sender, groups[mode])
        for state in range(4):
            row[f'state_{state}'] = ''.join(TOKENS[best(a.send[state])] for a in group)
        rows.append(row)
    return rows, groups


@dataclass(frozen=True)
class Message:
    sender: int
    operator: int
    state: int
    emitted: int
    heard: int | None
    key: int | None
    expected: float
    success: bool
    shared: bool
    broken: bool


class Session:
    def __init__(self, seed, groups, mode):
        self.seed, self.mode = seed, mode
        self.senders = groups[mode if mode in ('no_tutor', 'continuous', 'permuted') else 'learned']
        self.listeners = groups.get(mode, groups['learned'])
        self.energy = [START] * N
        self.trust = [[0]*N for _ in range(N)]
        self.history = []
        self.round = 0

    def done(self):
        return self.round == ROUNDS or not any(self.energy)

    def emit(self, sender, state):
        # A withholding sender can imitate its own sharing policy.
        if self.mode == 'mimic' and sender < 2:
            state |= 1
        return best(self.senders[sender].send[state])

    def decide(self, sender, operator, state, emitted, heard, fallback):
        listener = self.listeners[operator]
        if heard is None:
            key, expected = fallback, .5
        else:
            key = best(listener.use[heard])
            expected = listener.predicts_share(heard)
        if self.mode == 'oracle':
            key = state // 2
        ignore = self.mode == 'no_trust' or (self.mode == 'ignore_breach' and sender < 2)
        refuse = self.trust[operator][sender] <= -2 and not ignore
        if self.energy[operator] < PRESS or refuse or expected < PRESS / (OUTPUT//2):
            key = None
        success = key == state // 2
        intended = bool(state % 2)
        broken = success and intended and sender < 2 and self.mode in ('breach', 'ignore_breach')
        return Message(sender, operator, state, emitted, heard, key, expected,
                       success, success and intended and not broken, broken)

    def resolve(self, msg, change):
        i, j = msg.sender, msg.operator
        if msg.key is not None:
            change[j] -= PRESS
        if msg.success:
            gift = OUTPUT//2 if msg.shared else 0
            change[i] += OUTPUT - gift
            change[j] += gift
            self.trust[j][i] = max(-2, min(2, self.trust[j][i] + (1 if msg.shared else -1)))

    def step(self):
        if self.done():
            return
        rng = random.Random(50000000 + self.seed*ROUNDS + self.round)
        roles = rng.sample(range(N), N)
        states = [rng.randrange(4) for _ in range(N//2)]
        symbols = [self.emit(i, state) for i, state in zip(roles[::2], states)]
        shuffle = rng.choice(DERANGEMENTS)
        change = [0]*N
        log = []
        for k, (i, j) in enumerate(zip(roles[::2], roles[1::2])):
            fallback = rng.randrange(2)
            if not self.energy[i] or not self.energy[j]:
                continue
            heard = symbols[shuffle[k]] if self.mode == 'shuffled' else symbols[k]
            if self.mode == 'silent':
                heard = None
            log.append(self.decide(i, j, states[k], symbols[k], heard, fallback))
        for msg in log:
            self.resolve(msg, change)
        for i, energy in enumerate(self.energy):
            if energy:
                self.energy[i] = min(CAPACITY, max(0, energy + change[i] - UPKEEP))
        self.history.append(log)
        self.round += 1

    def finish(self):
        while not self.done():
            self.step()
        return self

    def row(self, rep):
        events = [msg for batch in self.history for msg in batch]
        return dict(rep=rep, mode=self.mode, seed=self.seed, alive=sum(bool(e) for e in self.energy),
                    contacts=len(events), presses=sum(e.key is not None for e in events),
                    refills=sum(e.success for e in events), splits=sum(e.shared for e in events),
                    broken=sum(e.broken for e in events),
                    lost=sum(e.success and not e.shared and e.sender < 2 for e in events),
                    target_alive=sum(bool(e) for e in self.energy[2:]))


def held_out(rep, groups, mode, trial):
    return Session(TEST_BASE + rep*TRIALS + trial, groups, mode)


def run(rep):
    rows, groups = train(rep)
    tests = [held_out(rep, groups, mode, i).finish().row(rep)
             for mode in MODES for i in range(TRIALS)]
    return rows, tests


def comparisons(training, tests, sample, reps):
    batches = {}
    for row in tests:
        batches.setdefault((row['rep'], row['mode']), []).append(row)
    final = [row for row in training if row['generation'] == GENERATIONS-1]
    draws = np.random.default_rng(2500).integers(len(reps), size=(10000, len(reps)))

    def interval(metric, left, right, diff):
        diff = np.array(diff)*100
        lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
        return dict(sample=sample, metric=metric, left=left, right=right, difference_pp=round(float(diff.mean()), 4),
                    low95=round(float(lo), 4), high95=round(float(hi), 4),
                    wins=int(sum(diff > 0)), ties=int(sum(diff == 0)), losses=int(sum(diff < 0)))

    for metric in ('route', 'intent'):
        for mode in ('chance', 'no_tutor', 'continuous', 'permuted', 'ancestors', 'unrelated'):
            yield interval(metric, 'learned', mode,
                           [r[metric] - (.5 if mode == 'chance' else r[mode+'_'+metric])
                            for r in final if r['rep'] in reps])
    for mode in MODES[1:]:
        left = 'breach' if mode == 'ignore_breach' else 'learned'
        for key, denominator in [('alive', N), ('splits', ROUNDS*N//2), ('target_alive', N-2)]:
            if key == 'target_alive' and mode != 'ignore_breach':
                continue
            yield interval(key, left, mode,
                           [(sum(r[key] for r in batches[i, left]) - sum(r[key] for r in batches[i, mode]))
                            / (TRIALS * denominator) for i in reps])


def benchmark():
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(RUNS)))
    training = [r for batch, _ in results for r in batch]
    tests = [r for _, batch in results for r in batch]
    pairs = [*comparisons(training, tests, 'pilot', range(PILOT)),
             *comparisons(training, tests, 'replication', range(PILOT, RUNS))]
    for path, rows in [('signals.csv', tests), ('signals_learning.csv', training),
                       ('signals_pairs.csv', pairs)]:
        with open(ROOT / path, 'w', newline='') as output:
            writer = csv.DictWriter(output, list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    for mode in MODES:
        batch = [r for r in tests if r['mode'] == mode and r['rep'] >= PILOT]
        print(mode, sum(r['alive'] for r in batch), '/', len(batch)*N,
              'refills', sum(r['refills'] for r in batch), 'splits', sum(r['splits'] for r in batch))


SIZE = (1152, 762)
TITLES = ('Learned signals', 'Silent', 'Shuffled signals', 'No teacher', 'Continuous practice',
          'Private labels', 'First listeners', 'Other community', 'Mimic sharing',
          'Broken plans', 'Ignore violations', 'No trust filter', 'Correct switch')
PALETTE = (MINT, COLORS[2], GOLD, COLORS[3])


def panel(screen, w, rep, learning, paused, trust_view):
    screen.fill(BG)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=10):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    def token(x, y, symbol):
        if symbol is None:
            label(x, y, 'OFF', MUTED, 18, True)
            return
        box(x-15, y-15, 30, 30, PALETTE[symbol], 7)
        label(x, y, TOKENS[symbol], BG, 24, True)

    label(28, 20, 'NEUROCATCH    /    25', MINT, 22)
    label(28, 46, 'Signal lab', INK, 40)
    label(265, 20, f'GROUP  {rep+1:03d}    /    TRIAL  {(w.seed-TEST_BASE) % TRIALS+1}', MUTED, 20)
    label(265, 49, TITLES[MODES.index(w.mode)], GOLD, 30)
    label(664, 20, 'FINISHED' if w.done() else 'PAUSED' if paused else 'LIVE', MINT, 20)
    label(664, 49, f'Round  {w.round:02d} / {ROUNDS}', INK, 29)
    label(921, 20, 'ENERGY REMAINING', MUTED, 19)
    label(921, 49, f'{sum(bool(e) for e in w.energy)} of {N} alive', INK, 29)
    columns = [(80, 'SENDER'), (218, 'PRIVATE PLAN'), (358, 'SENT'), (456, 'HEARD'),
               (578, 'LISTENER'), (714, 'P(SPLIT)'), (856, 'SWITCH'), (1020, 'OUTCOME')]
    for x, title in columns:
        label(x, 111, title, MUTED, 18, True)
    log = w.history[-1] if w.history else []
    for index in range(N//2):
        y = 159 + index*63
        box(26, y-27, 1100, 55)
        if index >= len(log):
            label(49, y-8, 'No active pair' if w.history else 'Waiting for first exchange', MUTED)
            continue
        e = log[index]
        label(80, y, f'#{e.sender+1}', COLORS[e.sender], 27, True)
        side = ('Left', 'Right')[e.state//2]
        label(218, y, side + ('  /  Split' if e.state % 2 else '  /  Keep'), INK, 22, True)
        token(358, y, e.emitted)
        token(456, y, e.heard)
        pg.draw.line(screen, MUTED, (384, y), (429, y), 2)
        pg.draw.polygon(screen, MUTED, [(429, y), (421, y-4), (421, y+4)])
        label(578, y, f'#{e.operator+1}', COLORS[e.operator], 27, True)
        label(714, y, f'{e.expected:.0%}', INK, 24, True)
        key = 'Skip' if e.key is None else ('Left', 'Right')[e.key]
        label(856, y, key, MINT if e.success else MUTED if e.key is None else PINK, 22, True)
        if e.broken:
            result, color = 'Plan broken', PINK
        elif e.shared:
            result, color = 'Shared  8 + 8', MINT
        elif e.success:
            result, color = 'Kept  16', GOLD
        else:
            result, color = ('No press', MUTED) if e.key is None else ('Wrong key', PINK)
        label(1020, y, result, color, 22, True)

    box(26, 401, 420, 280)
    label(48, 419, 'FIVE GENERATIONS', INK, 21)
    label(48, 448, 'Standard training', MUTED, 19)
    label(216, 448, 'Switch', MINT, 19)
    label(314, 448, 'Split plan', GOLD, 19)
    for i, row in enumerate(learning):
        x = 79 + 76*i
        for offset, field, color in [(-14, 'route', MINT), (14, 'intent', GOLD)]:
            height = round(131*row[field])
            box(x+offset-11, 630-height, 22, height, color, 4)
            label(x+offset, 618-height, round(100*row[field]), color, 16, True)
        label(x, 651, f'G{i+1}', MUTED, 19, True)

    box(460, 401, 344, 280)
    label(480, 419, 'SIGNAL USE', INK, 21)
    label(480, 448, 'Preferred token by private plan', MUTED, 19)
    for j in range(4):
        token(615 + j*46, 496, j)
    for i, name in enumerate(('Left / Keep', 'Left / Split', 'Right / Keep', 'Right / Split')):
        y = 535 + i*36
        label(480, y-7, name, INK, 19)
        symbols = [w.emit(a, i) for a in range(N)]
        for j in range(4):
            count = symbols.count(j)
            label(615+j*46, y, count, PALETTE[j] if count else MUTED, 22, True)

    box(818, 401, 308, 280)
    if trust_view:
        label(837, 419, 'TRUST    /    Listener by sender', INK, 20)
        for i in range(N):
            label(844, 482+24*i, i+1, COLORS[i], 18, True)
            label(872+32*i, 458, i+1, COLORS[i], 18, True)
            for j, score in enumerate(w.trust[i]):
                if i != j:
                    color = MINT if score > 0 else PINK if score < 0 else MUTED
                    label(872+32*j, 482+24*i, score, color, 18, True)
    else:
        label(837, 419, 'ENERGY', INK, 21)
        label(985, 420, 'Upkeep  -5', MUTED, 19)
        for i, energy in enumerate(w.energy):
            y = 462 + i*28
            label(848, y, i+1, COLORS[i], 19, True)
            box(870, y-5, 186, 10, (45, 62, 85), 4)
            if energy:
                box(870, y-5, round(186*energy/CAPACITY), 10, COLORS[i], 4)
            label(1086, y, energy or 'OUT', INK if energy else MUTED, 18, True)
    label(27, 709, 'M   Mode       T   Trust / energy       LEFT / RIGHT   Trial       G   Group       R   Replay       SPACE   Pause       N   Step       ESC   Close', INK, 21)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Signal lab')
    rep = mode = trial = 0
    learning, groups = train(rep)
    w = held_out(rep, groups, MODES[mode], trial)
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
                    learning, groups = train(rep)
                if key in (pg.K_LEFT, pg.K_RIGHT):
                    trial = (trial + (1 if key == pg.K_RIGHT else -1)) % TRIALS
                w = held_out(rep, groups, MODES[mode], trial)
                for _ in range(target):
                    w.step()
                last = pg.time.get_ticks() if target else -1000
        now = pg.time.get_ticks()
        if single or (not paused and now-last >= 1000):
            w.step()
            last = now
        panel(screen, w, rep, learning, paused, trust_view)
        pg.display.flip()
        g.clock.tick(20)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
