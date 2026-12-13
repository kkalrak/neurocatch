"""Experiment 30. Learn which marked paths each carrier can use from movement outcomes."""
import csv
import random
from collections import deque
from dataclasses import dataclass

import numpy as np

from synthesis import (Layout, Model, Library, Search, STEPS, WIDTH, N, FLOOR, INSTALLED,
                       edge, action_name, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE)

PILOT, RUNS, TEST, PROBES = 8, 64, 32, 10
MARKS = 6
GRID = tuple((i, j) for i in range(N) for j in (i+1, i+WIDTH)
             if j < N and (j == i+WIDTH or j % WIDTH))
MODES = ('active', 'random_walk', 'no_practice', 'local_only', 'frozen',
         'shuffled', 'extended', 'oracle')


@dataclass(frozen=True)
class Board:
    depot: int
    goal: int
    start: tuple
    marks: tuple


def board(rng):
    while True:
        links = sorted(rng.sample(GRID, 14))
        seen = {0}
        for _ in range(N):
            for a, b in links:
                if a in seen or b in seen:
                    seen.update((a, b))
        if len(seen) == N:
            break
    marks = list(range(MARKS))*2 + rng.sample(range(MARKS), 2)
    rng.shuffle(marks)
    depot, goal = rng.randrange(3)*WIDTH, rng.randrange(3)*WIDTH+3
    if rng.randrange(2):
        depot, goal = goal, depot
    return Board(depot, goal, (*rng.sample(range(N), 2), FLOOR), tuple(zip(links, marks)))


def dataset(rep):
    rng = random.Random(3000000+rep)
    rules = [1, 1, 2, 2, 3, 3]
    rng.shuffle(rules)
    boards = []
    shapes = set()
    while len(boards) < TEST+1:
        b = board(rng)
        shape = tuple(link for link, _ in b.marks)
        if shape not in shapes:
            shapes.add(shape)
            boards.append(b)
    return tuple(rules), boards[0], boards[1:]


def layout(b, masks):
    return Layout(b.depot, b.goal, b.start, tuple((link, masks[m]) for link, m in b.marks))


def truth(rules):
    return {(i, m): bool(mask & (1 << i)) for i in range(2) for m, mask in enumerate(rules)}


def choice(b, state, beliefs, rng, active):
    # Breadth-first search through verified moves to the closest untested action.
    options = [[] for _ in range(N)]
    for (a, c), mark in b.marks:
        options[a].append((c, mark))
        options[c].append((a, mark))
    queue = deque((i, state[i], None) for i in range(2))
    seen = {(i, state[i]) for i in range(2)}
    direct = []
    while queue:
        candidates = []
        for _ in range(len(queue)):
            i, pos, first = queue.popleft()
            for dest, mark in options[pos]:
                move = first or (i, dest)
                if first is None:
                    direct.append(move)
                known = beliefs.get((i, mark))
                if known is None:
                    candidates.append(move)
                elif known and (i, dest) not in seen:
                    seen.add((i, dest))
                    queue.append((i, dest, move))
        if not active:
            break
        if candidates:
            return rng.choice(candidates)
    return rng.choice(direct)


@dataclass(frozen=True)
class Event:
    before: tuple
    action: tuple
    after: tuple
    mark: int | None
    prior: bool | None
    learned: bool
    knowledge: dict

    @property
    def passed(self):
        return self.after != self.before


def observe(world, marks, state, action, beliefs, update=True):
    i, dest = action
    mark = marks[edge(state[i], dest)] if dest < N else None
    prior = beliefs.get((i, mark))
    after = world.predict(state, action) or state
    learn = update and mark is not None
    if learn:
        beliefs[i, mark] = after != state
    return Event(state, action, after, mark, prior, learn and prior != (after != state),
                 beliefs.copy())


def practice(b, rules, seed, active=True):
    world = Model(layout(b, rules))
    marks = dict(b.marks)
    state = b.start
    rng = random.Random(seed)
    beliefs, events = {}, []
    for _ in range(2*PROBES):
        action = choice(b, state, beliefs, rng, active)
        event = observe(world, marks, state, action, beliefs)
        events.append(event)
        state = event.after
    return events


def prepare(rep):
    rules, train, tests = dataset(rep)
    trials = {name: practice(train, rules, 3100000+rep, name == 'active')
              for name in ('active', 'random_walk')}
    learned = trials['active'][PROBES-1].knowledge
    banks = dict(active=learned, random_walk=trials['random_walk'][PROBES-1].knowledge,
                 no_practice={}, local_only={}, frozen=learned,
                 shuffled={(i, (m+1)%MARKS): v for (i, m), v in learned.items()},
                 extended=trials['active'][-1].knowledge, oracle=truth(rules))
    return rules, train, tests, trials, banks


def estimate(b, beliefs, failed):
    # Unknown moves remain possible until contradicted. A local failure always
    # rules out this actor at the attempted link, in either direction.
    links = tuple((link, sum(1 << i for i in range(2)
                             if beliefs.get((i, mark), True) and (i, link) not in failed))
                  for link, mark in b.marks)
    return Layout(b.depot, b.goal, b.start, links)


def solve(b, initial, mode, world):
    beliefs, failed = initial.copy(), set()
    marks = dict(b.marks)
    state = b.start
    events, plan = [], ()
    while len(events) < STEPS and state[2] != INSTALLED:
        if not plan:
            planner = Search(estimate(b, beliefs, failed), Library(), 'unlimited')
            plan = planner.plan(state, STEPS-len(events))
            if not plan:
                break
        action, plan = plan[0], plan[1:]
        event = observe(world, marks, state, action, beliefs, mode not in ('local_only', 'frozen'))
        events.append(event)
        if not event.passed:
            actor, dest = action
            failed.add((actor, edge(state[actor], dest)))
            plan = ()
        state = event.after
    return events


def error(b, beliefs, rules):
    return sum((beliefs.get((i, m), 0.5)-bool(rules[m] & (1 << i)))**2
               for _, m in b.marks for i in range(2))/(2*len(b.marks))


def run(rep):
    rules, train, tests, trials, banks = prepare(rep)
    history, results = [], []
    for name, trial in trials.items():
        for step, e in enumerate(trial, 1):
            history.append(dict(rep=rep, policy=name, step=step, actor='AB'[e.action[0]],
                                origin=e.before[e.action[0]]+1, dest=e.action[1]+1, mark=e.mark+1,
                                passed=int(e.passed), learned=int(e.learned), known=len(e.knowledge)))
    for case, b in enumerate(tests):
        world = Model(layout(b, rules))
        for mode in MODES:
            initial = banks[mode]
            events = solve(b, initial, mode, world)
            final = events[-1].knowledge if events else initial
            results.append(dict(rep=rep, case=case, mode=mode, known=len(initial),
                                mse=round(error(b, initial, rules), 8),
                                end_mse=round(error(b, final, rules), 8),
                                success=int(bool(events) and events[-1].after[2] == INSTALLED),
                                steps=len(events), failures=sum(not e.passed for e in events),
                                updates=sum(e.learned for e in events),
                                actions=' '.join(action_name(e.action)+('' if e.passed else '!')
                                                 for e in events)))
    return history, results


def comparisons(rows, runs):
    draws = np.random.default_rng(3000).integers(runs, size=(10000, runs))
    grouped = {m: [r for r in rows if r['mode'] == m] for m in MODES}
    for left, right in [('active', 'random_walk'), ('active', 'no_practice'),
                        ('active', 'frozen'), ('no_practice', 'local_only'),
                        ('active', 'shuffled'), ('extended', 'active'), ('oracle', 'active')]:
        for metric in ('success', 'mse'):
            diff = np.array([a[metric]-b[metric] for a, b in zip(grouped[left], grouped[right])])
            means = diff.reshape(runs, TEST).mean(axis=1)
            lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
            yield dict(left=left, right=right, metric=metric, difference=round(means.mean(), 7),
                       low95=round(lo, 7), high95=round(hi, 7),
                       greater=int(sum(diff > 0)), equal=int(sum(diff == 0)), less=int(sum(diff < 0)))


def benchmark(start=PILOT, runs=RUNS, write=True):
    history, rows = [], []
    for rep in range(start, start+runs):
        h, r = run(rep)
        history.extend(h)
        rows.extend(r)
    pairs = list(comparisons(rows, runs))
    if write:
        for name, data in [('rules_learning', history), ('rules', rows), ('rules_pairs', pairs)]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(data)
    for mode in MODES:
        batch = [r for r in rows if r['mode'] == mode]
        print(mode, sum(r['success'] for r in batch), '/', len(batch),
              *(f"{k}={np.mean([r[k] for r in batch]):.4f}"
                for k in ('known', 'mse', 'end_mse', 'failures')))
    return rows, pairs


SIZE = (1140, 766)
COLORS = ((255, 193, 91), (106, 179, 255), (79, 218, 179), (205, 155, 255),
          (248, 131, 159), (150, 207, 99))
TITLES = ('Active exploration', 'Random walk', 'No practice', 'Local failures only',
          'Frozen rules', 'Shifted labels', 'Extended practice', 'Known rules')


class Replay:
    def __init__(self, rep, case, mode):
        rules, train, tests, trials, banks = prepare(rep)
        self.rep, self.case, self.mode = rep, case, mode
        self.train, self.board = train, tests[case]
        self.initial = banks[mode]
        self.practice = []
        if mode in ('active', 'random_walk', 'frozen', 'shuffled', 'extended'):
            policy = 'random_walk' if mode == 'random_walk' else 'active'
            self.practice = trials[policy][:(2 if mode == 'extended' else 1)*PROBES]
        self.events = solve(self.board, self.initial, mode, Model(layout(self.board, rules)))

    @property
    def start(self):
        return len(self.practice)+1 if self.practice else 0

    @property
    def length(self):
        return self.start+len(self.events)

    def frame(self, tick):
        training = tick < self.start
        if training:
            b, events, initial, step = self.train, self.practice, {}, tick
        else:
            b, events, initial = self.board, self.events, self.initial
            step = tick-self.start
        e = events[step-1] if step else None
        return training, b, events[:step], e.after if e else b.start, e.knowledge if e else initial


def panel(screen, replay, tick, paused):
    screen.fill(BG)
    training, b, history, state, beliefs = replay.frame(tick)
    last = history[-1] if history else None
    actor = last.action[0] if last else None
    mark = last.mark if last else None
    done = tick == replay.length

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, w, h, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, w, h), border_radius=radius)

    def xy(node):
        return 104+166*(node % WIDTH), 195+137*(node // WIDTH)

    label(28, 21, 'NEUROCATCH    /    30', MINT, 21)
    label(28, 47, 'Learning travel rules', INK, 35)
    label(361, 21, f'SET   {replay.rep-PILOT+1:02d}     /     TASK   {replay.case+1:02d}', MUTED, 19)
    label(361, 48, TITLES[MODES.index(replay.mode)], GOLD, 28)
    label(710, 21, 'PRACTICE' if training else 'NEW MAP', MUTED, 19)
    limit = len(replay.practice) if training else STEPS
    label(710, 48, f'Step   {len(history):02d} / {limit}', INK, 28)
    status = 'Paused' if paused else 'Exploring' if training else 'Delivering'
    if done:
        status = 'Installed' if state[2] == INSTALLED else 'No route in time'
    label(924, 21, 'STATUS', MUTED, 19)
    label(924, 48, status, PINK if done and state[2] != INSTALLED else MINT, 25)

    box(25, 101, 654, 454)
    label(46, 120, 'PRACTICE MAP' if training else 'DELIVERY MAP', INK, 20)
    label(265, 120, 'Numbers on paths identify the six markings', MUTED, 19)
    for link, m in b.marks:
        (x, y), (u, v) = map(xy, link)
        color = COLORS[m]
        if mark is not None and link == edge(last.before[actor], last.action[1]):
            pg.draw.line(screen, MINT if last.passed else PINK, (x, y), (u, v), 11)
        pg.draw.line(screen, color, (x, y), (u, v), 3)
        p, q = (x+u)//2, (y+v)//2
        pg.draw.circle(screen, color, (p, q), 13)
        label(p, q+1, m+1, BG, 19, True)
    for node in range(N):
        x, y = xy(node)
        border = MUTED
        if not training and node in (b.depot, b.goal):
            border = GOLD if node == b.depot else MINT
            box(x-28, y+30, 56, 20, CARD, 4)
            label(x, y+40, 'DEPOT' if node == b.depot else 'GOAL', border, 16, True)
        box(x-40, y-28, 80, 56, (42, 59, 83), 9)
        pg.draw.rect(screen, border, (x-40, y-28, 80, 56), 2, border_radius=9)
        label(x-31, y-19, node+1, border, 18)
        here = [i for i in range(2) if state[i] == node]
        for i in here:
            px = x+7 if len(here) == 1 else x-13+30*i
            pg.draw.circle(screen, (MINT, BLUE)[i], (px, y+7), 12)
            label(px, y+7, 'AB'[i], BG, 19, True)
            if state[2] == i:
                pg.draw.circle(screen, GOLD, (px, y+7), 15, 2)
        if not training and ((state[2] == FLOOR and node == b.depot) or
                             (state[2] == INSTALLED and node == b.goal)):
            box(x+15, y-19, 14, 9, GOLD, 2)
            box(x+29, y-17, 3, 5, GOLD, 1)

    box(695, 101, 420, 454)
    label(717, 122, 'PASSAGE PREDICTIONS', INK, 21)
    label(980, 122, f'{len(beliefs)} / 12 filled', GOLD, 19)
    label(723, 162, 'MARK', MUTED, 18)
    for i in range(2):
        label(887+136*i, 169, 'Carrier '+'AB'[i], (MINT, BLUE)[i], 20, True)
    for m, color in enumerate(COLORS):
        y = 204+38*m
        pg.draw.circle(screen, color, (745, y), 12)
        label(745, y, m+1, BG, 19, True)
        for i in range(2):
            x = 887+136*i
            value = beliefs.get((i, m))
            box(x-61, y-15, 122, 30, (35, 51, 72), 6)
            if mark == m and actor == i:
                pg.draw.rect(screen, GOLD, (x-61, y-15, 122, 30), 2, border_radius=6)
            label(x, y, 'Unknown' if value is None else 'Open' if value else 'Blocked',
                  MUTED if value is None else MINT if value else PINK, 20, True)
    pg.draw.line(screen, (62, 77, 97), (716, 427), (1094, 427))
    label(718, 446, 'OBSERVATION', MUTED, 18)
    if mark is not None:
        result = 'Passed' if last.passed else 'Blocked'
        label(718, 472, f'{"AB"[actor]}    {last.before[actor]+1} to {last.action[1]+1}    /    Mark {mark+1}    /    {result}',
              MINT if last.passed else PINK, 23)
        message = 'Updated all matching paths' if last.learned else 'Rule table unchanged'
        if not last.passed and not last.learned:
            message = 'Excluded only this path for '+'AB'[actor]
        label(718, 508, message, GOLD if last.learned else MUTED, 21)
    else:
        label(718, 476, action_name(last.action) if last else 'Ready to move', INK, 24)
        label(718, 508, 'Unknown paths can be tried', MUTED, 20)

    box(25, 570, 1090, 108)
    label(45, 586, 'RECENT ACTIONS', INK, 19)
    label(267, 586, 'Pink = failed move       Gold underline = rule updated', MUTED, 18)
    for i, e in enumerate(history[-16:]):
        x = 45+66*i
        box(x, 615, 60, 38, (44, 62, 84), 6)
        color = (MINT, BLUE)[e.action[0]] if e.passed else PINK
        label(x+30, 634, action_name(e.action), color, 18, True)
        if e.learned:
            box(x+9, 657, 42, 3, GOLD, 1)
    label(28, 699, 'LEFT / RIGHT   Task       G   Next set       M   Mode       D   Demo       F   Active / frozen       T   Skip practice', INK, 20)
    label(28, 729, 'SPACE   Pause / play       N   Next step       R   Replay       ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Learning travel rules')
    rep, case, mode, tick = PILOT, 0, 'active', 0
    replay = Replay(rep, case, mode)
    paused = False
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
            if key == pg.K_n:
                paused = True
                tick = min(replay.length, tick+1)
            if key == pg.K_t:
                tick = replay.start
            if key in (pg.K_m, pg.K_g, pg.K_d, pg.K_f, pg.K_r, pg.K_LEFT, pg.K_RIGHT):
                if key == pg.K_m:
                    mode = MODES[(MODES.index(mode)+1) % len(MODES)]
                if key == pg.K_g:
                    rep = PILOT+(rep-PILOT+1) % RUNS
                if key in (pg.K_LEFT, pg.K_RIGHT):
                    case = (case+(1 if key == pg.K_RIGHT else -1)) % TEST
                if key == pg.K_d:
                    rep, case, mode = PILOT+2, 19, 'active'
                    paused = True
                if key == pg.K_f:
                    mode = 'frozen' if mode == 'active' else 'active'
                replay = Replay(rep, case, mode)
                tick = replay.start+min(1, len(replay.events)) if key in (pg.K_d, pg.K_f) else 0
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 830:
            tick = min(replay.length, tick+1)
            last = now
        panel(screen, replay, tick, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
