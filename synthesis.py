"""Experiment 29. Synthesize and repair joint action sequences on unfamiliar routes."""
import csv
import heapq
import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from rendezvous import ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

WIDTH, HEIGHT = 4, 3
N = WIDTH * HEIGHT
FLOOR, INSTALLED = 2, 3
PICK, PASS, FIT = N, N+1, N+2
STEPS, BUDGET = 16, 240
PILOT, RUNS, TRAIN, TEST = 8, 64, 32, 32
MODES = ('reuse', 'cold', 'replay', 'no_repair', 'forget_fault', 'one_step',
         'random', 'unlimited', 'oracle', 'reuse_no_repair', 'reuse_small', 'cold_small',
         'reuse_large', 'cold_large')


def edge(a, b):
    return min(a, b), max(a, b)


def distance(a, b):
    return abs(a%WIDTH-b%WIDTH) + abs(a//WIDTH-b//WIDTH)


@dataclass(frozen=True)
class Layout:
    depot: int
    goal: int
    start: tuple
    # A bit per agent, 3 means either one can traverse the link.
    links: tuple


@dataclass(frozen=True)
class Task:
    layout: Layout
    fault: tuple | None


def generate(seed, blocked):
    rng = random.Random(seed)
    links = {}
    owner = rng.randrange(2)
    for x in range(WIDTH):
        for y in range(HEIGHT-1):
            i = x + y*WIDTH
            links[i, i+WIDTH] = 3
    for x in range(WIDTH-1):
        rows = rng.sample(range(HEIGHT), 2)
        for y in rows:
            i = x + y*WIDTH
            mask = 3 if x == 1 else 1 << (owner if x == 0 else 1-owner)
            links[i, i+1] = mask
        if x == 1:
            i = x + rng.choice(rows)*WIDTH
            hidden = (i, i+1)
        elif rng.random() < .35:
            i = x + rows[0]*WIDTH
            links[i, i+1] = 3
    depot, goal = rng.randrange(3)*WIDTH, rng.randrange(3)*WIDTH+3
    if rng.randrange(2):
        depot, goal = goal, depot
    a, b = rng.sample(range(N), 2)
    level = Layout(depot, goal, (a, b, FLOOR), tuple(sorted(links.items())))
    return Task(level, hidden if blocked else None)


def stream(rep):
    """No repeated visible layouts across training and test within a run."""
    seen = set()
    tasks = []
    for offset in range(1000):
        i = len(tasks)
        test = i >= TRAIN
        task = generate(2900000 + 1000*rep + offset, test and (i-TRAIN)%2 == 1)
        if task.layout in seen:
            continue
        tasks.append(task)
        seen.add(task.layout)
        if len(tasks) == TRAIN+TEST:
            return tasks[:TRAIN], tasks[TRAIN:]
    raise RuntimeError('Insufficient distinct layouts')


class Model:
    """The planner knows the action rules and visible links, never the hidden fault."""
    def __init__(self, layout, removed=None):
        self.layout = layout
        self.neighbors = [[[] for _ in range(N)] for _ in range(2)]
        for (a, b), mask in layout.links:
            if (a, b) != removed:
                for actor in range(2):
                    if mask & (1 << actor):
                        self.neighbors[actor][a].append(b)
                        self.neighbors[actor][b].append(a)

    def actions(self, state):
        if state[2] == INSTALLED:
            return
        for actor in range(2):
            pos, cargo = state[actor], state[2]
            if cargo == FLOOR and pos == self.layout.depot:
                yield actor, PICK
            if cargo == actor:
                if pos == self.layout.goal:
                    yield actor, FIT
                if pos == state[1-actor]:
                    yield actor, PASS
            for dest in self.neighbors[actor][pos]:
                yield actor, dest

    def predict(self, state, action):
        actor, dest = action
        a, b, cargo = state
        if cargo == INSTALLED or actor not in (0, 1):
            return None
        if dest == PICK and cargo == FLOOR and state[actor] == self.layout.depot:
            return a, b, actor
        if dest == PASS and cargo == actor and a == b:
            return a, b, 1-actor
        if dest == FIT and cargo == actor and state[actor] == self.layout.goal:
            return a, b, INSTALLED
        if dest in self.neighbors[actor][state[actor]]:
            return (a, dest, cargo) if actor else (dest, b, cargo)
        return None

    def lower_bound(self, state):
        # Ignore access restrictions and the need to coordinate a handoff.
        if state[2] == INSTALLED:
            return 0
        if state[2] == FLOOR:
            approach = min(distance(p, self.layout.depot) for p in state[:2])
            return approach + 1 + distance(self.layout.depot, self.layout.goal) + 1
        return distance(state[state[2]], self.layout.goal) + 1


class Library:
    """Index successful suffixes by positions, cargo and objective, ignoring the map."""
    def __init__(self):
        self.entries = defaultdict(dict)
        self.solutions = set()

    def key(self, layout, state):
        return state, layout.goal, layout.depot if state[2] == FLOOR else None

    def learn(self, layout, states, actions):
        if states[-1][2] != INSTALLED:
            return
        self.solutions.add(tuple(actions))
        for i, state in enumerate(states[:-1]):
            key = self.key(layout, state)
            tail = tuple(actions[i:])
            bank = self.entries[key]
            bank[tail] = bank.get(tail, 0)+1

    def recall(self, layout, state):
        bank = self.entries.get(self.key(layout, state), {})
        return sorted(bank, key=lambda tail: (-bank[tail], len(tail), tail))[:3]


class Search:
    def __init__(self, layout, library, mode):
        self.model = Model(layout)
        self.library, self.mode = library, mode
        self.limit = None if mode in ('unlimited', 'oracle') else BUDGET
        if mode.endswith('_small'):
            self.limit = BUDGET//2
        if mode.endswith('_large'):
            self.limit = BUDGET*2
        self.calls = self.hits = self.rejected = 0
        self.tail_length = 0
        self.cache = {}

    def revise(self, link):
        self.model = Model(self.model.layout, link)
        self.cache.clear()

    def simulate(self, state, action):
        key = state, action
        if key not in self.cache:
            if self.limit is not None and self.calls >= self.limit:
                raise StopIteration
            self.calls += 1
            self.cache[key] = self.model.predict(state, action)
        return self.cache[key]

    def recall(self, state, remaining):
        for tail in self.library.recall(self.model.layout, state):
            if len(tail) > remaining:
                continue
            cur = state
            for action in tail:
                cur = self.simulate(cur, action)
                if cur is None:
                    break
            if cur is not None and cur[2] == INSTALLED:
                self.hits += 1
                self.tail_length = len(tail)
                return tail
            self.rejected += 1
        return ()

    def plan(self, start, remaining):
        self.tail_length = 0
        try:
            if self.mode == 'replay':
                return self.recall(start, remaining)
            frontier = [(self.model.lower_bound(start), 0, start, ())]
            best = {start: 0}
            while frontier:
                bound, negative_steps, state, prefix = heapq.heappop(frontier)
                if bound > remaining:
                    break
                if best[state] != -negative_steps:
                    continue
                if state[2] == INSTALLED:
                    return prefix
                if self.mode.startswith('reuse'):
                    tail = self.recall(state, remaining-len(prefix))
                    if tail:
                        return prefix+tail
                for action in self.model.actions(state):
                    nxt = self.simulate(state, action)
                    steps = len(prefix)+1
                    if best.get(nxt, remaining+1) <= steps:
                        continue
                    best[nxt] = steps
                    score = steps+self.model.lower_bound(nxt)
                    heapq.heappush(frontier, (score, -steps, nxt, prefix+(action,)))
        except StopIteration:
            pass
        return ()


class Episode:
    def __init__(self, task, library, mode, seed=0):
        self.task, self.mode = task, mode
        self.world = Model(task.layout, task.fault)
        self.search = Search(task.layout, library, mode)
        if mode == 'oracle' and task.fault is not None:
            self.search.revise(task.fault)
        self.states = [task.layout.start]
        self.actions = []
        self.plans = []
        self.from_memory = []
        self.fault_step = self.revisions = self.handoffs = 0
        self.reason = ''
        self.rng = random.Random(seed)

    def finish(self):
        plan = ()
        while len(self.actions) < STEPS:
            state = self.states[-1]
            if not plan:
                if self.mode == 'random':
                    plan = (self.rng.choice(list(self.search.model.actions(state))),)
                elif self.mode == 'one_step':
                    candidates = list(self.search.model.actions(state))
                    self.rng.shuffle(candidates)
                    try:
                        plan = (min(candidates, key=lambda a: self.search.model.lower_bound(
                            self.search.simulate(state, a))),)
                    except StopIteration:
                        plan = ()
                else:
                    plan = self.search.plan(state, STEPS-len(self.actions))
                if not plan:
                    self.reason = ('Budget exhausted' if self.search.calls == self.search.limit
                                   else 'No plan found')
                    break
                self.plans.append((len(self.actions), plan, self.search.calls, self.search.tail_length))
            self.from_memory.append(len(plan) <= self.search.tail_length)
            action, plan = plan[0], plan[1:]
            self.actions.append(action)
            actual = self.world.predict(state, action)
            if actual is None:
                # A predicted move failed. Learn only the missing link, then
                # start from the last observed state with the remaining budget.
                if not self.fault_step:
                    self.fault_step = len(self.actions)
                self.states.append(state)
                if self.mode in ('no_repair', 'reuse_no_repair'):
                    self.reason = 'Stopped at failure'
                    break
                if self.mode != 'forget_fault':
                    self.search.revise(edge(state[action[0]], action[1]))
                    self.revisions += 1
                plan = ()
            else:
                self.states.append(actual)
                self.handoffs += int(action[1] == PASS)
                if actual[2] == INSTALLED:
                    self.reason = 'Installed'
                    break
        if not self.reason:
            self.reason = 'Time limit'
        return self

    def row(self, rep, index):
        unbroken = tuple(a for i, a in enumerate(self.actions) if self.states[i] != self.states[i+1])
        return dict(rep=rep, case=index, mode=self.mode, blocked=int(self.task.fault is not None),
                    depot=self.task.layout.depot+1, goal=self.task.layout.goal+1,
                    start_a=self.states[0][0]+1, start_b=self.states[0][1]+1,
                    trained_sequences=len(self.search.library.solutions),
                    reused_steps=sum(self.from_memory),
                    novel=int(self.states[-1][2] == INSTALLED and unbroken not in self.search.library.solutions),
                    success=int(self.states[-1][2] == INSTALLED), steps=len(self.actions),
                    calls=self.search.calls, hits=self.search.hits, rejected=self.search.rejected,
                    fault_step=self.fault_step, revisions=self.revisions, handoffs=self.handoffs,
                    outcome=self.reason, actions=' '.join(action_name(a) for a in self.actions))


def action_name(action):
    actor, dest = action
    name = ('Pick', 'Pass', 'Fit')[dest-N] if dest >= N else str(dest+1)
    return 'AB'[actor]+'-'+name


def prepare(rep):
    train, test = stream(rep)
    library = Library()
    for task in train:
        episode = Episode(task, library, 'unlimited').finish()
        library.learn(task.layout, episode.states, episode.actions)
    return library, test


def run(rep):
    library, test = prepare(rep)
    return [Episode(task, library, mode, rep*TEST+i).finish().row(rep, i)
            for i, task in enumerate(test) for mode in MODES]


def comparisons(rows):
    values = {mode: np.array([r['success'] for r in rows if r['mode'] == mode])
              for mode in MODES}
    draws = np.random.default_rng(2900).integers(RUNS, size=(10000, RUNS))
    for left, right in [('reuse', 'cold'), ('reuse_small', 'cold_small'),
                        ('reuse_large', 'cold_large'), ('reuse', 'reuse_no_repair'),
                        ('cold', 'no_repair'), ('cold', 'forget_fault'), ('cold', 'one_step'),
                        ('reuse', 'replay'), ('unlimited', 'oracle')]:
        diff = values[left] - values[right]
        means = 100*diff.reshape(RUNS, TEST).mean(axis=1)
        lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
        yield dict(left=left, right=right, difference_pp=round(float(means.mean()), 4),
                   low95=round(float(lo), 4), high95=round(float(hi), 4),
                   wins=int(sum(diff > 0)), ties=int(sum(diff == 0)), losses=int(sum(diff < 0)))


def benchmark():
    rows = [r for rep in range(PILOT, PILOT+RUNS) for r in run(rep)]
    for name, records in [('synthesis', rows), ('synthesis_pairs', list(comparisons(rows)))]:
        with open(ROOT / (name+'.csv'), 'w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    for mode in MODES:
        batch = [r for r in rows if r['mode'] == mode]
        print(mode, sum(r['success'] for r in batch), '/', len(batch))


SIZE = (1140, 756)
TITLES = ('Search + memory', 'Fresh search', 'Replay only', 'Stop at failure', 'Ignore fault',
          'One-step lookahead', 'Random actions', 'No compute cap', 'Known fault',
          'Memory, no repair', 'Memory / 120', 'Fresh / 120', 'Memory / 480', 'Fresh / 480')


def panel(screen, episode, step, rep, case, paused):
    screen.fill(BG)
    task = episode.task
    layout = task.layout
    state = episode.states[step]
    done = step == len(episode.actions)
    detected = bool(episode.fault_step and episode.fault_step <= step)
    visible = detected or episode.mode == 'oracle'
    current = [row for row in episode.plans if row[0] <= step]
    start, plan, calls, tail = current[-1] if current else (0, (), 0, 0)
    if done:
        calls = episode.search.calls
    upcoming = plan[step-start:] if not done else ()
    if done:
        status = episode.reason
    elif detected and step == episode.fault_step:
        status = 'Route revised' if episode.revisions else 'Move failed'
    else:
        status = 'Paused' if paused else 'Executing'

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    def xy(node):
        return 107 + 168*(node % WIDTH), 199 + 131*(node // WIDTH)

    label(28, 20, 'NEUROCATCH    /    29', MINT, 22)
    label(28, 48, 'Plan synthesis', INK, 37)
    label(342, 20, f'SET   {rep-PILOT+1:02d}    /    TASK   {case+1:02d}', MUTED, 20)
    label(342, 48, TITLES[MODES.index(episode.mode)], GOLD, 29)
    label(721, 20, 'EXECUTION', MUTED, 20)
    label(721, 48, f'Step  {step:02d} / {STEPS}', INK, 29)
    label(924, 20, 'STATUS', MUTED, 20)
    label(924, 48, status, PINK if done and state[2] != INSTALLED else MINT, 25)

    box(25, 105, 671, 450)
    label(46, 124, 'A only', MINT, 19)
    label(151, 124, 'B only', BLUE, 19)
    label(254, 124, 'Both', MUTED, 19)
    label(360, 124, 'Planned path', GOLD, 19)
    label(529, 124, 'Broken link', PINK, 19)
    for link, access in layout.links:
        p, q = map(xy, link)
        if link == task.fault and visible:
            pg.draw.line(screen, PINK, p, q, 3)
            x, y = (p[0]+q[0])//2, (p[1]+q[1])//2
            pg.draw.circle(screen, BG, (x, y), 14)
            for sign in (-1, 1):
                pg.draw.line(screen, PINK, (x-6, y-sign*6), (x+6, y+sign*6), 3)
        else:
            pg.draw.line(screen, (MINT, BLUE, MUTED)[access-1], p, q, 5)
    positions = list(state[:2])
    for actor, action in upcoming:
        if action < N:
            x, y = xy(positions[actor])
            a, b = xy(action)
            for n in range(3, 8):
                pg.draw.circle(screen, GOLD, (x+(a-x)*n//10+8*(x == a),
                                              y+(b-y)*n//10+8*(y == b)), 4)
            positions[actor] = action
    for node in range(N):
        x, y = xy(node)
        color = GOLD if node == layout.depot else MINT if node == layout.goal else MUTED
        box(x-41, y-30, 82, 60, (42, 59, 83), 9)
        pg.draw.rect(screen, color, (x-41, y-30, 82, 60), 2, border_radius=9)
        label(x-30, y-20, node+1, color, 19)
        if node in (layout.depot, layout.goal):
            box(x-31, y+33, 62, 20, CARD, 4)
            label(x, y+43, 'DEPOT' if node == layout.depot else 'SOCKET', color, 17, True)
        here = [i for i in range(2) if state[i] == node]
        for i in here:
            px = x+7 if len(here)==1 else x-13+31*i
            pg.draw.circle(screen, (MINT, BLUE)[i], (px, y+6), 13)
            label(px, y+6, 'AB'[i], BG, 20, True)
            if state[2] == i:
                pg.draw.circle(screen, GOLD, (px, y+6), 16, 2)
        if ((state[2] == FLOOR and node == layout.depot) or
                (state[2] == INSTALLED and node == layout.goal)):
            box(x+17, y-22, 15, 10, GOLD, 2)
            box(x+31, y-19, 3, 4, GOLD, 1)

    box(710, 105, 405, 450)
    label(732, 126, 'BATTERY', MUTED, 19)
    label(732, 151, ('Carried by A', 'Carried by B', 'At depot', 'Installed')[state[2]], INK, 27)
    label(925, 126, 'SIMULATIONS', MUTED, 19)
    label(925, 151, f'{calls} / {episode.search.limit or "open"}', INK, 27)
    pg.draw.line(screen, (58, 74, 96), (732, 193), (1093, 193))
    label(732, 211, 'NEXT ACTIONS', INK, 20)
    label(969, 211, 'SOURCE', MUTED, 18)
    for i, (actor, action) in enumerate(upcoming[:7]):
        y = 249+i*31
        cached = len(upcoming)-i <= tail
        description = f'Move to {action+1}' if action < N else (
            'Pick up battery', 'Hand off battery', 'Install battery')[action-N]
        label(734, y, 'AB'[actor], (MINT, BLUE)[actor], 22)
        label(771, y, description, INK, 21)
        label(972, y, 'Memory' if cached else 'Search', GOLD if cached else MUTED, 19)
    if not upcoming:
        label(732, 251, episode.reason, MINT if state[2] == INSTALLED else PINK, 23)
    pg.draw.line(screen, (58, 74, 96), (732, 472), (1093, 472))
    if detected:
        u, v = task.fault
        label(732, 488, f'Step {episode.fault_step}    Link {u+1} - {v+1} failed', PINK, 22)
        label(732, 518, 'Excluded from new plan' if episode.revisions else 'No model update', MUTED, 20)
    else:
        label(732, 488, 'Known fault' if visible and task.fault else 'No failed moves', MUTED, 22)
        label(732, 518, f'{len(episode.search.library.solutions)} stored solutions', GOLD, 20)

    box(25, 570, 1090, 108)
    label(45, 586, 'EXECUTED ACTIONS', INK, 19)
    label(281, 586, 'Gold marks a reused action', GOLD, 18)
    for i in range(STEPS):
        x = 45 + 66*i
        past = i < step
        failed = past and episode.states[i] == episode.states[i+1]
        color = PINK if failed else (MINT, BLUE)[episode.actions[i][0]] if past else MUTED
        box(x, 616, 60, 38, (44, 62, 84) if past else BG, 6)
        label(x+30, 635, action_name(episode.actions[i]) if past else i+1, color, 18, True)
        if past and episode.from_memory[i]:
            box(x+9, 658, 42, 3, GOLD, 1)
    label(27, 710, 'LEFT / RIGHT   Task      M   Mode      G   Next set      D   Fault demo      R   Replay      SPACE   Pause      N   Step      ESC   Close', INK, 21)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Plan synthesis')
    rep, case, mode = PILOT, 0, 0
    library, test = prepare(rep)

    def load_case():
        return Episode(test[case], library, MODES[mode], rep*TEST+case).finish()

    episode = load_case()
    paused = False
    step = 0
    last = pg.time.get_ticks()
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
            if key == pg.K_n:
                paused = single = True
            if key in (pg.K_m, pg.K_g, pg.K_d, pg.K_r, pg.K_LEFT, pg.K_RIGHT):
                if key == pg.K_m:
                    mode = (mode+1) % len(MODES)
                if key == pg.K_d:
                    rep, case, mode = PILOT, 29, 0
                    library, test = prepare(rep)
                if key == pg.K_g:
                    rep = PILOT + (rep-PILOT+1) % RUNS
                    library, test = prepare(rep)
                if key in (pg.K_LEFT, pg.K_RIGHT):
                    case = (case+(1 if key == pg.K_RIGHT else -1)) % TEST
                episode = load_case()
                step = 0
                last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if single or (not paused and now-last >= 900):
            step = min(len(episode.actions), step+1)
            last = now
        panel(screen, episode, step, rep, case, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
