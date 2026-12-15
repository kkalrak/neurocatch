"""Experiment 38. Self-generated exploration goals before a hidden two-stop request."""
import csv
import heapq
import random
from collections import deque
from dataclasses import dataclass

import numpy as np

from routing import ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

W, H = 7, 5
ROOMS = tuple(range(W*H))
HOME = len(ROOMS)//2
PILOT, RUNS, TASKS, STEPS, SLACK = 16, 128, 16, 36, 2
NEIGHBORS = tuple(tuple(v for v in ROOMS if abs(v%W-u%W)+abs(v//W-u//W) == 1)
                  for u in ROOMS)
DOORS = tuple((u, v) for u in ROOMS for v in NEIGHBORS[u] if u < v)
POLICIES = ('curious', 'no_repair', 'no_shortcut', 'nearest', 'random_goal', 'local', 'walk')
MODES = POLICIES+('open_only', 'blocked_only', 'cold', 'complete')


def edge(u, v):
    return min(u, v), max(u, v)


def generate(rep, loop_rate=.25):
    rng = random.Random(3800000+rep)
    links = list(DOORS)
    rng.shuffle(links)
    # Build a connected maze before adding loops.
    groups = list(ROOMS)
    opened = set()
    for u, v in links:
        a, b = groups[u], groups[v]
        if a != b:
            groups = [a if x == b else x for x in groups]
            opened.add((u, v))
        elif rng.random() < loop_rate:
            opened.add((u, v))
    return frozenset(opened)


def requests(rep):
    rng = random.Random(3810000+rep)
    pairs = [(a, b) for a in ROOMS for b in ROOMS if a != b and HOME not in (a, b)]
    return rng.sample(pairs, TASKS)


def routes(start, opened):
    paths = {start: ()}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in NEIGHBORS[u]:
            if v not in paths and edge(u, v) in opened:
                paths[v] = paths[u]+(v,)
                queue.append(v)
    return paths


@dataclass(frozen=True)
class Goal:
    kind: str
    target: int
    path: tuple
    value: float


@dataclass(frozen=True)
class Event:
    origin: int
    dest: int
    goal: Goal
    fresh: bool
    outcome: str
    alternate: tuple = ()

    @property
    def passed(self):
        return self.outcome not in ('revised', 'retired', 'blocked')


class Explorer:
    """Learns only from one-bit feedback on the door it actually attempts."""
    def __init__(self, rep, policy):
        self.policy = policy
        self.pos = HOME
        self.visited = {HOME}
        self.opened, self.blocked = set(), set()
        self.goal = None
        self.rng = random.Random(3820000+rep)
        self.preference = {d: self.rng.random() for d in DOORS}
        self.events = []

    def candidates(self, remaining, retry=None):
        paths = routes(self.pos, self.opened)
        unknown = set(DOORS)-self.opened-self.blocked
        options = []
        for u, prefix in paths.items():
            cost = len(prefix)+1
            if cost > remaining:
                continue
            for v in NEIGHBORS[u]:
                if edge(u, v) not in unknown or (retry is not None and v != retry):
                    continue
                if v not in self.visited:
                    # Favor new rooms with several still-untested exits.
                    exits = sum(edge(v, x) in unknown for x in NEIGHBORS[v])-1
                    value = (1+.30*exits)/cost
                    kind = 'discover'
                else:
                    if retry is not None or self.policy == 'no_shortcut':
                        continue
                    saving = len(routes(u, self.opened)[v])-1
                    value = .24*saving/cost
                    kind = 'shortcut'
                options.append(Goal(kind, v, prefix+(v,), value))
        return options

    def choose(self, remaining):
        if self.policy in ('walk', 'local'):
            choices = [v for v in NEIGHBORS[self.pos] if edge(self.pos, v) not in self.blocked]
            if self.policy == 'local':
                choices = [v for v in choices if edge(self.pos, v) not in self.opened] or choices
            v = self.rng.choice(choices)
            return Goal('step', v, (v,), 0.)
        options = self.candidates(remaining)
        if not options:
            # No remaining goal can be tested in time. Use a verified move.
            v = self.rng.choice([v for v in NEIGHBORS[self.pos] if edge(self.pos, v) in self.opened])
            return Goal('step', v, (v,), 0.)
        if self.policy == 'random_goal':
            return self.rng.choice(options)
        def rank(g):
            link = edge(g.path[-2] if len(g.path) > 1 else self.pos, g.target)
            score = -len(g.path) if self.policy == 'nearest' else g.value
            return score, self.preference[link]
        return max(options, key=rank)

    def act(self, remaining):
        fresh = self.goal is None
        if fresh:
            self.goal = self.choose(remaining)
        return self.goal.path[0], fresh

    def observe(self, passed, fresh, remaining):
        g = self.goal
        u, v = self.pos, g.path[0]
        self.goal = None
        alternate = ()
        if passed:
            self.opened.add(edge(u, v))
            self.visited.add(v)
            self.pos = v
            outcome = 'reached'
            if len(g.path) > 1:
                self.goal = Goal(g.kind, g.target, g.path[1:], g.value)
                outcome = 'moving'
        else:
            self.blocked.add(edge(u, v))
            outcome = 'blocked' if g.kind == 'step' else 'retired'
            if g.kind == 'discover' and self.policy != 'no_repair':
                options = self.candidates(min(remaining, 3), g.target)
                if options:
                    self.goal = min(options, key=lambda c: (len(c.path), c.path))
                    alternate = self.goal.path
                    outcome = 'revised'
        self.events.append(Event(u, v, g, fresh, outcome, alternate))


def explore(rep, policy, maze):
    agent = Explorer(rep, policy)
    for i in range(STEPS):
        dest, fresh = agent.act(STEPS-i)
        agent.observe(edge(agent.pos, dest) in maze, fresh, STEPS-i-1)
    return agent


def plan(start, target, opened, blocked):
    # Integer costs 4:5 prefer verified routes while allowing unseen doors.
    queue = [(0, start, ())]
    best = {start: 0}
    while queue:
        cost, u, path = heapq.heappop(queue)
        if u == target:
            return path
        if best[u] != cost:
            continue
        for v in NEIGHBORS[u]:
            d = edge(u, v)
            if d in blocked:
                continue
            new = cost+(4 if d in opened else 5)
            if new < best.get(v, 10**6):
                best[v] = new
                heapq.heappush(queue, (new, v, path+(v,)))
    raise ValueError('No route even on the optimistic map')


def solve(maze, memory, task, budget):
    opened, blocked = map(set, memory)
    pos, index, path = HOME, 0, ()
    events = []
    while len(events) < budget and index < len(task):
        if not path:
            path = plan(pos, task[index], opened, blocked)
        dest, path = path[0], path[1:]
        d = edge(pos, dest)
        passed = d in maze
        events.append((pos, dest, passed))
        if passed:
            opened.add(d)
            pos = dest
            if pos == task[index]:
                index += 1
        else:
            blocked.add(d)
            path = ()
    return index == len(task), events


def memory(mode, agents, maze):
    if mode == 'complete':
        return maze, set(DOORS)-maze
    if mode == 'cold':
        return set(), set()
    agent = agents[mode] if mode in POLICIES else agents['curious']
    return (set() if mode == 'blocked_only' else agent.opened,
            set() if mode == 'open_only' else agent.blocked)


def snapshot(events):
    opened, blocked = set(), set()
    for e in events:
        (opened if e.passed else blocked).add(edge(e.origin, e.dest))
    return opened, blocked


def resolutions(events):
    """Count goals that eventually succeed after one or more failed attempts."""
    revised = False
    total = recovered = 0
    for e in events:
        if e.fresh:
            revised = False
        if e.alternate and not revised:
            total += 1
            revised = True
        if revised and e.outcome == 'reached':
            recovered += 1
    return total, recovered


def run(rep):
    maze = generate(rep)
    agents = {m: explore(rep, m, maze) for m in POLICIES}
    stats, history, rows, progress = [], [], [], []
    for m, a in agents.items():
        retried, recovered = resolutions(a.events)
        stats.append(dict(rep=rep, policy=m, rooms=len(a.visited), opened=len(a.opened),
                          blocked=len(a.blocked), tested=len(a.opened)+len(a.blocked),
                          goals=sum(e.fresh and e.goal.kind != 'step' for e in a.events),
                          discoveries=sum(e.outcome == 'reached' and e.goal.kind == 'discover' for e in a.events),
                          shortcuts=sum(e.outcome == 'reached' and e.goal.kind == 'shortcut' for e in a.events),
                          revised=sum(e.outcome == 'revised' for e in a.events),
                          retried_goals=retried, recovered=recovered,
                          retired=sum(e.outcome == 'retired' for e in a.events)))
        if m == 'curious':
            for step, e in enumerate(a.events, 1):
                history.append(dict(rep=rep, step=step, origin=e.origin+1, dest=e.dest+1,
                                    kind=e.goal.kind, target=e.goal.target+1, fresh=int(e.fresh),
                                    value=round(e.goal.value, 5), outcome=e.outcome,
                                    alternate=' '.join(str(v+1) for v in e.alternate)))
    distances = {u: routes(u, maze) for u in ROOMS}
    checkpoints = {k: snapshot(agents['curious'].events[:k]) for k in (0, 12, 24, 36)}
    for case, (first, second) in enumerate(requests(rep)):
        shortest = len(distances[HOME][first])+len(distances[first][second])
        for k, remembered in checkpoints.items():
            ok, steps = solve(maze, remembered, (first, second), shortest+4)
            progress.append(dict(rep=rep, case=case, explored=k, doors=sum(map(len, remembered)),
                                 exact=int(ok and len(steps) == shortest),
                                 plus2=int(ok and len(steps) <= shortest+2), plus4=int(ok)))
        for m in MODES:
            ok, steps = solve(maze, memory(m, agents, maze), (first, second), shortest+SLACK)
            rows.append(dict(rep=rep, case=case, mode=m, first=first+1, second=second+1,
                             shortest=shortest, success=int(ok), steps=len(steps),
                             collisions=sum(not passed for _, _, passed in steps)))
    return rows, stats, history, progress


def comparisons(rows, runs):
    draws = np.random.default_rng(3800).integers(runs, size=(10000, runs))
    outcomes = {m: np.array([r['success'] for r in rows if r['mode'] == m]) for m in MODES}
    for m in MODES[1:]:
        diff = outcomes['curious']-outcomes[m]
        means = diff.reshape(runs, TASKS).mean(axis=1)*100
        lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
        yield dict(left='curious', right=m, difference_pp=round(means.mean(), 5),
                   low95=round(lo, 5), high95=round(hi, 5),
                   wins=int(sum(diff > 0)), ties=int(sum(diff == 0)), losses=int(sum(diff < 0)))


def benchmark(start=PILOT, runs=RUNS, write=True):
    rows, stats, history, progress = [], [], [], []
    for rep in range(start, start+runs):
        r, a, h, p = run(rep)
        rows.extend(r)
        stats.extend(a)
        history.extend(h)
        progress.extend(p)
    pairs = list(comparisons(rows, runs))
    if write:
        for name, batch in [('frontier', rows), ('frontier_exploration', stats),
                            ('frontier_goals', history), ('frontier_progress', progress),
                            ('frontier_pairs', pairs)]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(batch[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(batch)
    for m in MODES:
        subset = [r for r in rows if r['mode'] == m]
        explored = [r for r in stats if r['policy'] == m]
        print(m, sum(r['success'] for r in subset), '/', len(subset),
              *(f'{k}={np.mean([r[k] for r in explored]):.2f}'
                for k in ('rooms', 'tested', 'revised', 'retired', 'shortcuts') if explored))
    return rows, stats, history, progress, pairs


SIZE = (1140, 754)


@dataclass
class Replay:
    rep: int
    mode: str
    case: int
    cold: bool
    events: list
    task: tuple
    budget: int
    steps: list


def replay(rep, mode, case, cold):
    maze = generate(rep)
    events = explore(rep, mode, maze).events
    a, b = requests(rep)[case]
    budget = len(routes(HOME, maze)[a])+len(routes(a, maze)[b])+SLACK
    _, steps = solve(maze, (set(), set()) if cold else snapshot(events), (a, b), budget)
    return Replay(rep, mode, case, cold, events, (a, b), budget, steps)


def draw_map(screen, label, opened, blocked, pos, target, path):
    def point(room):
        return 85+94*(room % W), 184+84*(room//W)

    label(48, 122, 'ROOM MAP', INK, 20)
    for x, word, tint in [(194, 'Unknown', MUTED), (304, 'Open', MINT), (390, 'Blocked', PINK),
                          (495, 'Goal', GOLD), (580, 'Agent', BLUE)]:
        pg.draw.circle(screen, tint, (x, 129), 4)
        label(x+11, 122, word, tint, 18)

    for d in DOORS:
        start, end = map(point, d)
        if d in opened:
            pg.draw.line(screen, MINT, start, end, 4)
        elif d in blocked:
            x, y = ((a+b)//2 for a, b in zip(start, end))
            for dy in (-7, 7):
                pg.draw.line(screen, PINK, (x-7, y-dy), (x+7, y+dy), 3)
        else:
            for j in range(3, 8):
                xy = tuple(round(a+(b-a)*j/10) for a, b in zip(start, end))
                pg.draw.circle(screen, (93, 111, 132), xy, 2)
    for u, v in zip((pos,)+path, path):
        x, y = point(u)
        dx, dy = (b-a for a, b in zip((x, y), point(v)))
        for j in range(3, 8):
            pg.draw.circle(screen, GOLD, (round(x+dx*j/10), round(y+dy*j/10)), 3)
    seen = {HOME}.union(*opened)
    for v in ROOMS:
        xy = point(v)
        pg.draw.circle(screen, BLUE if v == pos else BG, xy, 21)
        if v != pos:
            pg.draw.circle(screen, MINT if v in seen else (69, 87, 108), xy, 21, 2)
        if v == target:
            pg.draw.circle(screen, GOLD, xy, 25, 3)
        label(*xy, v+1, BG if v == pos else INK if v in seen else MUTED, 23, True)
    return seen


def panel(screen, episode, testing, tick, paused):
    screen.fill(BG)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    trail = episode.events[:STEPS if testing else tick]
    opened, blocked = snapshot([] if testing and episode.cold else trail)
    pos, path, target = HOME, (), None
    title, action, detail, color = 'Ready to explore', 'Start in room 18', 'No request yet', MINT
    if testing:
        index = 0
        for u, v, passed in episode.steps[:tick]:
            (opened if passed else blocked).add(edge(u, v))
            pos = v if passed else u
            if pos == episode.task[index]:
                index += 1
            action = f'{u+1}  >  {v+1}    ' + ('passed' if passed else 'blocked')
        if not tick:
            action = 'Start in room 18'
        title = 'Request complete'
        if index < 2:
            target = episode.task[index]
            path = plan(pos, target, opened, blocked)
            title = f'Visit room {target+1}'
            color = GOLD
            if tick == episode.budget:
                title, path, color = 'Out of moves', (), PINK
        a, b = episode.task
        detail = f'Order    {a+1}  then  {b+1}       Reached    {index} / 2'
    elif trail:
        e = trail[-1]
        pos = e.dest if e.passed else e.origin
        target = e.goal.target
        verb = dict(discover='Discover', shortcut='Shortcut to', step='Step to')[e.goal.kind]
        title = f'{verb} room {target+1}'
        action = f'{e.origin+1}  >  {e.dest+1}    ' + ('passed' if e.passed else 'blocked')
        detail = dict(moving='Following known doors', reached='Reached the goal',
                      revised='Trying another entrance', retired='Released this goal',
                      blocked='Stayed in place')[e.outcome]
        color = GOLD if e.outcome in ('moving', 'revised') else MINT if e.passed else PINK
        path = e.alternate or (e.goal.path[1:] if e.outcome == 'moving' else ())

    label(26, 19, 'NEUROCATCH    /    38', MINT, 21)
    label(26, 46, 'Self-directed goals', INK, 35)
    name = episode.mode.replace('_', ' ').title()
    phase = f'Request {episode.case+1:02d}' if testing else 'Exploration'
    limit = episode.budget if testing else STEPS
    for x, caption, value in [(385, 'MAP', f'{episode.rep-PILOT+1:03d}'), (515, 'POLICY', name),
                              (744, 'PHASE', phase), (967, 'MOVES', f'{tick:02d}  /  {limit}')]:
        label(x, 19, caption, MUTED, 19)
        label(x, 46, value, INK, 28)

    for rect in [(24, 100, 686, 480), (726, 100, 390, 229),
                 (726, 345, 390, 235), (24, 596, 1092, 75)]:
        pg.draw.rect(screen, CARD, rect, border_radius=12)
    seen = draw_map(screen, label, opened, blocked, pos, target, path)

    label(750, 122, 'CURRENT GOAL', MUTED, 19)
    label(750, 153, title, color, 34)
    label(750, 199, action, INK, 24)
    label(750, 234, detail, color, 23)
    if path:
        route = ' > '.join(str(u+1) for u in (pos,)+path[:6])
        label(750, 284, route+(' ...' if len(path) > 6 else ''), GOLD, 21)
    label(750, 368, 'MAP MEMORY', MUTED, 19)
    state = ('Cold start' if episode.cold else 'After 36 moves') if testing else 'Learning'
    label(950, 368, state, BLUE, 20)
    for i, (caption, count, total, tint) in enumerate([
            ('Rooms visited', len(seen), len(ROOMS), BLUE),
            ('Doors tested', len(opened)+len(blocked), len(DOORS), MINT)]):
        y = 402+i*57
        label(750, y, caption, INK, 21)
        label(1014, y, f'{count} / {total}', tint, 21)
        pg.draw.rect(screen, BG, (750, y+26, 338, 7), border_radius=3)
        if count:
            pg.draw.rect(screen, tint, (750, y+26, round(338*count/total), 7), border_radius=3)
    label(750, 532, f'Open    {len(opened)}', MINT)
    label(938, 532, f'Blocked    {len(blocked)}', PINK)

    retried, recovered = resolutions(trail)
    retired = sum(e.outcome == 'retired' for e in trail)
    label(48, 615, 'EXPLORATION', MUTED, 18)
    label(48, 640, 'Goals retried    '+str(retried), GOLD)
    label(284, 640, 'Recovered    '+str(recovered), MINT)
    label(525, 640, 'Retired    '+str(retired), PINK)
    label(792, 621, 'Paused' if paused else 'Playing', INK, 21)
    pg.draw.rect(screen, BG, (895, 625, 190, 9), border_radius=4)
    if tick:
        pg.draw.rect(screen, BLUE, (895, 625, round(190*tick/limit), 9), border_radius=4)
    label(26, 691, 'D   Detour demo      T   Explore / test      C   Toggle test memory      Left / Right   Request      M   Policy      G   Next map', INK, 20)
    label(26, 722, 'SPACE   Play / pause      B / N   Step back / forward      E   End      R   Replay      ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Self-directed goals')
    rep, mode, case, cold = PILOT, 'curious', 2, False
    testing, tick, paused = False, 0, False
    episode = replay(rep, mode, case, cold)
    last = pg.time.get_ticks()
    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return
            if event.type != pg.KEYDOWN:
                continue
            key = event.key
            limit = len(episode.steps) if testing else STEPS
            if key == pg.K_ESCAPE:
                return
            if key == pg.K_SPACE:
                paused = not paused
            if key in (pg.K_b, pg.K_n):
                tick = max(0, min(limit, tick+(1 if key == pg.K_n else -1)))
                paused = True
            if key == pg.K_e:
                tick, paused = limit, True
            if key == pg.K_r:
                tick, paused = 0, False
            if key in (pg.K_m, pg.K_g, pg.K_d, pg.K_t, pg.K_c, pg.K_LEFT, pg.K_RIGHT):
                tick = 0
                if key == pg.K_m:
                    mode = POLICIES[(POLICIES.index(mode)+1) % len(POLICIES)]
                if key == pg.K_g:
                    rep = PILOT+(rep-PILOT+1) % RUNS
                if key == pg.K_d:
                    rep, mode, case, cold = PILOT, 'curious', 2, False
                    testing, tick, paused = False, 30, True
                if key == pg.K_t:
                    testing = not testing
                if key == pg.K_c:
                    testing, cold = True, not cold
                if key in (pg.K_LEFT, pg.K_RIGHT):
                    testing = True
                    case = (case+(1 if key == pg.K_RIGHT else -1)) % TASKS
                episode = replay(rep, mode, case, cold)
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 520:
            limit = len(episode.steps) if testing else STEPS
            tick = min(limit, tick+1)
            paused = tick == limit
            last = now
        panel(screen, episode, testing, tick, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
