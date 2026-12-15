"""Experiment 39. Learn exploration priorities from routes certified by experience."""
import csv
import math
import random
from dataclasses import dataclass, replace

import numpy as np

import frontier as f
from frontier import ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

TRAIN, ROUNDS, POPULATION, ELITES, BATCH = 1000, 8, 20, 5, 24
TESTS = {'regular': (2000, .25), 'tree': (3000, 0.)}
RUNS = 128
FEATURES = ('near', 'discover', 'exits', 'central', 'saving', 'retry')
SEEDS = (3900, 3901, 3902)
MODES = ('learned', 'neutral', 'persist', 'switch', 'fixed', 'rescore', 'untrained', 'seed2', 'seed3')
PAIRS = len(f.ROOMS)*(len(f.ROOMS)-1)//2
DISTANCE = tuple(abs(u % f.W-f.HOME % f.W)+abs(u//f.W-f.HOME//f.W) for u in f.ROOMS)


def certified(opened, blocked):
    """Count pairs with identical finite optimistic and verified distances."""
    n = len(f.ROOMS)
    dist = np.full((2, n, n), n, dtype=np.int16)
    for u in f.ROOMS:
        dist[:, u, u] = 0
    for u, v in f.DOORS:
        if (u, v) not in blocked:
            dist[0, u, v] = dist[0, v, u] = 1
        if (u, v) in opened:
            dist[1, u, v] = dist[1, v, u] = 1
    for k in f.ROOMS:
        np.minimum(dist, dist[:, :, k:k+1]+dist[:, k:k+1, :], out=dist)
    equal = (dist[0] == dist[1]) & (dist[1] < n)
    return int(np.triu(equal, 1).sum())


@dataclass(frozen=True)
class Decision:
    step: int
    failed: int | None
    best: f.Goal
    other: f.Goal | None
    retry: bool
    contested: bool


class Learner(f.Explorer):
    def __init__(self, rep, mode, weights):
        # Use the original movement and feedback rules, with our own retry decision.
        super().__init__(rep, 'no_repair')
        self.mode = mode
        self.weights = weights
        self.pending = None
        self.decisions = []
        self.door_bonus = {}

    def select(self, remaining, failed=None):
        candidates = self.candidates(remaining)
        if not candidates:
            return super().choose(remaining)
        near, discover, exits, central, saving, retry = self.weights
        best_keep = best_new = None
        can_keep = failed is not None and any(g.target == failed and len(g.path) <= 3
                                              for g in candidates)
        for g in candidates:
            cost = len(g.path)
            u = g.path[-2] if cost > 1 else self.pos
            v = g.target
            door = f.edge(u, v)
            keep = v == failed and cost <= 3
            if can_keep and v == failed and not keep:
                continue
            score = near/cost + central*(1-(DISTANCE[u]+DISTANCE[v])/10)
            if g.kind == 'discover':
                unknown = sum(f.edge(v, x) not in self.blocked for x in f.NEIGHBORS[v])-1
                score += discover+exits*unknown/3
            else:
                score += saving*min(len(f.routes(u, self.opened)[v])-1, 8)/8
            if keep and self.mode != 'neutral':
                score += retry
            score += self.door_bonus.get(door, 0.)
            key = score, self.preference[door]
            previous = best_keep if keep else best_new
            if previous is None or key > previous[0]:
                item = key, f.Goal(g.kind, v, g.path, score)
                if keep:
                    best_keep = item
                else:
                    best_new = item
        contested = best_keep is not None and best_new is not None
        if contested:
            keep = (self.mode == 'persist' or
                    (self.mode != 'switch' and best_keep[0] > best_new[0]))
        else:
            keep = best_keep is not None
        chosen, rival = (best_keep, best_new) if keep else (best_new, best_keep)
        goal = chosen[1]
        self.decisions.append(Decision(len(self.events)+1, failed, goal,
                                       rival[1] if rival else None, keep, contested))
        return goal

    def choose(self, remaining):
        if self.pending is not None:
            goal, self.pending = self.pending, None
            return goal
        return self.select(remaining)

    def observe(self, passed, fresh, remaining):
        previous = self.goal
        super().observe(passed, fresh, remaining)
        if not passed and previous.kind == 'discover' and remaining:
            chosen = self.select(remaining, previous.target)
            if chosen.target == previous.target and len(chosen.path) <= 3 and chosen.kind == 'discover':
                self.goal = chosen
                self.events[-1] = replace(self.events[-1], outcome='revised', alternate=chosen.path)
            else:
                self.pending = chosen


def explore(rep, maze, mode, weights, door_bonus=None):
    if mode in ('fixed', 'rescore'):
        policy = 'curious' if mode == 'fixed' else 'no_repair'
        return f.explore(rep, policy, maze)
    if mode == 'untrained':
        weights = (0.,)*len(FEATURES)
    agent = Learner(rep, mode, weights)
    if door_bonus is not None:
        agent.door_bonus = door_bonus
    for i in range(f.STEPS):
        dest, fresh = agent.act(f.STEPS-i)
        agent.observe(f.edge(agent.pos, dest) in maze, fresh, f.STEPS-i-1)
    return agent


def train(rounds=ROUNDS, batch=BATCH, seed=SEEDS[0], start=TRAIN):
    """Cross-entropy search. All policies in a round explore the same new maps."""
    rng = random.Random(seed)
    center = [0.]*len(FEATURES)
    spread = [1.]*len(FEATURES)
    history = []
    for r in range(rounds):
        first = start+r*batch
        maps = [(rep, f.generate(rep)) for rep in range(first, first+batch)]
        scores = []
        for i in range(POPULATION):
            weights = tuple(round(rng.gauss(mu, sigma), 7) for mu, sigma in zip(center, spread))
            total = 0
            for rep, maze in maps:
                a = explore(rep, maze, 'learned', weights)
                total += certified(a.opened, a.blocked)
            scores.append((total, weights))
        scores.sort(reverse=True, key=lambda item: item[0])
        for rank, (total, weights) in enumerate(scores, 1):
            history.append(dict(seed=seed, first=first, round=r+1, rank=rank, mean_pairs=round(total/batch, 5),
                                **dict(zip(FEATURES, weights))))
        elite = np.array([w for _, w in scores[:ELITES]])
        center = [round(float(x), 7) for x in elite.mean(axis=0)]
        spread = np.maximum(.12, elite.std(axis=0)).tolist()
    return tuple(center), history


def fit():
    models, log = [], []
    for i, seed in enumerate(SEEDS):
        weights, history = train(seed=seed, start=TRAIN+i*ROUNDS*BATCH)
        models.append(dict(seed=seed, **dict(zip(FEATURES, weights))))
        log.extend(history)
    return models, log


def policy_weights(models, mode):
    i = {'seed2': 1, 'seed3': 2}.get(mode, 0)
    return tuple(float(models[i][k]) for k in FEATURES)


def outcomes(rep, maze, agent):
    memory = agent.opened, agent.blocked
    distances = {u: f.routes(u, maze) for u in f.ROOMS}
    for case, (a, b) in enumerate(f.requests(rep)):
        shortest = len(distances[f.HOME][a])+len(distances[a][b])
        ok, steps = f.solve(maze, memory, (a, b), shortest+f.SLACK)
        yield dict(case=case, first=a+1, second=b+1, shortest=shortest, success=int(ok),
                   steps=len(steps), collisions=sum(not passed for _, _, passed in steps))


def run(group, index, models):
    start, rate = TESTS[group]
    rep = start+index
    maze = f.generate(rep, rate)
    records, choices, tasks = [], [], []
    for mode in MODES:
        key = dict(group=group, rep=rep, mode=mode)
        a = explore(rep, maze, mode, policy_weights(models, mode))
        results = list(outcomes(rep, maze, a))
        tasks.extend(dict(**key, **row) for row in results)
        decisions = [d for d in getattr(a, 'decisions', ()) if d.contested]
        for d in decisions:
            choices.append(dict(**key, step=d.step, failed=d.failed+1, retry=int(d.retry),
                                chosen=d.best.target+1, alternative=d.other.target+1,
                                value=round(d.best.value, 7), rival=round(d.other.value, 7)))
        retried, recovered = f.resolutions(a.events)
        records.append(dict(**key, pairs=certified(a.opened, a.blocked),
                            rooms=len(a.visited), tested=len(a.opened)+len(a.blocked),
                            shortcuts=sum(e.outcome == 'reached' and e.goal.kind == 'shortcut'
                                          for e in a.events),
                            contested=len(decisions) if hasattr(a, 'decisions') else '',
                            kept=sum(d.retry for d in decisions) if hasattr(a, 'decisions') else '',
                            retried=retried, recovered=recovered,
                            success=sum(r['success'] for r in results)))
    return records, choices, tasks


def comparisons(records):
    for group in TESTS:
        maps = {m: [r for r in records if r['group'] == group and r['mode'] == m] for m in MODES}
        n = len(maps['learned'])
        draws = np.random.default_rng(39000).integers(n, size=(10000, n))
        for m in MODES[1:]:
            for metric in ('pairs', 'success'):
                diff = np.array([a[metric]-b[metric] for a, b in zip(maps['learned'], maps[m])])
                if metric == 'success':
                    diff = diff*100/f.TASKS
                lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                yield dict(group=group, left='learned', right=m,
                           metric='success_pp' if metric == 'success' else metric,
                           difference=round(diff.mean(), 5), low95=round(lo, 5), high95=round(hi, 5))


def benchmark():
    models, log = fit()
    records, choices, tasks = [], [], []
    for group in TESTS:
        for i in range(RUNS):
            r, c, t = run(group, i, models)
            records.extend(r)
            choices.extend(c)
            tasks.extend(t)
        for m in MODES:
            rows = [r for r in records if r['group'] == group and r['mode'] == m]
            print(group, m, sum(r['success'] for r in rows), '/', RUNS*f.TASKS,
                  'pairs', round(np.mean([r['pairs'] for r in rows]), 2))
    for suffix, data in [('', records), ('_choices', choices), ('_tasks', tasks),
                         ('_models', models), ('_training', log), ('_pairs', list(comparisons(records)))]:
        with (ROOT/('motive'+suffix+'.csv')).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


NAMES = dict(learned='Learned', neutral='No retry weight', persist='Always retry',
             switch='Always switch', fixed='Fixed / 38', rescore='Rescore / 38',
             untrained='Untrained', seed2='Learned 2', seed3='Learned 3')


def load_models():
    with (ROOT/'motive_models.csv').open(newline='') as file:
        return list(csv.DictReader(file))


@dataclass
class Replay:
    group: str
    index: int
    mode: str
    weights: tuple
    events: list
    decisions: dict
    success: int


def replay(group, index, mode, models):
    start, rate = TESTS[group]
    rep = start+index
    maze = f.generate(rep, rate)
    weights = policy_weights(models, mode)
    if mode == 'untrained':
        weights = (0.,)*len(FEATURES)
    elif mode == 'neutral':
        weights = weights[:-1]+(0.,)
    a = explore(rep, maze, mode, weights)
    choices = {d.step-1: d for d in getattr(a, 'decisions', ()) if d.contested}
    score = sum(row['success'] for row in outcomes(rep, maze, a))
    return Replay(group, index, mode, weights, a.events, choices, score)


def panel(screen, episode, tick, paused):
    screen.fill(BG)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def moves(path):
        return '1 move' if len(path) == 1 else f'{len(path)} moves'

    trail = episode.events[:tick]
    opened, blocked = f.snapshot(trail)
    choice = episode.decisions.get(tick)
    last = trail[-1] if trail else None
    pos = (last.dest if last.passed else last.origin) if last else f.HOME
    goal = episode.events[tick].goal if tick < f.STEPS else None
    label(26, 19, 'NEUROCATCH    /    39', MINT, 21)
    label(26, 46, 'Learning goal values', INK, 35)
    for x, name, value in [(375, 'MAP', f'{episode.index+1:03d}'), (490, 'LAYOUT', episode.group.title()),
                           (680, 'POLICY', NAMES[episode.mode]), (963, 'MOVES', f'{tick:02d}  /  {f.STEPS}')]:
        label(x, 19, name, MUTED, 19)
        label(x, 46, value, INK, 27)

    for rect in [(24, 100, 686, 480), (726, 100, 390, 219),
                 (726, 335, 390, 245), (24, 596, 1092, 75)]:
        pg.draw.rect(screen, CARD, rect, border_radius=12)
    f.draw_map(screen, label, opened, blocked, pos, goal.target if goal else None,
               goal.path if goal else ())
    if last:
        feedback = f'{last.origin+1}  >  {last.dest+1}    ' + ('OPEN' if last.passed else 'BLOCKED')
        label(750, 123, feedback, MINT if last.passed else PINK, 21)
    else:
        label(750, 123, 'START IN ROOM 18', BLUE, 21)
    if choice:
        verb = 'Retry' if choice.retry else 'Switch to'
        label(750, 155, f'{verb} room {choice.best.target+1}', GOLD, 32)
        for y, g, color in [(207, choice.best, MINT), (242, choice.other, MUTED)]:
            label(750, y, f'Room {g.target+1}', color, 22)
            label(873, y, moves(g.path), color, 21)
            label(1004, y, f'{g.value:+.4f}', color, 22)
        caption = 'Choice forced by policy' if episode.mode in ('persist', 'switch') else 'Higher priority wins on unequal scores'
        label(750, 285, caption, MUTED, 18)
    elif goal:
        verb = dict(discover='Discover', shortcut='Shortcut to', step='Step to')[goal.kind]
        label(750, 155, f'{verb} room {goal.target+1}', GOLD, 32)
        label(750, 207, 'Planned route', MUTED, 21)
        path = ' > '.join(str(u+1) for u in (pos,)+goal.path[:6])
        label(750, 235, path+(' ...' if len(goal.path) > 6 else ''), INK, 22)
        label(750, 281, f'{moves(goal.path)} left on this route', MUTED, 20)
    else:
        label(750, 155, 'Exploration complete', GOLD, 32)
        label(750, 207, 'Two-stop requests completed', MUTED, 22)
        label(750, 239, f'{episode.success}  /  {f.TASKS}', MINT, 34)
        label(750, 285, 'Each starts with the same map memory', MUTED, 18)

    if episode.mode in ('fixed', 'rescore'):
        label(750, 361, 'FIXED RULES    /    38', MINT, 20)
        label(750, 406, 'New room    (1 + 0.30 x exits) / moves', INK, 21)
        label(750, 446, 'Shortcut    0.24 x saving / moves', INK, 21)
        rule = 'Try a short detour first' if episode.mode == 'fixed' else 'Rescore all available goals'
        label(750, 511, rule, GOLD, 22)
    else:
        label(750, 356, 'PRIORITY WEIGHTS', INK, 19)
        label(933, 356, 'Negative', PINK, 17)
        label(1025, 356, 'Positive', MINT, 17)
        names = ('Near door', 'New room', 'Exits', 'Central door', 'Saving', 'Retry')
        for i, (name, value) in enumerate(zip(names, episode.weights)):
            y = 393+i*30
            label(750, y, name, MUTED, 20)
            pg.draw.line(screen, BG, (871, y+7), (1009, y+7), 7)
            pg.draw.line(screen, MUTED, (940, y), (940, y+14), 1)
            tint = MINT if value >= 0 else PINK
            if value:
                pg.draw.line(screen, tint, (940, y+7), (940+round(38*value), y+7), 7)
            label(1024, y, f'{value:+.3f}', tint, 20)

    for x, caption, value, color in [
            (48, 'CERTIFIED ROOM PAIRS', f'{certified(opened, blocked)}  /  {PAIRS}', MINT),
            (336, 'DOORS TESTED', f'{len(opened)+len(blocked)}  /  {len(f.DOORS)}', BLUE),
            (579, 'GOALS RETRIED', str(f.resolutions(trail)[0]), GOLD),
            (855, 'REPLAY', 'Paused' if paused else 'Playing', INK)]:
        label(x, 612, caption, MUTED, 18)
        label(x, 636, value, color, 24)
    label(26, 691, 'D   Retry demo     F   Switch demo     M   Policy     G   Next map     T   Layout     E   See test results', INK, 21)
    label(26, 722, 'SPACE   Play / pause     B / N   Step back / forward     R   Replay     ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(f.SIZE)
    pg.display.set_caption('NeuroCatch  /  Learning goal values')
    models = load_models()
    group, index, mode = 'regular', 0, 'learned'
    episode = replay(group, index, mode, models)
    tick, paused, last = 0, False, pg.time.get_ticks()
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
                tick = max(0, min(f.STEPS, tick+(1 if key == pg.K_n else -1)))
                paused = True
            if key == pg.K_e:
                tick, paused = f.STEPS, True
            if key == pg.K_r:
                tick, paused = 0, False
            if key in (pg.K_m, pg.K_g, pg.K_t, pg.K_d, pg.K_f):
                if key == pg.K_m:
                    mode = MODES[(MODES.index(mode)+1) % len(MODES)]
                if key == pg.K_g:
                    index = (index+1) % RUNS
                if key == pg.K_t:
                    group = 'tree' if group == 'regular' else 'regular'
                if key in (pg.K_d, pg.K_f):
                    group, index, mode = 'regular', 15, 'learned'
                    tick, paused = (24 if key == pg.K_d else 6), True
                episode = replay(group, index, mode, models)
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 550:
            tick = min(f.STEPS, tick+1)
            paused = tick == f.STEPS
            last = now
        panel(screen, episode, tick, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
