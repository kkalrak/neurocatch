"""Experiment 40. Adjust exploration rewards from the measured use of map memory."""
import csv
import random
from dataclasses import dataclass

import numpy as np

import motive as m
from motive import f, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

STREAMS, BLOCK, TASKS = 32, 6, 8
LENGTH = 3*BLOCK
SCENARIOS = ('shift', 'steady', 'uniform')
MODES = ('recent', 'fixed', 'lifetime', 'demand', 'combined', 'reverse')
SIDES = (-1, 1)
RATE = .55
CAP = 1.
START = 5000


def side(x):
    return (x > 0)-(x < 0)


ZONE = {d: side(d[0] % f.W+d[1] % f.W-(f.W-1)) for d in f.DOORS}
ROOM = tuple(side(v % f.W-f.W//2) for v in f.ROOMS)
WINGS = {z: frozenset(d for d in f.DOORS if ZONE[d] == z) for z in SIDES}


def environment(scenario, stream, time):
    base = SCENARIOS.index(scenario)*STREAMS*LENGTH
    rep = START+base+stream*LENGTH+time
    zone = SIDES[stream % 2]
    if scenario == 'shift' and time//BLOCK == 1:
        zone = -zone
    if scenario == 'uniform':
        zone = 0
    return rep, zone


def requests(rep, zone):
    rng = random.Random(4000000+rep)
    rooms = [u for u in f.ROOMS if u != f.HOME]
    pairs = [(u, v) for u in rooms for v in rooms if u != v]
    if zone:
        focus = [p for p in pairs if ROOM[p[0]] == ROOM[p[1]] == zone]
        # Six local requests and two unrestricted requests, without duplicates.
        chosen = rng.sample(focus, TASKS-2)
        chosen.extend(rng.sample([p for p in pairs if p not in chosen], 2))
        rng.shuffle(chosen)
        return chosen
    return rng.sample(pairs, TASKS)


def reward(values):
    return tuple(min(CAP, max(0., 3*x)) for x in values)


@dataclass
class State:
    mode: str
    values: tuple = (0., 0.)
    balance: float = 0.
    count: int = 0

    def bonuses(self):
        if self.mode == 'fixed':
            return (0., 0.)
        focus = tuple(max(0., z*self.balance) for z in SIDES)
        if self.mode == 'demand':
            return focus
        result = reward(self.values)
        if self.mode == 'combined':
            return tuple(r*p for r, p in zip(result, focus))
        return result[::-1] if self.mode == 'reverse' else result

    def update(self, tasks, gains):
        self.count += 1
        if self.mode == 'fixed':
            return
        if self.mode in ('demand', 'combined'):
            balance = sum(ROOM[v] for task in tasks for v in task)/(2*len(tasks))
            self.balance += RATE*(balance-self.balance)
            if self.mode == 'demand':
                return
        rate = 1/self.count if self.mode == 'lifetime' else RATE
        self.values = tuple(old+rate*(new-old) for old, new in zip(self.values, gains))


def explore(rep, maze, weights, bonuses):
    west, east = bonuses
    bonus = {d: west if z < 0 else east for d, z in ZONE.items() if z}
    return m.explore(rep, maze, 'learned', weights, bonus)


def evaluate(maze, memory, trials, replay):
    memories = [memory]
    if replay:
        for z in SIDES:
            memories.append(tuple(edges-WINGS[z] for edges in memory))
    rows = []
    for case, (task, budget) in enumerate(trials):
        results = [int(f.solve(maze, mem, task, budget)[0]) for mem in memories]
        rows.append(dict(case=case, first=task[0]+1, second=task[1]+1, budget=budget,
                         success=results[0], omit_w=results[1] if replay else '',
                         omit_e=results[2] if replay else ''))
    wins = sum(r['success'] for r in rows)
    gains = tuple((wins-sum(r[k] for r in rows))/len(rows)
                  for k in ('omit_w', 'omit_e')) if replay else None
    return wins, gains, rows


def run(scenario, stream, weights, length=LENGTH, modes=MODES):
    states = [State(mode) for mode in modes]
    records, tasks = [], []
    for time in range(length):
        rep, zone = environment(scenario, stream, time)
        maze = f.generate(rep)
        # Commit every policy's exploration before generating the current requests.
        agents = [explore(rep, maze, weights, s.bonuses()) for s in states]
        pairs = requests(rep, zone)
        home = f.routes(f.HOME, maze)
        trials = [((a, b), len(home[a])+len(f.routes(a, maze)[b])+f.SLACK) for a, b in pairs]
        for s, a in zip(states, agents):
            key = dict(scenario=scenario, stream=stream, time=time+1, rep=rep, mode=s.mode)
            memory = a.opened, a.blocked
            tested = a.opened | a.blocked
            replay = s.mode not in ('fixed', 'demand')
            wins, gains, rows = evaluate(maze, memory, trials, replay)
            tasks.extend(dict(**key, **r) for r in rows)
            before = s.bonuses()
            s.update(pairs, gains)
            after = s.bonuses()
            records.append(dict(**key, zone=zone, bonus_w=before[0], bonus_e=before[1],
                                tested_w=len(tested & WINGS[-1]), tested_e=len(tested & WINGS[1]),
                                tested=len(tested), success=wins,
                                gain_w=gains[0] if replay else '', gain_e=gains[1] if replay else '',
                                next_w=after[0], next_e=after[1]))
    return records, tasks


def comparisons(records):
    """Resample entire independent streams, keeping both policy trajectories together."""
    for group in SCENARIOS:
        values = {mode: {} for mode in MODES}
        for r in records:
            if r['scenario'] == group:
                totals = values[r['mode']]
                i = r['stream']
                totals[i] = totals.get(i, 0)+r['success']
        streams = sorted(values['recent'])
        n = len(streams)
        draws = np.random.default_rng(4000).integers(n, size=(10000, n))
        pairs = [('recent', mode) for mode in MODES[1:]]
        pairs.extend([('combined', 'fixed'), ('combined', 'demand'), ('demand', 'fixed')])
        for a, b in pairs:
            diff = np.array([values[a][i]-values[b][i] for i in streams])*100/(TASKS*LENGTH)
            lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            yield dict(scenario=group, left=a, right=b, difference_pp=round(diff.mean(), 5),
                       low95=round(lo, 5), high95=round(hi, 5))


def progress(records):
    for group in SCENARIOS:
        for mode in MODES:
            rows = [r for r in records if r['scenario'] == group and r['mode'] == mode]
            for t in range(1, LENGTH+1):
                current = [r for r in rows if r['time'] == t]
                matched = [r['zone']*(r['bonus_e']-r['bonus_w']) for r in current if r['zone']]
                yield dict(scenario=group, mode=mode, time=t, success=sum(r['success'] for r in current),
                           tasks=TASKS*len(current), aligned=round(float(np.mean(matched)), 6) if matched else '',
                           tested=round(float(np.mean([r['tested'] for r in current])), 6))


def benchmark():
    weights = m.policy_weights(m.load_models(), 'learned')
    records, tasks = [], []
    for scenario in SCENARIOS:
        for stream in range(STREAMS):
            r, t = run(scenario, stream, weights)
            records.extend(r)
            tasks.extend(t)
        for mode in MODES:
            wins = sum(r['success'] for r in records if r['scenario'] == scenario and r['mode'] == mode)
            print(scenario, mode, wins, '/', STREAMS*LENGTH*TASKS, flush=True)
    for suffix, rows in [('', records), ('_tasks', tasks), ('_pairs', list(comparisons(records))),
                         ('_progress', list(progress(records)))]:
        with (ROOT/('utility'+suffix+'.csv')).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


TITLES = dict(recent='Recent gains', fixed='Fixed / 39', lifetime='All gains',
              demand='Destinations', combined='Combined', reverse='Reversed')
AREAS = {-1: 'West', 0: 'Uniform', 1: 'East'}


def replay(scenario, stream, mode, weights):
    records, _ = run(scenario, stream, weights, modes=(mode,))
    frames = []
    for row in records:
        rep = row['rep']
        a = explore(rep, f.generate(rep), weights, (row['bonus_w'], row['bonus_e']))
        frames.append((row, a))
    return frames


def panel(screen, frames, tick, paused):
    screen.fill(BG)
    row, agent = frames[tick]

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    label(26, 19, 'NEUROCATCH    /    40', MINT, 21)
    label(26, 46, 'What made a difference?', INK, 33)
    for x, name, value in [(388, 'STREAM', f"{row['stream']+1:02d}"), (510, 'SCENARIO', row['scenario'].title()),
                           (699, 'POLICY', TITLES[row['mode']]), (963, 'MAP', f'{tick+1:02d}  /  {LENGTH}')]:
        label(x, 19, name, MUTED, 19)
        label(x, 46, value, INK, 27)
    for rect in [(24, 100, 686, 480), (726, 100, 390, 480), (24, 595, 1092, 95)]:
        pg.draw.rect(screen, CARD, rect, border_radius=12)
    f.draw_map(screen, label, agent.opened, agent.blocked, agent.pos, None, ())

    label(750, 125, 'REQUEST FOCUS', MUTED, 18)
    label(964, 125, 'COMPLETED', MUTED, 18)
    label(750, 150, AREAS[row['zone']], INK, 32)
    label(964, 150, f"{row['success']}  /  {TASKS}", MINT, 32)
    pg.draw.line(screen, (64, 83, 100), (750, 191), (1090, 191))
    label(750, 210, 'EXPLORATION', MUTED, 18)
    label(920, 210, 'WEST', BLUE, 18)
    label(1014, 210, 'EAST', GOLD, 18)
    for i, (key, title) in enumerate([('bonus', 'Current bonus'), ('tested', 'Doors tested'),
                                       ('gain', 'Wins added'), ('next', 'Next bonus')]):
        y = 246+46*i
        label(750, y, title, INK, 22)
        for zone, x, color in [('w', 920, BLUE), ('e', 1014, GOLD)]:
            value = row[key+'_'+zone]
            if key == 'gain':
                text = 'n/a' if value == '' else f'{round(value*TASKS):+d}'
            elif key == 'tested':
                text = str(value)
            else:
                text = f'{value:.3f}'
                pg.draw.rect(screen, BG, (x, y+21, 69, 5), border_radius=2)
                if value:
                    pg.draw.rect(screen, color, (x, y+21, max(1, round(69*value)), 5), border_radius=2)
            label(x, y, text, color, 22)
    pg.draw.line(screen, (64, 83, 100), (750, 435), (1090, 435))
    label(750, 455, 'MEMORY CHECK', MUTED, 18)
    if row['gain_w'] == '':
        label(750, 484, 'No extra requests replayed', INK, 22)
    else:
        for i, (key, name) in enumerate([('gain_w', 'West'), ('gain_e', 'East')]):
            n = row['success']-round(row[key]*TASKS)
            label(750, 482+27*i, f'{name} records omitted', INK, 21)
            label(1014, 482+27*i, f'{n} / {TASKS}', INK, 21)
    label(750, 548, 'Central doors stay in memory', MUTED, 18)

    label(45, 613, 'BONUS DIFFERENCE', INK, 18)
    label(45, 639, 'East above', GOLD, 18)
    label(45, 662, 'West below', BLUE, 18)
    for i, (r, _) in enumerate(frames):
        x = 240+48*i
        if i == tick:
            pg.draw.rect(screen, BG, (x-20, 602, 40, 82), border_radius=6)
        pg.draw.line(screen, MUTED, (x-16, 634), (x+16, 634))
        if i <= tick:
            diff = r['bonus_e']-r['bonus_w']
            height = round(abs(diff)*26)
            if height:
                pg.draw.rect(screen, GOLD if diff > 0 else BLUE,
                             (x-11, 634-height if diff > 0 else 635, 22, height), border_radius=3)
        label(x, 674, i+1, INK if i == tick else MUTED, 17, True)
    label(26, 704, 'D   Shift demo     B / N   Previous / next map     M   Policy     T   Scenario     G   Next stream     E   End', INK, 20)
    label(26, 730, 'SPACE   Play / pause     R   Restart     ESC   Close', MUTED, 19)
    label(1028, 730, 'Paused' if paused else 'Playing', MINT, 19)


def demo():
    screen = pg.display.set_mode(f.SIZE)
    pg.display.set_caption('NeuroCatch  /  Adaptive exploration rewards')
    weights = m.policy_weights(m.load_models(), 'learned')
    scenario, stream, mode = 'shift', 0, 'recent'
    frames = replay(scenario, stream, mode, weights)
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
                tick = max(0, min(LENGTH-1, tick+(1 if key == pg.K_n else -1)))
                paused = True
            if key == pg.K_e:
                tick, paused = LENGTH-1, True
            if key == pg.K_r:
                tick, paused = 0, False
            if key in (pg.K_m, pg.K_g, pg.K_t, pg.K_d):
                if key == pg.K_m:
                    mode = MODES[(MODES.index(mode)+1) % len(MODES)]
                if key == pg.K_g:
                    stream = (stream+1) % STREAMS
                if key == pg.K_t:
                    scenario = SCENARIOS[(SCENARIOS.index(scenario)+1) % len(SCENARIOS)]
                if key == pg.K_d:
                    scenario, stream, mode, tick, paused = 'shift', 2, 'recent', 7, True
                frames = replay(scenario, stream, mode, weights)
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 1400:
            tick = min(LENGTH-1, tick+1)
            paused = tick == LENGTH-1
            last = now
        panel(screen, frames, tick, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
