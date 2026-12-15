"""Experiment 41. Choose an exploration strategy using past results and selective replays."""
import csv
import math
import random
from dataclasses import dataclass

import numpy as np

import utility as u
from utility import f, m, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

START, STREAMS, LENGTH = 12000, 32, 60
TASKS = u.TASKS
SCENARIOS = ('mixed', 'blocks', 'random')
ARMS = ('fixed', 'demand', 'opposite')
MODES = ('selective', 'always', 'periodic', 'pooled', 'solo', 'rule')+ARMS
CONTEXTS = ('unclear', 'repeat', 'flip')


def sequence(scenario, stream):
    """Only the simulator sees the regime sequence."""
    rng = random.Random(4100000+stream)
    if scenario == 'blocks':
        return [('blocks', u.SIDES[(stream+i//6) % 2]) for i in range(LENGTH)]
    if scenario == 'random':
        return [('random', rng.choice(u.SIDES)) for _ in range(LENGTH)]
    kinds = ['steady', 'alternate', 'uniform']*2
    while True:
        rng.shuffle(kinds)
        if all(a != b for a, b in zip(kinds, kinds[1:])):
            break
    lengths = [8, 9, 10, 10, 11, 12]
    rng.shuffle(lengths)
    schedule = []
    for kind, length in zip(kinds, lengths):
        zone = 0 if kind == 'uniform' else rng.choice(u.SIDES)
        for _ in range(length):
            schedule.append((kind, zone))
            if kind == 'alternate':
                zone *= -1
    return schedule


def direction(tasks):
    balance = sum(u.ROOM[v] for task in tasks for v in task)/(2*len(tasks))
    return u.side(balance) if abs(balance) >= .375 else 0


def context(history):
    if len(history) < 2 or not history[-1] or not history[-2]:
        return 'unclear'
    return 'repeat' if history[-1] == history[-2] else 'flip'


@dataclass(frozen=True)
class Choice:
    pattern: str
    arm: str
    scores: tuple
    counts: tuple
    switched: bool


class Selector:
    """No map number, latent regime or current destinations enter choose()."""
    def __init__(self, mode):
        self.mode = mode
        self.history = []
        self.last = None
        self.totals = {c: [0]*len(ARMS) for c in CONTEXTS}
        self.counts = {c: [0]*len(ARMS) for c in CONTEXTS}
        self.skipped = {c: 0 for c in CONTEXTS}

    def choose(self):
        pattern = 'unclear' if self.mode == 'pooled' else context(self.history)
        counts = tuple(self.counts[pattern])
        scores = tuple((wins+6)/(n+1) for wins, n in zip(self.totals[pattern], counts))
        if self.mode in ARMS:
            arm = self.mode
        elif self.mode == 'rule':
            arm = dict(unclear='fixed', repeat='demand', flip='opposite')[pattern]
        else:
            ranks = scores
            if self.mode == 'solo':
                ranks = tuple(s+math.sqrt(2*math.log(2+sum(counts))/(n+1))
                              for s, n in zip(scores, counts))
            arm = ARMS[max(range(len(ARMS)), key=lambda i: ranks[i])]
        return Choice(pattern, arm, scores, counts, self.last is not None and self.last != arm)

    def audit(self, choice, wins):
        if self.mode == 'always':
            return 'always'
        if self.mode == 'periodic':
            return 'periodic' if len(self.history) % 3 == 0 else ''
        if self.mode in ('selective', 'pooled'):
            if choice.counts[0] < 3:
                return 'startup'
            if wins <= TASKS//2:
                return 'low'
            if self.skipped[choice.pattern] >= 7:
                return 'refresh'
        return ''

    def observe(self, choice, wins, tasks, alternatives=None):
        """The selected score is always visible. Other arms require a paid audit."""
        c = choice.pattern
        reason = self.audit(choice, wins)
        if reason:
            if alternatives is None or set(alternatives) != set(ARMS)-{choice.arm}:
                raise ValueError('An audit requires both other outcomes')
            measured = {choice.arm: wins, **alternatives}
            self.skipped[c] = 0
        else:
            if alternatives is not None:
                raise ValueError('Unrequested alternatives')
            self.skipped[c] += 1
            measured = {choice.arm: wins} if self.mode == 'solo' else {}
        for arm, value in measured.items():
            i = ARMS.index(arm)
            self.totals[c][i] += value
            self.counts[c][i] += 1
        self.history.append(direction(tasks))
        self.last = choice.arm
        return reason


def bonuses(state):
    pair = state.bonuses()
    return dict(fixed=(0., 0.), demand=pair, opposite=pair[::-1])


def run(scenario, stream, weights, length=LENGTH, modes=MODES, show=False):
    """Share deterministic simulations across comparisons. Restrict each learner's feedback."""
    state = u.State('demand')
    selectors = {mode: Selector(mode) for mode in modes}
    start = START+(SCENARIOS.index(scenario)*STREAMS+stream)*LENGTH
    records, trials, frames = [], [], []
    for time, (regime, zone) in enumerate(sequence(scenario, stream)[:length]):
        rep = start+time
        maze = f.generate(rep)
        choices = {mode: policy.choose() for mode, policy in selectors.items()}
        bias = bonuses(state)
        chosen = {choice.arm for choice in choices.values()}
        agents = {arm: u.explore(rep, maze, weights, bias[arm]) for arm in ARMS if arm in chosen}
        tasks = u.requests(rep, zone)
        home = f.routes(f.HOME, maze)
        cases = [((a, b), len(home[a])+len(f.routes(a, maze)[b])+f.SLACK) for a, b in tasks]
        results = {}
        for arm, agent in agents.items():
            results[arm] = u.evaluate(maze, (agent.opened, agent.blocked), cases, False)
        # In a single-policy replay, run alternatives only if the chosen result calls for it.
        if any(selectors[k].audit(c, results[c.arm][0]) for k, c in choices.items()):
            for arm in ARMS:
                if arm not in results:
                    agent = u.explore(rep, maze, weights, bias[arm])
                    results[arm] = u.evaluate(maze, (agent.opened, agent.blocked), cases, False)
        key = dict(scenario=scenario, stream=stream, time=time+1, rep=rep, regime=regime, zone=zone)
        for i, ((a, b), budget) in enumerate(cases):
            trials.append(dict(**key, case=i, first=a+1, second=b+1, budget=budget,
                               **{arm: results[arm][2][i]['success'] if arm in results else ''
                                  for arm in ARMS}))
        for mode, policy in selectors.items():
            choice = choices[mode]
            arm = choice.arm
            wins = results[arm][0]
            other = None
            if policy.audit(choice, wins):
                other = {k: results[k][0] for k in ARMS if k != arm}
            reason = policy.observe(choice, wins, tasks, other)
            row = dict(**key, mode=mode, pattern=choice.pattern, arm=arm, switch=int(choice.switched),
                       bonus_w=bias[arm][0], bonus_e=bias[arm][1], success=wins,
                       audit=reason, runs=1+2*bool(reason))
            for i, k in enumerate(ARMS):
                row['prior_'+k] = round(choice.scores[i], 5)
                row['n_'+k] = choice.counts[i]
                row['seen_'+k] = results[k][0] if reason or k == arm else ''
            records.append(row)
            if show:
                frames.append((row, agents[arm]))
        state.update(tasks, None)
    return records, trials, frames


def summary(records):
    for group in SCENARIOS:
        for mode in MODES:
            rows = [r for r in records if r['scenario'] == group and r['mode'] == mode]
            wins = sum(r['success'] for r in rows)
            runs = sum(r['runs'] for r in rows)
            yield dict(scenario=group, mode=mode, wins=wins, tasks=len(rows)*TASKS,
                       percent=round(100*wins/(len(rows)*TASKS), 5), runs=runs,
                       audits=sum(bool(r['audit']) for r in rows),
                       switches=sum(r['switch'] for r in rows),
                       **{arm: sum(r['arm'] == arm for r in rows) for arm in ARMS})


def comparisons(records):
    for group in SCENARIOS:
        totals = {mode: {} for mode in MODES}
        for row in records:
            if row['scenario'] == group:
                d = totals[row['mode']]
                i = row['stream']
                d[i] = d.get(i, 0)+row['success']
        streams = sorted(totals['selective'])
        n = len(streams)
        draws = np.random.default_rng(4100).integers(n, size=(10000, n))
        for mode in MODES[1:]:
            diff = np.array([totals['selective'][i]-totals[mode][i] for i in streams])
            diff = diff*100/(LENGTH*TASKS)
            lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            yield dict(scenario=group, left='selective', right=mode, difference_pp=round(diff.mean(), 5),
                       low95=round(lo, 5), high95=round(hi, 5))


def benchmark():
    weights = m.policy_weights(m.load_models(), 'learned')
    records, trials = [], []
    for group in SCENARIOS:
        for i in range(STREAMS):
            rows, tasks, _ = run(group, i, weights)
            records.extend(rows)
            trials.extend(tasks)
        print('Completed', group, flush=True)
    for suffix, data in [('', records), ('_tasks', trials), ('_summary', list(summary(records))),
                         ('_pairs', list(comparisons(records)))]:
        with (ROOT/('selector'+suffix+'.csv')).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


NAMES = dict(selective='Selective', always='Every map', periodic='Every third', pooled='Pooled',
             solo='Solo', rule='Pattern rule', fixed='Fixed', demand='Follow', opposite='Opposite')
COLORS = dict(fixed=BLUE, demand=MINT, opposite=GOLD)
REASONS = dict(startup='Initial comparison', low='Low success', refresh='Scheduled refresh',
               always='Every map', periodic='Every third map')


def replay(scenario, stream, mode, weights):
    return run(scenario, stream, weights, modes=(mode,), show=True)[2]


def panel(screen, frames, tick, paused):
    screen.fill(BG)
    row, agent = frames[tick]
    arm = row['arm']

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    label(26, 19, 'NEUROCATCH    /    41', MINT, 21)
    label(26, 46, 'When to switch', INK, 35)
    for x, name, value in [(361, 'STREAM', f"{row['stream']+1:02d}"), (485, 'SCENARIO', row['scenario'].title()),
                           (680, 'SELECTION', NAMES[row['mode']]), (961, 'MAP', f'{tick+1:02d}  /  {LENGTH}')]:
        label(x, 19, name, MUTED, 19)
        label(x, 46, value, INK, 27)
    for rect in [(24, 100, 686, 480), (726, 100, 390, 480), (24, 595, 1092, 95)]:
        pg.draw.rect(screen, CARD, rect, border_radius=12)
    f.draw_map(screen, label, agent.opened, agent.blocked, agent.pos, None, ())
    label(750, 124, 'SELECTED STRATEGY', MUTED, 18)
    label(978, 124, 'SOLVED', MUTED, 18)
    label(750, 150, NAMES[arm], COLORS[arm], 34)
    label(978, 150, f"{row['success']} / {TASKS}", INK, 32)
    change = 'Changed' if row['switch'] else 'Kept' if tick else 'Started'
    label(750, 192, change+'     /     '+row['pattern'].title()+' pattern', INK, 21)
    pg.draw.line(screen, (63, 80, 103), (750, 225), (1092, 225))
    for x, name in [(750, 'STRATEGY'), (880, 'PAST'), (962, 'MAPS'), (1043, 'NOW')]:
        label(x, 246, name, MUTED, 18)
    for i, k in enumerate(ARMS):
        y = 278+40*i
        if arm == k:
            pg.draw.rect(screen, BG, (741, y-7, 358, 31), border_radius=6)
        label(750, y, NAMES[k], COLORS[k], 22)
        if row['mode'] not in ARMS+('rule',):
            label(880, y, f"{row['prior_'+k]:.2f}", INK, 22)
            label(962, y, row['n_'+k], MUTED, 22)
        else:
            label(880, y, '-', MUTED)
            label(962, y, '-', MUTED)
        label(1043, y, row['seen_'+k] if row['seen_'+k] != '' else '-', INK, 22)
    pg.draw.line(screen, (63, 80, 103), (750, 395), (1092, 395))
    label(750, 418, 'EXTRA RUNS', MUTED, 18)
    label(750, 446, REASONS.get(row['audit'], 'No comparison'), GOLD if row['audit'] else MINT, 24)
    label(1043, 446, f"+{row['runs']-1}", INK, 23)
    label(750, 498, 'TOTAL SOLVED', MUTED, 18)
    label(963, 498, 'TOTAL RUNS', MUTED, 18)
    wins = sum(r['success'] for r, _ in frames[:tick+1])
    runs = sum(r['runs'] for r, _ in frames[:tick+1])
    label(750, 526, f'{wins} / {(tick+1)*TASKS}', INK, 25)
    label(963, 526, runs, INK, 25)

    label(45, 613, 'STRATEGY HISTORY', INK, 18)
    label(45, 643, 'Dot = compared', MUTED, 18)
    for i, (r, _) in enumerate(frames):
        x = 222+14*i
        color = COLORS[r['arm']] if i <= tick else BG
        pg.draw.rect(screen, color, (x, 626, 10, 25), border_radius=3)
        if i <= tick and r['audit']:
            pg.draw.circle(screen, INK, (x+5, 615), 3)
        if i == tick:
            pg.draw.rect(screen, INK, (x-2, 624, 14, 29), 2, border_radius=4)
        if i == 0 or (i+1) % 10 == 0:
            label(x+5, 672, i+1, MUTED, 17, True)
    label(26, 704, 'D   Switch demo     B / N   Previous / next map     M   Method     T   Scenario     G   Next stream     E   End', INK, 20)
    label(26, 730, 'SPACE   Play / pause     R   Restart     ESC   Close', MUTED, 19)
    label(1028, 730, 'Paused' if paused else 'Playing', MINT, 19)


def demo():
    screen = pg.display.set_mode(f.SIZE)
    pg.display.set_caption('NeuroCatch  /  Choosing a strategy')
    weights = m.policy_weights(m.load_models(), 'learned')
    scenario, stream, mode = 'mixed', 0, 'selective'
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
                    scenario, stream, mode, tick, paused = 'mixed', 0, 'selective', 21, True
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
