"""Experiment 42. Induce and prune exploration policies from logged strategy outcomes."""
import csv
import json
import random
from itertools import groupby

import numpy as np

import selector as s
from selector import ARMS, TASKS, LENGTH, ROOT, f, m, u, pg, watch, BG, INK, CARD, GOLD, BLUE, MINT, MUTED

TRAIN_STREAMS, START, STREAMS = 24, 20000, 32
DEPTH, MIN_LEAF = 6, 40
SCENARIOS = s.SCENARIOS+('irregular',)
MODELS = ('pruned', 'full', 'short', 'shuffled')
MODES = MODELS+('rule',)+ARMS
WINDOWS = (1, 2, 3, 6, 12)
LAGS = tuple((k, w) for k in range(1, 7) for w in (1, 3, 6))


def balance(tasks):
    return sum(u.ROOM[v] for pair in tasks for v in pair)/(2*len(tasks))


def features(history):
    """Use only previous balances. Missing observations contribute zero."""
    x = list(reversed(history[-12:]))
    x.extend([0.]*(12-len(x)))
    values = {}
    for w in WINDOWS:
        values[f'bias_{w}'] = abs(sum(x[:w]))/w
        if w > 1:
            values[f'focus_{w}'] = sum(abs(v) for v in x[:w])/w
    for lag, w in LAGS:
        values[f'lag_{lag}_{w}'] = sum(x[i]*x[i+lag] for i in range(w))/w
    return values


def examples(rows):
    """Split entire streams. The current destinations enter the history after the example."""
    key = lambda r: (r['scenario'], int(r['stream']))
    for (_, stream), sequence in groupby(rows, key):
        history = []
        split = 'train' if stream < TRAIN_STREAMS else 'validation'
        for time, batch in groupby(sequence, lambda r: int(r['time'])):
            cases = list(batch)
            if time != len(history)+1 or len(cases) != TASKS:
                raise ValueError('Incomplete or unordered selector log')
            wins = tuple(sum(int(r[k]) for r in cases) for k in ARMS)
            yield split, features(history), wins
            history.append(balance([(int(r['first'])-1, int(r['second'])-1) for r in cases]))


def grow(x, y, names, depth=0):
    """Choose the split with the largest increase in total solved requests."""
    totals = y.sum(axis=0)
    arm = int(np.argmax(totals))
    node = dict(arm=ARMS[arm], maps=len(y), wins=int(totals[arm]))
    if depth >= DEPTH or len(y) < 2*MIN_LEAF:
        return node
    best = node['wins']
    split = None
    for j, name in enumerate(names):
        order = np.argsort(x[:, j], kind='stable')
        values = x[order, j]
        cuts = np.flatnonzero(values[1:] > values[:-1])+1
        cuts = cuts[(cuts >= MIN_LEAF) & (cuts <= len(y)-MIN_LEAF)]
        if not len(cuts):
            continue
        left = np.cumsum(y[order], axis=0)[cuts-1]
        scores = left.max(axis=1)+(totals-left).max(axis=1)
        i = int(np.argmax(scores))
        if scores[i] > best:
            best = int(scores[i])
            pos = cuts[i]
            split = j, float((values[pos-1]+values[pos])/2)
    if split is not None:
        j, cutoff = split
        low = x[:, j] <= cutoff
        node.update(feature=names[j], cutoff=cutoff,
                    low=grow(x[low], y[low], names, depth+1),
                    high=grow(x[~low], y[~low], names, depth+1))
    return node


def prune(node, rows, log, path='root'):
    """Prefer the training leaf at a tie. Validation never assigns a new arm."""
    leaf = {k: node[k] for k in ('arm', 'maps', 'wins')}
    score = sum(y[ARMS.index(node['arm'])] for _, y in rows)
    if 'feature' not in node:
        return leaf, score
    low, high = [], []
    for x, y in rows:
        (low if x[node['feature']] <= node['cutoff'] else high).append((x, y))
    a, left = prune(node['low'], low, log, path+'L')
    b, right = prune(node['high'], high, log, path+'H')
    keep = left+right > score
    log.append(dict(path=path, feature=node['feature'], cutoff=node['cutoff'], maps=len(rows),
                    fallback=node['arm'], leaf_wins=score, split_wins=left+right, keep=int(keep)))
    if keep:
        return dict(node, low=a, high=b), left+right
    return leaf, score


def fit():
    with (ROOT/'selector_tasks.csv').open(newline='') as file:
        data = list(examples(csv.DictReader(file)))
    train = [(x, y) for split, x, y in data if split == 'train']
    valid = [(x, y) for split, x, y in data if split == 'validation']
    models, decisions = {}, []
    rng = random.Random(4200)
    for mode in ('pruned', 'short', 'shuffled'):
        names = list(features([])) if mode != 'short' else ['bias_1', 'bias_2', 'focus_2', 'lag_1_1']
        x = np.array([[v[k] for k in names] for v, _ in train])
        labels = [y for _, y in train]
        validation = valid
        if mode == 'shuffled':
            rng.shuffle(labels)
            shuffled = [y for _, y in valid]
            rng.shuffle(shuffled)
            validation = [(row[0], y) for row, y in zip(valid, shuffled)]
        tree = grow(x, np.array(labels), names)
        if mode == 'pruned':
            models['full'] = tree
        log = []
        models[mode], _ = prune(tree, validation, log)
        decisions.extend(dict(model=mode, **entry) for entry in log)
    return models, decisions


def choose(mode, models, history):
    if mode in ARMS:
        return mode, []
    if mode == 'rule':
        policy = s.Selector('rule')
        policy.history = [u.side(v) if abs(v) >= .375 else 0 for v in history]
        return policy.choose().arm, []
    node = models[mode]
    values = features(history)
    path = []
    while 'feature' in node:
        key, cutoff = node['feature'], node['cutoff']
        low = values[key] <= cutoff
        path.append((key, values[key], cutoff, low))
        node = node['low' if low else 'high']
    return node['arm'], path


def leaves(tree):
    return 1 if 'feature' not in tree else leaves(tree['low'])+leaves(tree['high'])


def schedule(scenario, stream):
    if scenario != 'irregular':
        return s.sequence(scenario, stream+1000)
    rng = random.Random(4200000+stream)
    zones = []
    side = u.SIDES[stream % 2]
    while len(zones) < LENGTH:
        zones.extend([('irregular', side)]*rng.randint(3, 9))
        side = -side
    return zones[:LENGTH]


def run(scenario, stream, models, weights, length=LENGTH, modes=MODES, show=False):
    """One exploration per distinct selected arm. No updates from test scores."""
    history, records, trials, frames = [], [], [], []
    state = u.State('demand')
    start = START+(SCENARIOS.index(scenario)*STREAMS+stream)*LENGTH
    for time, (regime, zone) in enumerate(schedule(scenario, stream)[:length]):
        rep = start+time
        choices = {mode: choose(mode, models, history) for mode in modes}
        arms = {arm for arm, _ in choices.values()}
        maze = f.generate(rep)
        bias = s.bonuses(state)
        agents = {k: u.explore(rep, maze, weights, bias[k]) for k in ARMS if k in arms}
        tasks = u.requests(rep, zone)
        home = f.routes(f.HOME, maze)
        cases = [((a, b), len(home[a])+len(f.routes(a, maze)[b])+f.SLACK) for a, b in tasks]
        results = {k: u.evaluate(maze, (a.opened, a.blocked), cases, False) for k, a in agents.items()}
        key = dict(scenario=scenario, stream=stream, time=time+1, rep=rep)
        for i, ((a, b), budget) in enumerate(cases):
            trials.append(dict(**key, case=i, first=a+1, second=b+1, budget=budget,
                               **{k: results[k][2][i]['success'] for k in results}))
        for mode, (arm, path) in choices.items():
            route = ''.join('L' if low else 'H' for _, _, _, low in path)
            row = dict(**key, regime=regime, zone=zone, mode=mode, arm=arm, path=route,
                       checks=len(path), success=results[arm][0])
            records.append(row)
            if show:
                frames.append((row, agents[arm], path, tuple(history)))
        history.append(balance(tasks))
        state.update(tasks, None)
    return records, trials, frames


def summarize(records):
    summary, pairs = [], []
    for group in SCENARIOS:
        values = {}
        for mode in MODES:
            rows = [r for r in records if r['scenario'] == group and r['mode'] == mode]
            totals = {}
            for r in rows:
                i = r['stream']
                totals[i] = totals.get(i, 0)+r['success']
            values[mode] = np.array([totals[i] for i in sorted(totals)])
            wins = sum(totals.values())
            summary.append(dict(scenario=group, mode=mode, wins=wins, tasks=len(rows)*TASKS,
                                percent=round(100*wins/(len(rows)*TASKS), 5),
                                **{arm: sum(r['arm'] == arm for r in rows) for arm in ARMS}))
        n = len(values['pruned'])
        draws = np.random.default_rng(42000).integers(n, size=(10000, n))
        for mode in MODES[1:]:
            diff = (values['pruned']-values[mode])*100/(LENGTH*TASKS)
            lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            pairs.append(dict(scenario=group, left='pruned', right=mode,
                              difference_pp=round(diff.mean(), 5), low95=round(lo, 5),
                              high95=round(hi, 5)))
    return summary, pairs


def path_stats(records):
    """Post-test diagnostics. The selector cannot observe the true focus."""
    reference = {r['rep']: r['success'] for r in records if r['mode'] == 'rule'}
    totals = {}
    previous = {}
    for r in records:
        if r['mode'] != 'pruned':
            continue
        group, stream = r['scenario'], r['stream']
        key = group, r['path']
        stats = totals.setdefault(key, dict(scenario=group, path=r['path'], arm=r['arm'],
                                           maps=0, reversals=0, wins=0, rule_wins=0))
        old = previous.get((group, stream), 0)
        stats['maps'] += 1
        stats['reversals'] += int(old*r['zone'] == -1)
        stats['wins'] += r['success']
        stats['rule_wins'] += reference[r['rep']]
        previous[group, stream] = r['zone']
    return list(totals.values())


def benchmark():
    models, log = fit()
    weights = m.policy_weights(m.load_models(), 'learned')
    records, trials = [], []
    for group in SCENARIOS:
        for i in range(STREAMS):
            rows, tasks, _ = run(group, i, models, weights)
            records.extend(rows)
            trials.extend(tasks)
        print('Completed', group, flush=True)
    summary, pairs = summarize(records)
    (ROOT/'induction_models.json').write_text(json.dumps(models, indent=2)+'\n', newline='\n')
    for suffix, data in [('', records), ('_tasks', trials), ('_summary', summary),
                         ('_pairs', pairs), ('_pruning', log), ('_paths', path_stats(records))]:
        with (ROOT/('induction'+suffix+'.csv')).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)


TITLES = dict(s.NAMES, pruned='Pruned tree', full='Full tree', short='Two maps', shuffled='Shuffled')


def load_models():
    return json.loads((ROOT/'induction_models.json').read_text())


def replay(scenario, stream, mode, models, weights):
    return run(scenario, stream, models, weights, modes=(mode,), show=True)[2]


def describe(key):
    kind, *args = key.split('_')
    if kind == 'lag':
        return f'Lag {args[0]}  /  {args[1]}'
    return f'{kind.title()}  /  {args[0]}'


def panel(screen, frames, tick, paused):
    screen.fill(BG)
    row, agent, path, history = frames[tick]
    arm = row['arm']

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    label(26, 19, 'NEUROCATCH    /    42', MINT, 21)
    label(26, 46, 'Learning strategy rules', INK, 33)
    for x, name, value in [(368, 'STREAM', f"{row['stream']+1:02d}"), (487, 'SCENARIO', row['scenario'].title()),
                           (690, 'MODEL', TITLES[row['mode']]), (966, 'MAP', f'{tick+1:02d}  /  {LENGTH}')]:
        label(x, 19, name, MUTED, 19)
        label(x, 46, value, INK, 27)
    for rect in [(24, 100, 686, 480), (726, 100, 390, 480), (24, 595, 1092, 95)]:
        pg.draw.rect(screen, CARD, rect, border_radius=12)
    f.draw_map(screen, label, agent.opened, agent.blocked, agent.pos, None, ())
    label(750, 124, 'SELECTED STRATEGY', MUTED, 18)
    label(986, 124, 'SOLVED', MUTED, 18)
    label(750, 149, s.NAMES[arm], s.COLORS[arm], 34)
    label(986, 149, f"{row['success']} / {TASKS}", INK, 32)
    pg.draw.line(screen, (63, 80, 103), (750, 193), (1092, 193))
    if path:
        for x, name in [(750, 'TEST'), (883, 'VALUE'), (1017, 'CUTOFF')]:
            label(x, 214, name, MUTED, 18)
        for i, (name, value, cutoff, low) in enumerate(path):
            y = 245+37*i
            tint = BLUE if low else GOLD
            label(750, y, describe(name), INK, 20)
            label(873, y, f'{value:+.4f}', tint, 20)
            label(963, y, '<=' if low else '>', tint, 20)
            label(1014, y, f'{cutoff:+.4f}', MUTED, 20)
        label(750, 470, 'Path    '+'  /  '.join(row['path']), MINT, 20)
    elif row['mode'] == 'rule':
        recent = [u.side(v) if abs(v) >= .375 else 0 for v in history[-2:]]
        label(750, 222, 'HAND-WRITTEN RULE    /    41', MUTED, 19)
        label(750, 257, 'Pattern    '+s.context(recent).title(), INK, 25)
        for i, text in enumerate(('Unclear     Fixed', 'Repeat      Follow', 'Flip            Opposite')):
            label(750, 317+i*39, text, (BLUE, MINT, GOLD)[i], 22)
    else:
        label(750, 222, 'SINGLE STRATEGY', MUTED, 19)
        label(750, 257, 'No splits used', INK, 24)
    pg.draw.line(screen, (63, 80, 103), (750, 501), (1092, 501))
    label(750, 526, 'Stream total', MUTED, 22)
    wins = sum(r['success'] for r, *_ in frames[:tick+1])
    label(943, 526, f'{wins} / {(tick+1)*TASKS}', INK, 25)

    label(45, 610, 'PAST DEMAND', INK, 18)
    label(45, 635, 'East above', GOLD, 18)
    label(45, 659, 'West below', BLUE, 18)
    for i in range(12):
        x = 229+75*i
        pg.draw.line(screen, MUTED, (x-24, 635), (x+24, 635))
        if len(history) >= 12-i:
            v = history[i-12]
            height = round(abs(v)*28)
            if height:
                pg.draw.rect(screen, GOLD if v > 0 else BLUE,
                             (x-18, 635-height if v > 0 else 636, 36, height), border_radius=3)
            label(x, 674, tick-11+i, MUTED, 17, True)
    label(26, 704, 'D   Regular switch     F   False alarm     C   Tree / rule     M   Model     T   Scenario     G   Stream     B / N   Back / next', INK, 20)
    label(26, 730, 'SPACE   Play / pause     R   Restart     E   End     ESC   Close', MUTED, 19)
    label(1028, 730, 'Paused' if paused else 'Playing', MINT, 19)


def demo():
    screen = pg.display.set_mode(f.SIZE)
    pg.display.set_caption('NeuroCatch  /  Learning strategy rules')
    models = load_models()
    weights = m.policy_weights(m.load_models(), 'learned')
    scenario, stream, mode = 'mixed', 0, 'pruned'
    frames = replay(scenario, stream, mode, models, weights)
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
            if key in (pg.K_m, pg.K_g, pg.K_t, pg.K_d, pg.K_f, pg.K_c):
                if key == pg.K_m:
                    mode = MODES[(MODES.index(mode)+1) % len(MODES)]
                if key == pg.K_g:
                    stream = (stream+1) % STREAMS
                if key == pg.K_t:
                    scenario = SCENARIOS[(SCENARIOS.index(scenario)+1) % len(SCENARIOS)]
                if key == pg.K_c:
                    mode, paused = ('pruned' if mode == 'rule' else 'rule'), True
                if key in (pg.K_d, pg.K_f):
                    scenario, tick = ('blocks', 24) if key == pg.K_d else ('irregular', 52)
                    stream, mode, paused = 0, 'pruned', True
                frames = replay(scenario, stream, mode, models, weights)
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
