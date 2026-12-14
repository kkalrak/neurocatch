"""Experiment 36. Search for small networks of passage learners and prune their connections."""
import csv
import random
import sys
from statistics import median
from time import perf_counter_ns
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np

import strategy as s
from strategy import MATRIX, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

PILOT, RUNS, OFFSET = 8, 64, 3600
BATCH, GENERATIONS, WINDOW = 12, 8, 12
LEARNER_COST, EDGE_COST = .002, .0001
OPS = ('mean', 'recent', 'memory')
ALL = tuple(range(s.N))
MODES = ('pruned', 'before', 'loss_only', 'random', 'random_before', 'flat_same', 'flat_all', 'flat_search',
         'learned33', 'smooth35')


@dataclass(frozen=True, order=True)
class Graph:
    readout: str
    direct: tuple
    heads: tuple

    @cached_property
    def active(self):
        return tuple(sorted(set(self.direct).union(*(ids for _, ids in self.heads))))

    @property
    def edges(self):
        return len(self.direct)+sum(len(ids)+1 for _, ids in self.heads)

    def code(self):
        def pack(op, ids):
            return op+'('+','.join(map(str, ids))+')'
        return pack(self.readout, list(self.direct)+[pack(op, ids) for op, ids in self.heads])


def graph(op, direct, heads=()):
    wires, groups = set(direct), set()
    for method, ids in heads:
        ids = tuple(sorted(set(ids)))
        if len(ids) > 1:
            groups.add((method, ids))
        else:
            wires.update(ids)
    if not wires:
        if not groups:
            return None
        if len(groups) == 1:
            method, ids = groups.pop()
            return Graph(method, ids, ())
    if len(wires)+len(groups) == 1:
        op = 'mean'
    return Graph(op, tuple(sorted(wires)), tuple(sorted(groups)))


def deletions(g):
    """Drop one wire, then collapse empty, duplicate and one-input mixers."""
    candidates = set()
    for i in g.direct:
        candidates.add(graph(g.readout, set(g.direct)-{i}, g.heads))
    for j, (op, ids) in enumerate(g.heads):
        others = g.heads[:j]+g.heads[j+1:]
        candidates.add(graph(g.readout, g.direct, others))
        for i in ids:
            candidates.add(graph(g.readout, g.direct, others+((op, set(ids)-{i}),)))
    return sorted(child for child in candidates if child and child.edges < g.edges)


def random_head(rng):
    return rng.choice(OPS), tuple(rng.sample(ALL, rng.randint(2, 5)))


def sample(rng):
    count = rng.randrange(3)
    wires = rng.sample(ALL, rng.randint(max(0, 2-count), 6))
    return graph(rng.choice(OPS), wires, [random_head(rng) for _ in range(count)])


def mutate(rng, g):
    op, wires, heads = g.readout, set(g.direct), list(g.heads)
    choice = rng.randrange(5)
    if choice == 0:
        op = rng.choice(OPS)
    elif choice == 1:
        wires.symmetric_difference_update([rng.choice(ALL)])
    elif choice == 2 or not heads:
        if len(heads) == 2:
            heads.pop(rng.randrange(2))
        else:
            heads.append(random_head(rng))
    elif choice == 3:
        j = rng.randrange(len(heads))
        method, ids = heads[j]
        heads[j] = (rng.choice(OPS), ids) if rng.random() < .5 else (
            method, set(ids) ^ {rng.choice(ALL)})
    else:
        heads.pop(rng.randrange(len(heads)))
    return graph(op, wires, heads)


def sources(inputs, readings, ids):
    """Execute only the active learners, sharing each posterior between all its consumers."""
    size, length = inputs.shape
    rates = s.RATES[list(ids), None]
    noise = s.NOISE[list(ids), None]
    weights = np.full((size, len(ids), len(s.ALL)), 1/len(s.ALL))
    predictions = np.empty((size, length, len(ids)))
    likelihoods = np.empty_like(predictions)
    for tick in range(length):
        weights *= 1-rates
        weights += rates/len(s.ALL)
        possible = MATRIX[:, inputs[:, tick]].T
        predictions[:, tick] = np.einsum('bph,bh->bp', weights, possible).round(12)
        correct = possible == readings[:, tick, None]
        weights *= np.where(correct[:, None, :], 1-noise, noise)
        total = weights.sum(axis=2)
        weights /= total[:, :, None]
        likelihoods[:, tick] = total
    return {i: (predictions[:, :, j], likelihoods[:, :, j]) for j, i in enumerate(ids)}


def merge(op, signals):
    if len(signals) == 1:
        return signals[0]
    p, likelihood = (np.stack(values, axis=2) for values in zip(*signals))
    if op == 'mean':
        return p.mean(axis=2), likelihood.mean(axis=2)
    # Keep the likelihood at t out of the weights used to forecast t.
    cost = np.zeros_like(likelihood)
    cost[:, 1:] = np.cumsum(-np.log(likelihood[:, :-1]), axis=1)
    if op == 'recent':
        cost[:, WINDOW:] -= cost[:, :-WINDOW].copy()
    elif op != 'memory':
        raise ValueError(op)
    w = s.mix(cost, 1.)
    return (w*p).sum(axis=2), (w*likelihood).sum(axis=2)


def forward(g, signals, cache=None):
    heads = {} if cache is None else cache
    values = [signals[i] for i in g.direct]
    for key in g.heads:
        op, ids = key
        if key not in heads:
            heads[key] = merge(op, [signals[i] for i in ids])
        values.append(heads[key])
    return merge(g.readout, values)


def execute(g, inputs, readings):
    return forward(g, sources(inputs, readings, g.active))[0].round(12)


def penalty(g):
    return LEARNER_COST*len(g.active)+EDGE_COST*g.edges


class Judge:
    def __init__(self, signals):
        self.signals, self.cache, self.losses = signals, {}, {}

    def loss(self, g):
        if g not in self.losses:
            likelihood = forward(g, self.signals, self.cache)[1]
            self.losses[g] = round(float(-np.log(likelihood).mean()), 12)
        return self.losses[g]

    def objective(self, g):
        return round(self.loss(g)+penalty(g), 12)

    def prune(self, start):
        chain = [start]
        while True:
            g = chain[-1]
            child = min(deletions(g), key=self.objective, default=None)
            if child is None or self.objective(child) >= self.objective(g):
                return chain
            chain.append(child)


def describe(g, judge):
    return dict(wiring=g.code(), active=len(g.active), heads=len(g.heads), edges=g.edges,
                train_loss=judge.loss(g), objective=judge.objective(g))


def search(rep, judge, method):
    rng = random.Random(3600000+rep)
    graphs, seen, log = [], set(), []
    for gen in range(GENERATIONS):
        elites = sorted(range(len(graphs)), key=lambda i: judge.objective(graphs[i]))[:5]
        attempts = 0
        for _ in range(BATCH):
            while True:
                attempts += 1
                parent = None
                if method == 'evolve' and elites and attempts < 200 and rng.random() < .85:
                    parent = rng.choice(elites)
                    g = mutate(rng, graphs[parent])
                else:
                    g = sample(rng)
                if g and g not in seen:
                    break
            seen.add(g)
            log.append(dict(rep=rep, search=method, generation=gen+1, index=len(graphs),
                            parent=parent, **describe(g, judge)))
            graphs.append(g)
        leader = min(range(len(graphs)), key=lambda i: judge.objective(graphs[i]))
        for row in log[-BATCH:]:
            row['leader'] = leader
    return graphs[leader], min(graphs, key=judge.loss), log


def fit(rep, inputs, readings):
    judge = Judge(sources(inputs, readings, ALL))
    before, loss_only, log = search(rep, judge, 'evolve')
    random_best, _, random_log = search(rep, judge, 'random')
    chain = judge.prune(before)
    random_chain = judge.prune(random_best)
    winner = chain[-1]
    flat = min((graph(op, winner.active) for op in OPS), key=judge.loss)
    full = min((graph(op, ALL) for op in OPS), key=judge.loss)
    shallow = {graph(op, ids) for n in range(1, s.N+1) for ids in combinations(ALL, n) for op in OPS}
    graphs = dict(pruned=winner, before=before, loss_only=loss_only, random=random_chain[-1],
                  random_before=random_best, flat_same=flat, flat_all=full,
                  flat_search=min(sorted(shallow), key=judge.objective))
    pruning = [dict(rep=rep, search=method, step=i, **describe(g, judge))
               for method, path in [('evolve', chain), ('random', random_chain)]
               for i, g in enumerate(path)]
    return graphs, log+random_log, pruning


def smooth(h):
    # Formula 77 from experiment 35, applied to all six learners.
    w = np.full_like(h.forecast[:, 0], 1/s.N)
    out = np.empty(h.forecast.shape[:2])
    for tick in range(h.forecast.shape[1]):
        out[:, tick] = (w*h.forecast[:, tick]).sum(axis=1)
        w = (w+.01)*np.exp(-h.surprise[:, tick])
        w /= w.sum(axis=1, keepdims=True)
    return out.round(12)


def prepare(rep):
    train = s.generate(OFFSET+rep, True)
    graphs, log, pruning = fit(rep, train.inputs, train.readings)
    selector = s.fit(s.observe(train.inputs, train.readings))
    test = s.generate(OFFSET+rep, False)
    pred = {m: execute(g, test.inputs, test.readings) for m, g in graphs.items()}
    h = s.observe(test.inputs, test.readings)
    pred['learned33'] = s.forecasts(h, s.mix(selector.estimate(h.features)))
    pred['smooth35'] = smooth(h)
    return graphs, log, pruning, test, pred


def run(rep):
    graphs, log, pruning, test, pred = prepare(rep)
    truth = MATRIX[test.rules, test.inputs]
    rows = []
    for mode in MODES:
        g = graphs.get(mode)
        for i, (first, second) in enumerate(test.regimes):
            loss = (truth[i]-pred[mode][i])**2
            rows.append(dict(rep=rep, case=i, group=s.GROUPS[int(first != second)], mode=mode,
                             wiring=g.code() if g else mode, active=len(g.active) if g else s.N,
                             heads=len(g.heads) if g else '', edges=g.edges if g else '',
                             brier=round(loss.mean(), 8),
                             accuracy=round(((pred[mode][i] > .5) == truth[i]).mean(), 8),
                             transition=round(loss[s.HALF:s.HALF+16].mean(), 8),
                             late=round(loss[-16:].mean(), 8)))
    return rows, log, pruning


def timing():
    """Time fresh evaluation of all eight tasks, with no training or cache reuse."""
    methods = ('pruned', 'before', 'flat_all', 'flat_search', 'flat_same')
    records = []
    for rep in range(PILOT, PILOT+RUNS):
        graphs, _, _, test, _ = prepare(rep)
        times = {m: [] for m in methods}
        order = list(methods)
        rng = random.Random(rep)
        for repeat in range(8):
            rng.shuffle(order)
            for m in order:
                start = perf_counter_ns()
                execute(graphs[m], test.inputs, test.readings)
                ns = perf_counter_ns()-start
                if repeat:
                    times[m].append(ns)
        for m, measurements in times.items():
            records.append(dict(rep=rep, mode=m, tasks=s.TEST, rounds=s.LENGTH, repeats=7,
                                median_ms=median(measurements)/1e6))
    with open(ROOT/'wiring_timing.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    for m in methods:
        print(m, median(r['median_ms'] for r in records if r['mode'] == m), 'ms')


def comparisons(rows, runs):
    draws = np.random.default_rng(3600).integers(runs, size=(10000, runs))
    for group in ('all',)+s.GROUPS:
        subset = [r for r in rows if group == 'all' or r['group'] == group]
        by_mode = {m: [r for r in subset if r['mode'] == m] for m in MODES}
        for metric in ('brier', 'accuracy', 'transition', 'late', 'active'):
            for mode in MODES[1:]:
                diff = np.array([a[metric]-b[metric] for a, b in zip(by_mode['pruned'], by_mode[mode])])
                means = diff.reshape(runs, -1).mean(axis=1)
                lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
                yield dict(group=group, metric=metric, right=mode, difference=round(means.mean(), 8),
                           low95=round(lo, 8), high95=round(hi, 8),
                           lower=int(sum(diff < 0)), equal=int(sum(diff == 0)), higher=int(sum(diff > 0)))


def benchmark(start=PILOT, runs=RUNS, write=True):
    rows, log, pruning = [], [], []
    for rep in range(start, start+runs):
        data, history, path = run(rep)
        rows.extend(data)
        log.extend(history)
        pruning.extend(path)
    pairs = list(comparisons(rows, runs))
    if write:
        for name, batch in [('wiring', rows), ('wiring_search', log), ('wiring_pruning', pruning),
                            ('wiring_pairs', pairs)]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(batch[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(batch)
    for m in MODES:
        subset = [r for r in rows if r['mode'] == m]
        print(m, *(f"{k}={np.mean([r[k] for r in subset]):.5f}"
                   for k in ('brier', 'accuracy', 'active')))
    return rows, log, pruning, pairs


SIZE = (1152, 782)
DISPLAY = ('pruned', 'random', 'flat_search', 'flat_same', 'flat_all', 'loss_only')
TITLES = ('Evolution + pruning', 'Random + pruning', 'Flat search', 'Flattened winner',
          'All six learners', 'Training loss only')
DEMO = PILOT+5


def replay(rep, mode):
    graphs, _, pruning, test, predictions = prepare(rep)
    truth = MATRIX[test.rules, test.inputs]
    risks = {m: float(np.mean((p-truth)**2)) for m, p in predictions.items()}
    if mode not in ('pruned', 'random'):
        return [(graphs[mode], risks[mode])], risks
    before, method = ('before', 'evolve') if mode == 'pruned' else ('random_before', 'random')
    steps = [(graphs[before], risks[before])]
    for row in pruning:
        if row['search'] == method and row['step'] > 0:
            child = next(g for g in deletions(steps[-1][0]) if g.code() == row['wiring'])
            pred = execute(child, test.inputs, test.readings)
            steps.append((child, float(np.mean((pred-truth)**2))))
    return steps, risks


def panel(screen, episode, rep, mode, step, paused):
    steps, risks = episode
    g, risk = steps[step]
    initial = steps[0][0]
    screen.fill(BG)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    def wire(points, color):
        pg.draw.lines(screen, color, False, points, 3)
        x, y = points[-1]
        pg.draw.polygon(screen, color, [(x, y), (x-9, y-6), (x-9, y+6)])

    def node(x, y, w, name, subtitle, color):
        box(x, y-35, w, 70, (37, 55, 78), 10)
        pg.draw.rect(screen, color, (x, y-35, w, 70), 2, border_radius=10)
        label(x+w//2, y-10, name.upper(), color, 22, True)
        label(x+w//2, y+13, subtitle, INK, 17, True)

    label(27, 19, 'NEUROCATCH    /    36', MINT, 21)
    label(27, 46, 'Network search', INK, 35)
    label(332, 19, f'SET   {rep-PILOT+1:02d}', MUTED, 19)
    label(332, 46, TITLES[DISPLAY.index(mode)], GOLD, 28)
    label(730, 19, 'PRUNING STEP', MUTED, 19)
    label(730, 46, f'{step}   /   {len(steps)-1}', INK, 27)
    label(949, 19, 'STATUS', MUTED, 19)
    label(949, 46, 'Final' if step == len(steps)-1 else 'Paused' if paused else 'Pruning', MINT, 25)

    box(25, 99, 735, 480)
    for x, title in [(47, 'LEARNERS'), (349, 'MIXERS'), (602, 'OUTPUT')]:
        label(x, 120, title, MUTED, 19)
    levels = [346] if len(g.heads) == 1 else [268, 424]
    out_x, out_y = 594, 346
    def pos(i):
        return 180+66*i
    def port(i, count):
        return round((i-(count-1)/2)*min(15, 54/max(1, count-1)))
    for j, i in enumerate(g.direct):
        y = pos(i)
        if g.heads:
            sign = -1 if i < 3 else 1
            lane = out_y+sign*(148+12*min(i, 5-i))
            end = out_y+sign*(30-8*min(i, 5-i))
            wire([(206, y-7), (242, y-7), (303, lane), (518, lane),
                  (564+6*min(i, 5-i), end), (out_x, end)], GOLD)
        else:
            end = out_y+port(j, len(g.direct))
            wire([(206, y), (265, y), (524, end), (out_x, end)], GOLD)
    for j, (op, ids) in enumerate(g.heads):
        color = (MINT, BLUE)[j]
        y = levels[j]
        for k, i in enumerate(ids):
            end = y+port(k, len(ids))
            start = pos(i)+6+7*j
            wire([(206, start), (227, start), (319, end), (338, end)], color)
        end = out_y+(0 if len(g.heads) == 1 else j*14-7)
        wire([(486, y), (505, y), (562, end), (out_x, end)], color)
        node(338, y, 148, op, f'{len(ids)} inputs', color)
    for i in ALL:
        active = i in g.active
        y = pos(i)
        box(46, y-23, 160, 46, (42, 61, 85) if active else BG, 8)
        label(57, y-7, i, MINT if active else MUTED, 20)
        label(82, y-7, s.NAMES[i], INK if active else MUTED, 20)
        if not active:
            pg.draw.line(screen, (91, 108, 130), (80, y), (190, y), 1)
    count = len(g.direct)+len(g.heads)
    node(out_x, out_y, 142, g.readout, f'{count} input'+('s' if count != 1 else ''), GOLD)
    label(47, 551, 'Gold   Direct path', GOLD, 18)
    label(243, 551, 'Green / blue   Mixer path', MINT, 18)
    label(490, 551, 'Struck through   Inactive', MUTED, 18)

    box(776, 99, 351, 480)
    label(799, 122, 'EXECUTION COST', INK, 20)
    for j, (title, value, total) in enumerate([
            ('Active learners', len(g.active), s.N), ('Connections', g.edges, 20),
            ('Rule updates / round', len(g.active)*len(s.ALL), s.N*len(s.ALL))]):
        y = 168+58*j
        label(799, y, title, MUTED, 20)
        label(1038, y, value, INK, 22)
        box(799, y+25, 300, 7, BG, 3)
        box(799, y+25, round(300*value/total), 7, MINT, 3)
    pg.draw.line(screen, (60, 76, 97), (799, 350), (1100, 350))
    label(799, 371, 'MEAN TEST ERROR', INK, 20)
    label(799, 400, '8 tasks in this set. Lower is better.', MUTED, 18)
    for i, (name, value) in enumerate([('This network', risk), ('Starting network', steps[0][1]),
                                       ('All six learners', risks['flat_all']), ('Flat search', risks['flat_search'])]):
        y = 440+31*i
        label(799, y, name, MINT if not i else MUTED, 20)
        label(1016, y, f'{value:.5f}', MINT if not i else INK, 20)

    box(25, 595, 1102, 83)
    label(47, 609, 'CONNECTION PLAN', MUTED, 18)
    label(47, 637, g.code(), INK, 24 if len(g.code()) < 64 else 19)
    label(849, 609, 'REMOVED SINCE START', MUTED, 18)
    links = initial.edges-g.edges
    removed = len(initial.active)-len(g.active)
    label(849, 637, f'{links} link{"s" if links != 1 else ""}     {removed} learner{"s" if removed != 1 else ""}', GOLD, 22)
    label(27, 711, 'LEFT / RIGHT   Pruning step      M   Method      G   Next set      D   Demo      R   Replay', INK, 21)
    label(27, 745, 'SPACE   Pause / play       ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Network search')
    rep, mode, step, paused = PILOT, 'pruned', 0, False
    episode = replay(rep, mode)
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
            if key in (pg.K_LEFT, pg.K_RIGHT):
                step = max(0, min(len(episode[0])-1, step+(1 if key == pg.K_RIGHT else -1)))
                paused = True
            if key == pg.K_r:
                step, paused = 0, False
            if key in (pg.K_m, pg.K_g, pg.K_d):
                if key == pg.K_m:
                    mode = DISPLAY[(DISPLAY.index(mode)+1) % len(DISPLAY)]
                if key == pg.K_g:
                    rep = PILOT+(rep-PILOT+1) % RUNS
                if key == pg.K_d:
                    rep, mode = DEMO, 'pruned'
                episode = replay(rep, mode)
                step, paused = len(episode[0])-1, True
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 1500:
            step = min(len(episode[0])-1, step+1)
            last = now
        panel(screen, episode, rep, mode, step, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    elif '--timing' in sys.argv:
        timing()
    else:
        benchmark()
    pg.quit()
