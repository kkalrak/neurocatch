"""Experiment 35. Evolve arithmetic expressions that update learner weights."""
import csv
import math
import random
from itertools import product

import numpy as np

import forge as f
import strategy as s
from strategy import MATRIX, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

PILOT, RUNS = f.PILOT, f.RUNS
TRANSFER_OFFSET = 3500
BATCH, GENERATIONS = f.BATCH, f.GENERATIONS
OPS = {'+': np.add, '-': np.subtract, '*': np.multiply, '/': np.divide,
       'min': np.minimum, 'max': np.maximum}
TERMS = ('w', 'p', 'm', '0.01', '0.05', '0.25', '0.5', '1', '2')
MAX_NODES, MAX_DEPTH, MAX_VALUE = 15, 5, 1e6
SEARCHES = ('evolve', 'random')
MODES = ('evolve', 'random', 'founder', 'bayes', 'uniform', 'tuned34', 'forge34', 'learned33')
BAYES = ('*', 'p', 'w')


def node(op, a, b):
    if op in ('+', '*', 'min', 'max') and repr(a) > repr(b):
        a, b = b, a
    return op, a, b


def display(expr):
    if isinstance(expr, str):
        return expr
    op, a, b = expr
    if op in ('min', 'max'):
        return f'{op}({display(a)}, {display(b)})'
    return f'({display(a)} {op} {display(b)})'


def paths(expr, path=()):
    yield path, expr
    if isinstance(expr, tuple):
        for i in (1, 2):
            yield from paths(expr[i], path+(i,))


def splice(expr, path, subtree):
    if not path:
        return subtree
    op, a, b = expr
    if path[0] == 1:
        return node(op, splice(a, path[1:], subtree), b)
    return node(op, a, splice(b, path[1:], subtree))


def valid(expr):
    nodes = list(paths(expr))
    leaves = {x for _, x in nodes if isinstance(x, str)}
    return (len(nodes) <= MAX_NODES and max(len(k) for k, _ in nodes) <= MAX_DEPTH
            and {'w', 'p'} <= leaves and leaves <= set(TERMS))


def grow(rng, depth):
    if depth == 0 or rng.random() < .28:
        return rng.choice(TERMS+('w', 'p', 'w', 'p'))
    op = rng.choice(tuple(OPS)+('*', '+', '*'))
    return node(op, grow(rng, depth-1), grow(rng, depth-1))


def propose(rng, parents):
    if not parents:
        return grow(rng, rng.randint(1, 4))
    expr = parents[0][3]
    path, _ = rng.choice(list(paths(expr)))
    if len(parents) == 2:
        _, graft = rng.choice(list(paths(parents[1][3])))
    else:
        graft = grow(rng, rng.randint(0, 3))
    return splice(expr, path, graft)


def calculate(expr, w, p, m):
    if isinstance(expr, str):
        if expr == 'w':
            return w
        if expr == 'p':
            return p
        if expr == 'm':
            return m
        return float(expr)
    op, a, b = expr
    left, right = calculate(a, w, p, m), calculate(b, w, p, m)
    value = OPS[op](left, right)
    # Preserve an invalid subexpression even if min/max would hide infinity.
    if op == '/':
        value = np.where(np.isfinite(value), value, np.nan)
    return value


def evaluate(expr, chances, capture=False):
    """Score noisy feedback, snapshot weights BEFORE each reading, never use clean labels."""
    size, length, n = chances.shape
    w = np.full((size, n), 1/n)
    logloss = np.zeros(size)
    history = np.empty_like(chances) if capture else None
    rejected = np.zeros(size, dtype=int)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for tick in range(length):
            if capture:
                history[:, tick] = w
            p = chances[:, tick]
            m = (w*p).sum(axis=1, keepdims=True)
            logloss -= np.log(m[:, 0])
            raw = calculate(expr, w, p, m)
            total = raw.sum(axis=1, keepdims=True)
            bad = ((~np.isfinite(total)) | (total <= 0) |
                   (raw < 0).any(axis=1, keepdims=True) |
                   (raw > MAX_VALUE).any(axis=1, keepdims=True))
            if bad.any():
                rejected += bad[:, 0]
                if not capture:
                    return math.inf, None, rejected
                # Test failures cannot influence selection. Keep this stream's
                # previous weights for one round and report each fallback.
                w = np.where(bad, w, raw/total)
            else:
                w = raw/total
    return float(logloss.mean()/length), history, rejected


def search(rep, mode, chances):
    rng = random.Random(3500000+rep)
    seen, ranked, history, leaders = set(), [], [], []
    for generation in range(GENERATIONS):
        elite = ranked[:4]
        attempts = 0
        for j in range(BATCH):
            while True:
                attempts += 1
                parents = []
                if mode == 'evolve' and elite and attempts < 500:
                    count = 2 if len(elite) > 1 and rng.random() < .45 else 1
                    parents = rng.sample(elite, count)
                expr = propose(rng, parents)
                if expr not in seen and valid(expr):
                    break
            seen.add(expr)
            cost, _, _ = evaluate(expr, chances)
            nodes = len(list(paths(expr)))
            index = len(history)
            if np.isfinite(cost):
                ranked.append((cost, nodes, index, expr))
            history.append(dict(rep=rep, search=mode, generation=generation+1, index=index,
                                parents='-'.join(str(q[2]) for q in parents), formula=display(expr),
                                nodes=nodes, rejected=int(not np.isfinite(cost)),
                                train_loss=round(cost, 10) if np.isfinite(cost) else ''))
        ranked.sort()
        if not ranked:
            raise RuntimeError('No usable formula in initial population')
        leaders.append(ranked[0][3])
        for row in history[-BATCH:]:
            row['leader'] = ranked[0][2]
            row['best_loss'] = round(ranked[0][0], 10)
    return leaders, history


def six_chances(h):
    return np.exp(-h.surprise)


def tune_template(rep, chances):
    # Same six components and candidate count as the arithmetic searches.
    params = list(product(f.GAIN, f.SHARE, f.GATE))
    subset = random.Random(3510000+rep).sample(params, BATCH*GENERATIONS)
    programs = [f.Program(tuple(range(s.N)), *args) for args in subset]
    scores, _ = template(programs, chances)
    return programs[int(scores.argmin())]


def template(programs, chances, capture=False):
    size, length, n = chances.shape
    gain, share, gate = (np.array([getattr(p, k) for p in programs])[:, None, None]
                         for k in ('gain', 'share', 'gate'))
    w = np.full((len(programs), size, n), 1/n)
    loss, history = np.zeros(w.shape[:2]), []
    for tick in range(length):
        if capture:
            history.append(w.copy())
        prob = chances[:, tick]
        mass = (w*prob).sum(axis=2, keepdims=True)
        loss -= np.log(mass[:, :, 0])
        w *= prob**gain
        w /= w.sum(axis=2, keepdims=True)
        reset = np.where(mass < gate, share, 0.)
        w = w*(1-reset)+reset/n
    return loss.mean(axis=1)/length, np.stack(history, axis=2) if capture else None


def fit(rep):
    train = s.generate(f.OFFSET+rep, True)
    h = s.observe(train.inputs, train.readings)
    chances = six_chances(h)
    selector = s.fit(h)
    archive, logs = {}, []
    for name in SEARCHES:
        archive[name], history = search(rep, name, chances)
        logs.extend(history)
    tuned = tune_template(rep, chances)
    inputs = f.components(train.inputs, train.readings)
    leader34, _, _ = f.search(f.sensor_chances(inputs, train.readings), rep, 'evolve')
    return archive, logs, selector, tuned, leader34


def prepare(rep, fitted=None, offset=f.OFFSET):
    archive, logs, selector, tuned, leader34 = fit(rep) if fitted is None else fitted
    test = s.generate(offset+rep, False)
    observed = s.observe(test.inputs, test.readings)
    chances = six_chances(observed)
    weights, failures, forecasts = {}, {}, {}
    cache = {}
    for mode in SEARCHES:
        for gen, expr in enumerate(archive[mode]):
            if expr not in cache:
                cache[expr] = evaluate(expr, chances, True)
            _, weights[mode, gen], failures[mode, gen] = cache[expr]
        weights[mode] = weights[mode, GENERATIONS-1]
        failures[mode] = failures[mode, GENERATIONS-1]
    weights['founder'] = weights['evolve', 0]
    failures['founder'] = failures['evolve', 0]
    weights['bayes'] = s.mix(observed.evidence, 1.)
    weights['uniform'] = np.full_like(observed.forecast, 1/s.N)
    weights['tuned34'] = template([tuned], chances, True)[1][0]
    weights['learned33'] = s.mix(selector.estimate(observed.features))
    for mode, w in weights.items():
        forecasts[mode] = s.forecasts(observed, w)
    forecasts['forge34'] = f.execute({'forge34': leader34}, test.inputs, test.readings)[0]['forge34']
    return archive, logs, test, weights, forecasts, failures


def run(rep, fitted=None, offset=f.OFFSET):
    archive, logs, test, weights, forecasts, failures = prepare(rep, fitted, offset)
    truth = MATRIX[test.rules, test.inputs]
    rows, progress = [], []
    for mode in MODES:
        for case, (first, second) in enumerate(test.regimes):
            p = forecasts[mode][case]
            loss = (p-truth[case])**2
            rows.append(dict(rep=rep, case=case, group=s.GROUPS[int(first != second)], mode=mode,
                             first=s.WORLDS[first], second=s.WORLDS[second],
                             brier=round(loss.mean(), 8), accuracy=round(((p > .5) == truth[case]).mean(), 8),
                             transition=round(loss[s.HALF:s.HALF+16].mean(), 8),
                             late=round(loss[-16:].mean(), 8),
                             fallbacks=int(failures[mode][case]) if mode in failures else 0))
    for mode in SEARCHES:
        for i, expr in enumerate(archive[mode]):
            p = forecasts[mode, i]
            progress.append(dict(rep=rep, search=mode, generation=i+1, formula=display(expr),
                                 brier=round(((p-truth)**2).mean(), 8),
                                 accuracy=round(((p > .5) == truth).mean(), 8),
                                 max_bayes_gap=round(float(np.abs(p-forecasts['bayes']).max()), 12),
                                 fallbacks=int(failures[mode, i].sum())))
    return rows, logs, progress


def comparisons(rows, runs):
    draws = np.random.default_rng(3500).integers(runs, size=(10000, runs))
    for group in ('all',)+s.GROUPS:
        subset = [r for r in rows if group == 'all' or r['group'] == group]
        by_mode = {m: [r for r in subset if r['mode'] == m] for m in MODES}
        for metric in ('brier', 'accuracy', 'transition', 'late'):
            for mode in MODES[1:]:
                diff = np.array([a[metric]-b[metric] for a, b in zip(by_mode['evolve'], by_mode[mode])])
                means = diff.reshape(runs, -1).mean(axis=1)
                lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
                yield dict(group=group, metric=metric, right=mode, difference=round(means.mean(), 8),
                           low95=round(lo, 8), high95=round(hi, 8),
                           lower=int(sum(diff < 0)), equal=int(sum(diff == 0)), higher=int(sum(diff > 0)))


def benchmark(start=PILOT, runs=RUNS, write=True):
    rows, log, curve, transfer = [], [], [], []
    for rep in range(start, start+runs):
        fitted = fit(rep)
        data, history, progress = run(rep, fitted)
        rows.extend(data)
        log.extend(history)
        curve.extend(progress)
        transfer.extend(run(rep, fitted, TRANSFER_OFFSET)[0])
    pairs = list(comparisons(rows, runs))
    if write:
        for name, batch in [('formula', rows), ('formula_search', log), ('formula_progress', curve),
                            ('formula_pairs', pairs), ('formula_transfer', transfer),
                            ('formula_transfer_pairs', list(comparisons(transfer, runs)))]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(batch[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(batch)
    for m in MODES:
        subset = [r for r in rows if r['mode'] == m]
        print(m, *(f"{k}={np.mean([r[k] for r in subset]):.5f}" for k in ('brier', 'accuracy')),
              'fallbacks', sum(r['fallbacks'] for r in subset))
    return rows, log, pairs, curve, transfer


SIZE = (1140, 764)


def replay(rep):
    archive, logs, test, weights, predictions, _ = prepare(rep)
    chances = six_chances(s.observe(test.inputs, test.readings))
    return archive, logs, test, weights, predictions, chances


def panel(screen, episode, rep, mode, gen, case, tick, paused):
    screen.fill(BG)
    archive, logs, test, weights, predictions, chances = episode
    trials = [r for r in logs if r['search'] == mode]
    row = trials[trials[gen*BATCH]['leader']]
    expr = archive[mode][gen]
    w, p = weights[mode, gen][case, tick], chances[case, tick]
    with np.errstate(all='ignore'):
        raw = calculate(expr, w, p, w@p)
    ok = np.isfinite(raw).all() and raw.sum() > 0 and raw.min() >= 0 and raw.max() <= MAX_VALUE
    updated = raw/raw.sum() if ok else w

    def label(x, y, text, color=INK, size=22, center=False, width=None):
        font = pg.font.Font(None, size)
        while width and font.size(str(text))[0] > width and size > 13:
            size -= 1
            font = pg.font.Font(None, size)
        glyph = font.render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    label(26, 19, 'NEUROCATCH    /    35', MINT, 21)
    label(26, 46, 'Formula evolution', INK, 35)
    label(368, 19, f'SET   {rep-PILOT+1:02d}', MUTED, 19)
    label(368, 46, 'Genetic search' if mode == 'evolve' else 'Random search', GOLD, 28)
    label(689, 19, 'GENERATION', MUTED, 19)
    label(689, 46, f'{gen+1}   /   {GENERATIONS}', INK, 27)
    label(897, 19, 'FORMULAS TRIED', MUTED, 19)
    label(897, 46, f'{(gen+1)*BATCH}   /   {GENERATIONS*BATCH}', INK, 27)

    box(25, 102, 690, 186)
    label(47, 123, f"BEST FORMULA    #{row['index']}", MINT, 21)
    parent = row['parents']
    source = ('From #'+parent.replace('-', ' and #')) if parent else 'Generated directly'
    label(454, 123, source, MUTED, 19)
    label(47, 163, display(expr), INK, 36, width=640)
    label(47, 221, 'w   Current weight', GOLD, 20)
    label(248, 221, 'p   Chance of reading', BLUE, 20)
    label(472, 221, 'm   Weighted mean of p', MUTED, 20)
    label(47, 255, 'Divide each result by the sum to obtain the next weights.' if ok else
          'Invalid update. Keep the previous weights.', MUTED if ok else PINK, 19)

    box(731, 102, 384, 186)
    label(753, 123, 'TRAINING LOSS', MUTED, 19)
    label(976, 122, f"{row['train_loss']:.5f}", MINT, 22)
    losses = [trials[i*BATCH]['best_loss'] for i in range(gen+1)]
    scale = max(1e-6, max(losses)-min(losses))
    points = [(767+44*i, 172+round(65*(max(losses)-v)/scale)) for i, v in enumerate(losses)]
    for i in range(GENERATIONS):
        x = 767+44*i
        pg.draw.line(screen, (54, 70, 91), (x, 162), (x, 243))
        label(x, 264, i+1, GOLD if i == gen else MUTED, 18, True)
    if gen:
        pg.draw.lines(screen, MINT, False, points, 2)
    for i, point in enumerate(points):
        pg.draw.circle(screen, GOLD if i == gen else MINT, point, 5)

    box(25, 304, 690, 356)
    label(47, 325, f'TEST   {case+1:02d}     /     ROUND   {tick+1:02d} OF {s.LENGTH}', INK, 21)
    label(405, 325, f'Reading   {"AB"[test.readings[case, tick]]}', BLUE, 20)
    label(594, 325, 'Paused' if paused else 'Playing', MUTED, 19)
    for x, title in [(47, 'LEARNER'), (227, 'w'), (326, 'p'), (426, 'RESULT'), (543, 'NEXT WEIGHT')]:
        label(x, 374, title, MUTED, 18)
    for j, name in enumerate(s.NAMES):
        y = 413+40*j
        label(47, y, name, INK, 20)
        label(212, y, f'{w[j]:.1%}', GOLD, 20)
        label(311, y, f'{p[j]:.1%}', BLUE, 20)
        label(426, y, f'{raw[j]:.4g}', INK, 20, width=89)
        box(540, y+2, 80, 10, BG, 4)
        if updated[j] > 0:
            box(540, y+2, max(1, round(80*updated[j])), 10, MINT, 4)
        label(634, y, f'{updated[j]:.1%}', MINT, 20)

    box(731, 304, 384, 356)
    label(753, 325, 'MEAN TEST ERROR', INK, 21)
    label(753, 357, 'All 96 rounds of this task. Lower is better.', MUTED, 18)
    truth = MATRIX[test.rules[case], test.inputs[case]]
    for i, (key, name) in enumerate([((mode, gen), 'Current formula'), ('bayes', 'Bayes'),
                                    ('forge34', 'Phase 34'), ('tuned34', 'Phase 34 on six'),
                                    ('learned33', 'Phase 33')]):
        err = np.mean((predictions[key][case]-truth)**2)
        y = 404+42*i
        label(753, y, name, MINT if not i else INK, 21)
        label(998, y, f'{err:.5f}', MINT if not i else INK, 21)
    rejected = sum(r['rejected'] for r in trials[:(gen+1)*BATCH])
    label(753, 620, f'{rejected} formulas rejected in training', PINK if rejected else MUTED, 19)

    label(26, 691, 'LEFT / RIGHT   Generation      M   Search      T   Test task      G   Next set      D   Demo', INK, 21)
    label(26, 724, 'SPACE   Pause / play      B / N   Previous / next round      R   Replay      ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Formula evolution')
    rep, mode, gen, case, tick, paused = PILOT, 'evolve', GENERATIONS-1, 5, 0, False
    episode = replay(rep)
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
            if key in (pg.K_n, pg.K_b):
                tick = max(0, min(s.LENGTH-1, tick+(1 if key == pg.K_n else -1)))
                paused = True
            if key in (pg.K_LEFT, pg.K_RIGHT):
                gen = max(0, min(GENERATIONS-1, gen+(1 if key == pg.K_RIGHT else -1)))
                paused = True
            if key == pg.K_r:
                tick, paused = 0, False
            if key == pg.K_m:
                mode = SEARCHES[1-SEARCHES.index(mode)]
            if key == pg.K_t:
                case = (case+1) % s.TEST
            if key == pg.K_g:
                rep = PILOT+(rep-PILOT+1) % RUNS
                episode = replay(rep)
            if key == pg.K_d:
                if rep != PILOT:
                    episode = replay(PILOT)
                rep, mode, gen, case, tick, paused = PILOT, 'evolve', GENERATIONS-1, 5, 58, True
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 470:
            tick = min(s.LENGTH-1, tick+1)
            paused = tick == s.LENGTH-1
            last = now
        panel(screen, episode, rep, mode, gen, case, tick, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
