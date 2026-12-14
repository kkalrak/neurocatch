"""Experiment 34. Evolve four-component passage learners using noisy feedback."""
import csv
import random
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

import strategy as s
from strategy import MATRIX, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

PILOT, RUNS, OFFSET = 8, 64, 3400
BATCH, GENERATIONS, ELITES = 12, 8, 4
RATES = (0., .005, .02, .06, .16, .32)
ERRORS = (.02, .06, .12, .20, .30)
PARTS = tuple(product(RATES, ERRORS))
POOL = tuple(range(len(PARTS)))
OLD = tuple(PARTS.index(pair) for pair in zip(s.RATES, s.NOISE))
GAIN = (.25, .5, 1., 1.5, 2.)
SHARE = (.002, .01, .04, .12, .35, .70)
GATE = (.15, .25, .40, 1.)
SEARCHES = ('evolve', 'random', 'old_pool')
MODES = ('evolve', 'random', 'old_pool', 'founder', 'uniform', 'no_reset',
         'learned33', 'bayes33', 'fixed33')


@dataclass(frozen=True, order=True)
class Program:
    parts: tuple
    gain: float
    share: float
    gate: float

    def fields(self):
        return dict(parts='-'.join(map(str, self.parts)), gain=self.gain, share=self.share,
                    gate=self.gate, new_parts=sum(i not in OLD for i in self.parts))


def sample(rng, pool):
    return Program(tuple(sorted(rng.sample(pool, 4))), rng.choice(GAIN),
                   rng.choice(SHARE), rng.choice(GATE))


def breed(rng, left, right, pool):
    # Recombine the four component slots and the three update parameters.
    parts = rng.sample(sorted(set(left.parts+right.parts)), 4)
    params = [rng.choice((a, b)) for a, b in zip(
        (left.gain, left.share, left.gate), (right.gain, right.share, right.gate))]
    # Mutate either an entire component, one ingredient, or the update rule.
    if rng.random() < .6:
        j = rng.randrange(4)
        axis = rng.randrange(3)
        available = [p for p in pool if p not in parts]
        similar = [p for p in available if axis < 2 and PARTS[p][axis] == PARTS[parts[j]][axis]]
        parts[j] = rng.choice(similar or available)
    else:
        j = rng.randrange(3)
        params[j] = rng.choice([v for v in (GAIN, SHARE, GATE)[j] if v != params[j]])
    return Program(tuple(sorted(parts)), *params)


def components(inputs, readings):
    """Cache forecasts, not labels. Each component has its own rule posterior."""
    rates, noise = np.array(PARTS).T
    rates, noise = rates[:, None], noise[:, None]
    size, length = inputs.shape
    n = MATRIX.shape[0]
    weights = np.full((size, len(PARTS), n), 1/n)
    out = np.empty((size, length, len(PARTS)))
    for tick in range(length):
        weights *= 1-rates
        weights += rates/n
        possible = MATRIX[:, inputs[:, tick]].T
        out[:, tick] = np.einsum('bph,bh->bp', weights, possible).round(12)
        correct = possible == readings[:, tick, None]
        weights *= np.where(correct[:, None, :], 1-noise, noise)
        weights /= weights.sum(axis=2, keepdims=True)
    return out


def sensor_chances(predictions, readings):
    noise = np.array(ERRORS*len(RATES))
    p = predictions*(1-2*noise)+noise
    return np.where(readings[:, :, None], p, 1-p)


def evaluate(programs, chances, capture=False):
    """Run candidate programs in parallel with feedback after each prediction."""
    size, length, _ = chances.shape
    ids = np.array([p.parts for p in programs])
    gain, share, gate = (np.array([getattr(p, k) for p in programs])[:, None]
                         for k in ('gain', 'share', 'gate'))
    w = np.full((len(programs), size, 4), .25)
    scores = np.zeros((len(programs), size))
    records = []
    for tick in range(length):
        if capture:
            records.append(w.copy())
        likelihood = chances[:, tick, :].T[ids].transpose(0, 2, 1)
        probability = np.einsum('pbc,pbc->pb', w, likelihood)
        scores -= np.log(probability)
        w *= likelihood**gain[:, :, None]
        w /= w.sum(axis=2, keepdims=True)
        reset = np.where(probability < gate, share, 0.)[:, :, None]
        w = w*(1-reset)+.25*reset
    return scores.mean(axis=1)/length, np.stack(records, axis=2) if capture else None


def search(chances, rep, mode):
    pool = OLD if mode == 'old_pool' else POOL
    rng = random.Random(3400000+rep)
    ranked, seen, history = [], set(), []
    for generation in range(GENERATIONS):
        batch, ancestry = [], []
        while len(batch) < BATCH:
            parents = ()
            if generation and mode != 'random':
                parents = rng.sample(ranked[:ELITES], 2)
                program = breed(rng, parents[0][2], parents[1][2], pool)
            else:
                program = sample(rng, pool)
            if program in seen:
                continue
            seen.add(program)
            batch.append(program)
            ancestry.append(tuple(p[1] for p in parents))
        costs, _ = evaluate(batch, chances)
        for p, cost, parents in zip(batch, costs, ancestry):
            index = len(history)
            ranked.append((float(cost), index, p))
            history.append(dict(rep=rep, search=mode, generation=generation+1, index=index,
                                parents='-'.join(map(str, parents)), **p.fields(),
                                train_loss=round(float(cost), 10)))
        ranked.sort()
        for row in history[-BATCH:]:
            row['leader'] = ranked[0][1]
            row['best_loss'] = round(ranked[0][0], 10)
        if not generation:
            founder = ranked[0][2]
    return ranked[0][2], founder, history


def train(rep, inputs, readings):
    chances = sensor_chances(components(inputs, readings), readings)
    programs, log = {}, []
    for mode in SEARCHES:
        winner, founder, history = search(chances, rep, mode)
        programs[mode] = winner
        log.extend(history)
        if mode == 'evolve':
            programs['founder'] = founder
    programs['uniform'] = replace(programs['evolve'], gain=0., share=0.)
    programs['no_reset'] = replace(programs['evolve'], share=0.)
    return programs, log


def execute(programs, inputs, readings):
    predictions = components(inputs, readings)
    chances = sensor_chances(predictions, readings)
    _, traces = evaluate(list(programs.values()), chances, True)
    forecasts, weights = {}, {}
    for (mode, p), w in zip(programs.items(), traces):
        forecasts[mode] = (w*predictions[:, :, p.parts]).sum(axis=2).round(12)
        weights[mode] = w
    return forecasts, weights


def archived(log, mode):
    """Reconstruct incumbents chosen using training loss alone."""
    trials = [row for row in log if row['search'] == mode]
    return [trials[row['leader']] for row in trials[::BATCH]]


def decode(row):
    return Program(tuple(map(int, row['parts'].split('-'))), row['gain'], row['share'], row['gate'])


def prepare(rep):
    training = s.generate(OFFSET+rep, True)
    programs, log = train(rep, training.inputs, training.readings)
    selector = s.fit(s.observe(training.inputs, training.readings))
    # Only now load the held-out streams. The program genes stay frozen.
    test = s.generate(OFFSET+rep, False)
    replay = {(mode, i): decode(row) for mode in SEARCHES
              for i, row in enumerate(archived(log, mode))}
    predictions, weights = execute({**programs, **replay}, test.inputs, test.readings)
    h = s.observe(test.inputs, test.readings)
    predictions['learned33'] = s.forecasts(h, s.mix(selector.estimate(h.features)))
    predictions['bayes33'] = s.forecasts(h, s.mix(h.evidence, 1.))
    predictions['fixed33'] = h.forecast[:, :, selector.best]
    return programs, log, test, predictions, weights


def run(rep):
    programs, log, test, predictions, _ = prepare(rep)
    truth = MATRIX[test.rules, test.inputs]
    rows = []
    for mode in MODES:
        for case, (first, second) in enumerate(test.regimes):
            p = predictions[mode][case]
            loss = (p-truth[case])**2
            rows.append(dict(rep=rep, case=case, group=s.GROUPS[int(first != second)],
                             mode=mode, first=s.WORLDS[first], second=s.WORLDS[second],
                             brier=round(loss.mean(), 8),
                             accuracy=round(((p > .5) == truth[case]).mean(), 8),
                             transition=round(loss[s.HALF:s.HALF+16].mean(), 8),
                             late=round(loss[-16:].mean(), 8)))
    progress = []
    for mode in SEARCHES:
        for i, row in enumerate(archived(log, mode)):
            p = predictions[mode, i]
            progress.append(dict(rep=rep, search=mode, generation=i+1, leader=row['index'],
                                 train_loss=row['train_loss'], brier=round(((p-truth)**2).mean(), 8),
                                 accuracy=round(((p > .5) == truth).mean(), 8)))
    return rows, log, progress


def comparisons(rows, runs):
    draws = np.random.default_rng(3400).integers(runs, size=(10000, runs))
    for group in ('all',)+s.GROUPS:
        subset = [r for r in rows if group == 'all' or r['group'] == group]
        by_mode = {m: [r for r in subset if r['mode'] == m] for m in MODES}
        for metric in ('brier', 'accuracy', 'transition', 'late'):
            for m in MODES[1:]:
                diff = np.array([a[metric]-b[metric] for a, b in zip(by_mode['evolve'], by_mode[m])])
                means = diff.reshape(runs, -1).mean(axis=1)
                lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
                yield dict(group=group, metric=metric, right=m, difference=round(means.mean(), 8),
                           low95=round(lo, 8), high95=round(hi, 8),
                           lower=int(sum(diff < 0)), equal=int(sum(diff == 0)), higher=int(sum(diff > 0)))


def benchmark(start=PILOT, runs=RUNS, write=True):
    rows, log, curve = [], [], []
    for rep in range(start, start+runs):
        data, history, progress = run(rep)
        rows.extend(data)
        log.extend(history)
        curve.extend(progress)
    pairs = list(comparisons(rows, runs))
    if write:
        for name, batch in [('forge', rows), ('forge_search', log), ('forge_progress', curve),
                            ('forge_pairs', pairs)]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(batch[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(batch)
    for m in MODES:
        subset = [r for r in rows if r['mode'] == m]
        print(m, *(f"{k}={np.mean([r[k] for r in subset]):.5f}"
                   for k in ('brier', 'accuracy', 'transition', 'late')))
    return rows, log, pairs, curve


SIZE = (1140, 776)
TITLES = ('Evolution', 'Random search', 'Six original parts')
COLORS = (MINT, BLUE, GOLD, (186, 145, 255))


def panel(screen, episode, rep, mode, generation, case, paused):
    screen.fill(BG)
    _, log, test, predictions, weights = episode
    leaders = archived(log, mode)
    row = leaders[generation]
    p = decode(row)
    key = mode, generation
    truth = MATRIX[test.rules[case], test.inputs[case]]

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    label(26, 19, 'NEUROCATCH    /    34', MINT, 21)
    label(26, 46, 'Strategy evolution', INK, 35)
    label(371, 19, f'SET   {rep-PILOT+1:02d}', MUTED, 19)
    label(371, 46, TITLES[SEARCHES.index(mode)], GOLD, 28)
    label(701, 19, 'GENERATION', MUTED, 19)
    label(701, 46, f'{generation+1}   /   {GENERATIONS}', INK, 27)
    label(907, 19, 'CANDIDATES TESTED', MUTED, 19)
    label(907, 46, f'{BATCH*(generation+1)}   /   {BATCH*GENERATIONS}', INK, 27)

    box(25, 101, 526, 334)
    label(48, 123, 'BEST TRAINING LOSS', INK, 21)
    label(329, 123, 'Lower is better', MUTED, 19)
    label(48, 157, f"{row['train_loss']:.5f}", MINT, 32)
    label(289, 163, f"First batch   {leaders[0]['train_loss']:.5f}", MUTED, 20)
    values = [r['train_loss'] for r in leaders[:generation+1]]
    top = max(values)+.0005
    low = min(values)-.0005
    for frac in (0, .5, 1):
        y = 215+round(frac*141)
        label(45, y-7, f'{top-frac*(top-low):.4f}', MUTED, 17)
        pg.draw.line(screen, (57, 75, 94), (108, y), (522, y))
    points = [(121+55*i, 215+round(141*(top-v)/(top-low))) for i, v in enumerate(values)]
    if len(points) > 1:
        pg.draw.lines(screen, MINT, False, points, 3)
    for i, point in enumerate(points):
        pg.draw.circle(screen, GOLD if i == generation else MINT, point, 5)
    for i in range(GENERATIONS):
        label(121+55*i, 380, i+1, GOLD if i == generation else MUTED, 18, True)
    label(46, 402, 'Generation', MUTED, 17)
    label(353, 402, 'Paused' if paused else 'Complete' if generation == GENERATIONS-1 else 'Searching', MINT, 17)

    box(566, 101, 549, 334)
    label(588, 122, f"LEADER    #{row['index']}", INK, 23)
    parent = 'Parents   #'+row['parents'].replace('-', '  +  #') if row['parents'] else 'Sampled directly'
    label(804, 123, parent, MUTED, 20)
    for x, title in [(590, 'PART'), (704, 'FORGET'), (835, 'NOISE'), (945, 'SOURCE')]:
        label(x, 170, title, MUTED, 18)
    for i, part in enumerate(p.parts):
        y = 205+i*34
        box(590, y+2, 11, 12, COLORS[i], 3)
        label(610, y, f'#{part}', COLORS[i], 21)
        rate, noise = PARTS[part]
        label(705, y, f'{rate*100:g}%', INK, 21)
        label(835, y, f'{noise:.0%}', INK, 21)
        label(945, y, 'Original' if part in OLD else 'Expanded',
              MUTED if part in OLD else MINT, 20)
    pg.draw.line(screen, (57, 75, 94), (588, 348), (1091, 348))
    for x, title, value in [(589, 'GAIN', f'{p.gain:g}x'), (748, 'REDISTRIBUTE', f'{p.share*100:g}%'),
                            (942, 'IF BELOW', f'{p.gate:.0%}')]:
        label(x, 364, title, MUTED, 17)
        label(x, 392, value, GOLD, 24)

    box(25, 451, 1090, 222)
    label(47, 472, f'TEST   {case+1:02d}    /    COMPONENT WEIGHTS', INK, 20)
    label(439, 472, 'Brier score', MUTED, 19)
    loss = lambda k: np.mean((predictions[k][case]-truth)**2)
    label(552, 472, f'Leader   {loss(key):.4f}', MINT, 20)
    label(758, 472, f'Phase 33   {loss("learned33"):.4f}', GOLD, 20)
    for number in (0, .5, 1):
        label(49, 603-86*number, f'{number:.0%}', MUTED, 17)
    for i, w in enumerate(weights[key][case]):
        base = 610
        for j, total in enumerate(np.cumsum(w)):
            high = 610-round(total*86)
            if high < base:
                box(122+10*i, high, 10, base-high, COLORS[j], 0)
            base = high
    if test.regimes[case, 0] != test.regimes[case, 1]:
        pg.draw.line(screen, INK, (602, 516), (602, 615), 2)
        label(608, 614, 'Rates change', MUTED, 16)
    for i in (0, 15, 31, 47, 63, 79, 95):
        label(127+i*10, 644, i+1, MUTED, 18, True)
    label(47, 638, 'Round', MUTED, 17)
    label(26, 697, 'LEFT / RIGHT   Generation      M   Search method      T   Test task      G   Next set      D   Demo', INK, 21)
    label(26, 732, 'SPACE   Pause / play      R   Replay      ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Strategy evolution')
    rep, case, mode, generation, paused = PILOT, 4, 'evolve', 0, False
    episode = prepare(rep)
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
                generation = max(0, min(GENERATIONS-1, generation+(1 if key == pg.K_RIGHT else -1)))
                paused = True
            if key == pg.K_r:
                generation, paused = 0, False
            if key == pg.K_m:
                mode = SEARCHES[(SEARCHES.index(mode)+1) % len(SEARCHES)]
            if key == pg.K_t:
                case = (case+1) % s.TEST
            if key == pg.K_g:
                rep = PILOT+(rep-PILOT+1) % RUNS
                episode = prepare(rep)
            if key == pg.K_d:
                rep, case, mode, generation, paused = PILOT, 4, 'evolve', GENERATIONS-1, True
                episode = prepare(rep)
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 1300:
            generation = min(GENERATIONS-1, generation+1)
            last = now
        panel(screen, episode, rep, mode, generation, case, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
