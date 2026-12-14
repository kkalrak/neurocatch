"""Experiment 33. Learn to select a passage learner from previous prediction errors."""
import csv
from dataclasses import dataclass

import numpy as np

from doubt import ALL, MATRIX, VALUES, pattern, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

PILOT, RUNS, TRAIN, TEST, LENGTH = 8, 64, 24, 8, 96
HALF, HORIZON = LENGTH//2, 8
RATES = np.array([0., .02, .16]*2)
NOISE = np.repeat([.02, .20], 3)
NAMES = ('Keep / low', 'Slow / low', 'Fast / low', 'Keep / high', 'Slow / high', 'Fast / high')
N = len(NAMES)
FIXED = tuple('fixed_'+str(i) for i in range(N))
MODES = ('learned', 'single', 'raw_single', 'raw_mix', 'train_best', 'recent', 'evidence',
         'bayes', 'uniform', 'swapped', 'no_history', 'train_8', 'train_16') + FIXED
SHARPNESS = 35.
GROUPS = ('stable', 'shift')
WORLDS = ('Quiet', 'Noisy', 'Volatile', 'Both')
TRAIN_SETTINGS = ((.02, 0.), (.20, 0.), (.02, .14), (.20, .14))
TEST_SETTINGS = ((.045, .002), (.18, .002), (.045, .115), (.18, .115))


@dataclass(frozen=True)
class Batch:
    regimes: np.ndarray
    rules: np.ndarray
    inputs: np.ndarray
    readings: np.ndarray


def generate(rep, training):
    rng = np.random.default_rng([3300, rep, int(training)])
    settings = np.array(TRAIN_SETTINGS if training else TEST_SETTINGS)
    # Each group starts in every regime equally often. Switching worlds
    # exchange both noise and volatility halfway through the episode.
    size = TRAIN if training else TEST
    first = np.arange(size) % 4
    second = np.where(np.arange(size) < size//2, first, 3-first)
    regimes = np.stack((first, second), axis=1)
    schedule = np.repeat(regimes, HALF, axis=1)
    inputs = rng.integers(len(VALUES), size=(size, LENGTH))
    rules = rng.integers(len(ALL), size=inputs.shape)
    replace = rng.random(inputs.shape) < settings[schedule, 1]
    for i in range(1, LENGTH):
        rules[:, i] = np.where(replace[:, i], rules[:, i], rules[:, i-1])
    actual = MATRIX[rules, inputs]
    flips = rng.random(inputs.shape) < settings[schedule, 0]
    readings = np.logical_xor(actual, flips).astype(int)
    return Batch(regimes, rules, inputs, readings)


@dataclass(frozen=True)
class History:
    forecast: np.ndarray
    features: np.ndarray
    losses: np.ndarray
    surprise: np.ndarray
    recent: np.ndarray
    evidence: np.ndarray


def observe(inputs, readings):
    """One shared sensor reading per round. Snapshot all decisions before feedback."""
    size, length = inputs.shape
    weights = np.full((size, N, len(ALL)), 1/len(ALL))
    loss = np.zeros((size, N))
    logloss = np.zeros_like(loss)
    fast = np.zeros_like(loss)
    slow = np.zeros_like(loss)
    forecasts, features, losses, surprises, recent, evidence = [], [], [], [], [], []
    for i in range(length):
        weights *= 1-RATES[None, :, None]
        weights += RATES[None, :, None]/len(ALL)
        outputs = MATRIX[:, inputs[:, i]].T
        prob = np.einsum('bnh,bh->bn', weights, outputs).round(12)
        # The selector never sees rule IDs, switch times, clean labels or error rates.
        features.append(np.concatenate((fast, slow, logloss/max(i, 1), loss,
                                        weights.max(axis=2)), axis=1))
        forecasts.append(prob)
        recent.append(loss.argmin(axis=1))
        evidence.append(logloss.copy())
        y = readings[:, i, None]
        squared = (prob-y)**2
        losses.append(squared)
        loss = .875*loss+.125*squared
        likelihood = np.where(outputs[:, None, :] == y[:, :, None],
                              1-NOISE[None, :, None], NOISE[None, :, None])
        weights *= likelihood
        normalizer = weights.sum(axis=2)
        weights /= normalizer[:, :, None]
        surprise = -np.log(normalizer)
        surprises.append(surprise)
        logloss += surprise
        fast = .75*fast+.25*surprise
        slow = .95*slow+.05*surprise
    return History(*(np.stack(items, axis=1) for items in
                     (forecasts, features, losses, surprises, recent, evidence)))


def targets(losses):
    """Future relative sensor losses are labels in training episodes only."""
    centered = losses-losses.mean(axis=2, keepdims=True)
    sums = np.cumsum(centered, axis=1)
    sums = np.pad(sums, ((0, 0), (1, 0), (0, 0)))
    start = np.arange(losses.shape[1])
    end = np.minimum(start+HORIZON, len(start))
    return (sums[:, end]-sums[:, start])/(end-start)[None, :, None]


@dataclass(frozen=True)
class Selector:
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    bias: np.ndarray
    best: int

    def estimate(self, features):
        return ((features-self.center)/self.scale) @ self.coef + self.bias


def training_indices(count):
    # Include complete groups of four from both the constant and switching schedules.
    if count not in (8, 16, TRAIN):
        raise ValueError('Expected 8, 16 or 24 training environments')
    return np.r_[0:count//2, TRAIN//2:TRAIN//2+count//2]


def fit(history, raw=False, count=TRAIN):
    index = training_indices(count)
    losses = history.losses if raw else history.surprise
    losses = losses[index]
    x = history.features[index].reshape(-1, history.features.shape[-1])
    y = targets(losses).reshape(-1, N)
    center, scale, bias = x.mean(axis=0), x.std(axis=0).clip(.001), y.mean(axis=0)
    z = (x-center)/scale
    ridge = .03*len(x)*np.eye(z.shape[1])
    coef = np.linalg.solve(z.T@z+ridge, z.T@(y-bias))
    best = int(losses.mean(axis=(0, 1)).argmin())
    return Selector(center, scale, coef, bias, best)


def mix(cost, sharpness=SHARPNESS):
    w = np.exp(-sharpness*(cost-cost.min(axis=-1, keepdims=True)))
    return w/w.sum(axis=-1, keepdims=True)


def choices(model, raw, h):
    scores = model.estimate(h.features)
    picked = mix(scores)
    noisy = mix(raw.estimate(h.features))
    one = np.eye(N)
    # Permute histories within the same half of the test set, preserving
    # the counts of each selected strategy at every time point.
    donor = np.arange(len(picked)) ^ 3
    result = dict(learned=picked, single=one[picked.argmax(axis=2)],
                  raw_single=one[noisy.argmax(axis=2)], raw_mix=noisy,
                  train_best=np.broadcast_to(one[model.best], picked.shape),
                  recent=one[h.recent], evidence=one[h.evidence.argmin(axis=2)],
                  bayes=mix(h.evidence, 1.), uniform=np.full_like(picked, 1/N),
                  swapped=picked[donor], no_history=np.broadcast_to(mix(model.bias), picked.shape))
    for i, m in enumerate(FIXED):
        result[m] = np.broadcast_to(one[i], picked.shape)
    return scores, result


def forecasts(h, weights):
    return (weights*h.forecast).sum(axis=2).round(12)


def prepare(rep):
    train = generate(rep, True)
    examples = observe(train.inputs, train.readings)
    model = fit(examples)
    test = generate(rep, False)
    history = observe(test.inputs, test.readings)
    scores, picked = choices(model, fit(examples, raw=True), history)
    for count in (8, 16):
        picked[f'train_{count}'] = mix(fit(examples, count=count).estimate(history.features))
    return model, test, history, scores, picked


def run(rep):
    model, data, h, scores, picked = prepare(rep)
    actual = MATRIX[data.rules, data.inputs]
    rows, log = [], []
    for m, weights in picked.items():
        ids = weights.argmax(axis=2)
        p = forecasts(h, weights)
        loss = (p-actual)**2
        for i in range(TEST):
            first, second = data.regimes[i]
            rows.append(dict(rep=rep, case=i, group=GROUPS[int(first != second)], mode=m,
                             first=WORLDS[first], second=WORLDS[second], train_best=model.best,
                             brier=round(loss[i].mean(), 8),
                             accuracy=round(((p[i] > .5) == actual[i]).mean(), 8),
                             early=round(loss[i, :16].mean(), 8),
                             transition=round(loss[i, HALF:HALF+16].mean(), 8),
                             late=round(loss[i, -16:].mean(), 8),
                             switches=int(np.count_nonzero(np.diff(ids[i])))))
            if m == 'learned':
                for t, selected in enumerate(ids[i]):
                    log.append(dict(rep=rep, case=i, step=t+1, profile=pattern(data.inputs[i, t]),
                                    selected=selected, forecast=round(p[i, t], 8),
                                    truth=int(actual[i, t]), reading=data.readings[i, t],
                                    relative_loss=round(scores[i, t, selected], 8),
                                    **{f'w{j}': round(w, 6) for j, w in enumerate(weights[i, t])}))
    return rows, log


def comparisons(rows, runs):
    draws = np.random.default_rng(3300).integers(runs, size=(10000, runs))
    for group in ('all',)+GROUPS:
        subset = [r for r in rows if group == 'all' or r['group'] == group]
        by_mode = {m: [r for r in subset if r['mode'] == m] for m in MODES}
        for metric in ('brier', 'accuracy', 'early', 'transition', 'late'):
            for m in MODES[1:]:
                diff = np.array([a[metric]-b[metric] for a, b in zip(by_mode['learned'], by_mode[m])])
                means = diff.reshape(runs, -1).mean(axis=1)
                lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
                yield dict(group=group, metric=metric, right=m, difference=round(means.mean(), 8),
                           low95=round(lo, 8), high95=round(hi, 8),
                           lower=int(sum(diff < 0)), equal=int(sum(diff == 0)), higher=int(sum(diff > 0)))


def benchmark(start=PILOT, runs=RUNS, write=True):
    rows, log = [], []
    for rep in range(start, start+runs):
        r, events = run(rep)
        rows.extend(r)
        log.extend(events)
    pairs = list(comparisons(rows, runs))
    if write:
        for name, batch in [('strategy', rows), ('strategy_trace', log), ('strategy_pairs', pairs)]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(batch[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(batch)
    for m in MODES:
        subset = [r for r in rows if r['mode'] == m]
        print(m, *(f"{k}={np.mean([r[k] for r in subset]):.5f}"
                   for k in ('brier', 'accuracy', 'early', 'transition', 'late', 'switches')))
    return rows, log, pairs


SIZE = (1140, 764)
COLORS = ((109, 212, 198), (93, 165, 247), (174, 144, 248),
          (190, 215, 116), (249, 191, 93), (252, 127, 139))
TITLES = ('Learned blend', 'Top choice', 'Raw top choice', 'Raw blend', 'Training winner',
          'Recent error', 'Best evidence', 'Bayesian blend', 'Equal weights', 'Swapped weights',
          'No history', '8 training runs', '16 training runs') + NAMES


def panel(screen, rep, case, mode, episode, tick, paused):
    screen.fill(BG)
    model, data, h, _, picked = episode
    weights = picked[mode][case]
    w = weights[tick]
    truth = MATRIX[data.rules[case], data.inputs[case]]
    probs = forecasts(h, picked[mode])[case]
    baseline = h.forecast[case, :, model.best]
    regime = data.regimes[case, tick//HALF]

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    def risk(pred):
        return np.mean((pred[:tick+1]-truth[:tick+1])**2)

    label(26, 19, 'NEUROCATCH    /    33', MINT, 21)
    label(26, 45, 'Learning to learn', INK, 35)
    label(340, 19, f'SET   {rep-PILOT+1:02d}      TASK   {case+1:02d}', MUTED, 19)
    label(340, 46, TITLES[MODES.index(mode)], GOLD, 28)
    label(681, 19, 'ROUND', MUTED, 19)
    label(681, 46, f'{tick+1:02d}  /  {LENGTH}', INK, 28)
    label(894, 19, 'OBSERVER VIEW', MUTED, 19)
    label(894, 46, ('Quiet', 'Noisy', 'Volatile', 'Noisy + volatile')[regime], BLUE, 27)

    box(25, 101, 675, 331)
    for x, title in [(49, 'MEMORY'), (191, 'NOISE'), (335, 'PREDICT B'), (477, 'WEIGHT')]:
        label(x, 124, title, MUTED, 19)
    for j, color in enumerate(COLORS):
        y = 171+j*44
        box(50, y-5, 10, 12, color, 3)
        label(76, y-7, NAMES[j].split(' / ')[0], INK, 21)
        label(196, y-7, f'{NOISE[j]:.0%}', INK, 21)
        label(341, y-7, f'{h.forecast[case, tick, j]:.1%}', INK, 21)
        box(475, y-5, 121, 12, BG, 5)
        if w[j] >= .005:
            box(475, y-5, max(2, round(121*w[j])), 12, color, 5)
        label(611, y-7, f'{w[j]:.1%}', color, 21)

    box(715, 101, 400, 331)
    label(739, 124, 'FORECAST', MUTED, 19)
    label(934, 124, 'INPUT', MUTED, 19)
    p = probs[tick]
    label(739, 155, f'{"B" if p > .5 else "A"}    {max(p,1-p):.1%}', MINT, 28)
    label(934, 155, pattern(data.inputs[case, tick]), INK, 27)
    label(739, 207, 'READING', MUTED, 19)
    label(934, 207, 'TRUE CARRIER', MUTED, 19)
    y = data.readings[case, tick]
    label(739, 237, 'AB'[y], PINK if y != truth[tick] else INK, 27)
    label(934, 237, 'AB'[int(truth[tick])], INK, 27)
    pg.draw.line(screen, (57, 74, 97), (738, 282), (1091, 282))
    label(739, 303, 'MEAN BRIER SCORE     /     LOWER IS BETTER', MUTED, 18)
    label(739, 343, TITLES[MODES.index(mode)], MINT, 21)
    label(991, 343, f'{risk(probs):.4f}', MINT, 22)
    label(739, 383, 'Training winner', GOLD, 21)
    label(991, 383, f'{risk(baseline):.4f}', GOLD, 22)

    box(25, 449, 1090, 216)
    label(47, 470, 'STRATEGY WEIGHTS BY ROUND', INK, 20)
    label(395, 470, 'Colors match the six rows above', MUTED, 19)
    changed = data.regimes[case, 0] != data.regimes[case, 1] and tick >= HALF
    if changed:
        label(735, 470, 'Rates changed in round 49', PINK, 19)
    label(1011, 470, 'Paused' if paused else 'End' if tick == LENGTH-1 else 'Playing', INK, 18)
    for value in (0, .5, 1):
        y = 614-round(103*value)
        label(49, y-6, f'{value:.0%}', MUTED, 17)
        pg.draw.line(screen, (56, 73, 95), (116, y), (1087, y))
    for i, row in enumerate(weights[:tick+1]):
        low = 614
        for j, total in enumerate(np.cumsum(row)):
            high = 614-round(total*103)
            if high < low:
                box(122+10*i, high, 10, low-high, COLORS[j], 0)
            low = high
    if changed:
        pg.draw.line(screen, INK, (602, 501), (602, 621), 2)
    for i in (0, 15, 31, 47, 63, 79, 95):
        label(127+i*10, 641, i+1, MUTED, 18, True)
    label(26, 691, 'D   Demo      M   Method      LEFT / RIGHT   Task      G   Next set      J   Midpoint      E   End', INK, 21)
    label(26, 725, 'SPACE   Pause / play      B / N   Previous / next round      R   Replay      ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Learning to learn')
    rep, case, mode, tick, paused = PILOT, 4, 'learned', 0, False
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
            if key in (pg.K_n, pg.K_b):
                tick, paused = max(0, min(LENGTH-1, tick+(1 if key == pg.K_n else -1))), True
            if key == pg.K_j:
                tick, paused = HALF, True
            if key == pg.K_e:
                tick, paused = LENGTH-1, True
            if key == pg.K_r:
                tick, paused = 0, False
            if key == pg.K_m:
                mode = MODES[(MODES.index(mode)+1) % len(MODES)]
            if key in (pg.K_LEFT, pg.K_RIGHT):
                case = (case+(1 if key == pg.K_RIGHT else -1)) % TEST
            if key == pg.K_g:
                rep = PILOT+(rep-PILOT+1) % RUNS
                episode = prepare(rep)
            if key == pg.K_d:
                rep, case, mode, tick, paused = PILOT, 4, 'learned', LENGTH-1, True
                episode = prepare(rep)
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 300:
            tick = min(LENGTH-1, tick+1)
            last = now
        panel(screen, rep, case, mode, episode, tick, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
