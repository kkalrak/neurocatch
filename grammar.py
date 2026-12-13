"""Experiment 26. A discrete channel, unseen combinations and translation."""
import csv
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

from signals import ROOT, pg, watch, BG, MINT, GOLD, INK, MUTED, PINK, CARD, TOKENS, PALETTE

PILOT, RUNS, GENERATIONS = 8, 128, 5
STEPS, IMITATE = 96, 16
PENALTY, WARMUP = .05, 12
BATCH = 8
FIELDS = ('Place', 'Action', 'State')
WORDS = (('Dock', 'Hill', 'Lake', 'Cave'), ('Scan', 'Move', 'Wait', 'Charge'),
         ('Ready', 'Low', 'Busy', 'Offline'))
STATES = np.array(list(product(range(4), repeat=3)), dtype=int)
ORDERS = np.array(list(permutations(range(3))))
RENAMES = np.array(list(permutations(range(4))))
BASIS = np.eye(4)[STATES].reshape(64, 12)
POWERS = np.array([16, 4, 1])


def split(rep):
    """Every pair of attributes occurs three times in training and once in test."""
    rng = np.random.default_rng(260000 + rep)
    checksum = sum(rng.permutation(4)[column] for column in STATES.T) % 4
    train = rng.permutation(np.flatnonzero(checksum != 0))
    return train, np.flatnonzero(checksum == 0)


def softmax(logits):
    scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return scores / scores.sum(axis=-1, keepdims=True)


def probabilities(inputs, weights):
    logits = inputs @ weights
    return softmax(logits.reshape(*logits.shape[:-1], 3, 4)).reshape(logits.shape)


def gradients(inputs, targets, sender, listener):
    """Differentiate expected reconstruction loss over all 64 discrete messages."""
    q = probabilities(inputs, sender)
    p = probabilities(BASIS, listener)
    # Each slot samples independently given the complete situation.
    mass = np.exp(np.log(q) @ BASIS.T)
    cost = -targets @ np.log(p).swapaxes(-1, -2)
    centered = cost - (mass*cost).sum(axis=-1, keepdims=True)
    send_error = (mass*centered) @ BASIS
    receive_error = mass.sum(axis=1)[..., None]*p - mass.swapaxes(1, 2) @ targets
    return (inputs.swapaxes(1, 2) @ send_error / inputs.shape[1],
            BASIS.T @ receive_error / inputs.shape[1])


@dataclass
class Code:
    send: np.ndarray
    read: np.ndarray

    def decode(self, messages):
        return self.read[messages @ POWERS]


def group_gradient(weights):
    """Smoothed group lasso over all nine field/slot blocks, without choosing an order."""
    blocks = weights.reshape(len(weights), 3, 4, 3, 4)
    norms = np.sqrt((blocks**2).sum(axis=(2, 4), keepdims=True) + .0001)
    return (blocks/norms).reshape(weights.shape)


def fit(seeds, train, teachers=None, holistic=False, sparse=False):
    """Train separate sender/listener teams in parallel. Only train IDs enter the loss."""
    features = np.eye(64) if holistic else BASIS
    x, y = features[train], BASIS[train]
    rngs = [np.random.default_rng(seed) for seed in seeds]
    weights = [np.stack([rng.normal(0, .12, (n, 12)) for rng in rngs])
               for n in (features.shape[1], 12)]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    if teachers is not None:
        examples = np.stack([t.send[ids[:12]] for t, ids in zip(teachers, train)])
        tokens = BASIS[examples @ POWERS]
    demos = IMITATE if teachers is not None else 0
    for step in range(1, STEPS+1):
        if step <= demos:
            # Only paired demonstrations. No teacher weights are copied.
            samples = x[:, :12]
            ds = samples.swapaxes(1, 2) @ (probabilities(samples, weights[0])-tokens) / 12
            dr = tokens.swapaxes(1, 2) @ (probabilities(tokens, weights[1])-y[:, :12]) / 12
        else:
            ds, dr = gradients(x, y, *weights)
            if sparse and step > demos + WARMUP:
                ds += PENALTY * group_gradient(weights[0])
                dr += PENALTY * group_gradient(weights[1])
        for i, grad in enumerate((ds, dr)):
            first[i] = .9*first[i] + .1*grad
            second[i] = .999*second[i] + .001*grad**2
            weights[i] -= .08*(first[i]/(1-.9**step))/(np.sqrt(second[i]/(1-.999**step)) + 1e-8)
    send = (features @ weights[0]).reshape(-1, 64, 3, 4).argmax(axis=-1)
    read = (BASIS @ weights[1]).reshape(-1, 64, 3, 4).argmax(axis=-1)
    return [Code(a, b) for a, b in zip(send, read)]


@dataclass
class Translation:
    order: np.ndarray
    rename: np.ndarray

    def apply(self, messages):
        return self.rename[np.arange(3), messages[..., self.order]]


def align(source, target):
    """Find the best slot permutation and three bijections using paired examples only."""
    # For each target slot, score every source slot under all symbol renamings.
    candidates = RENAMES[:, source]
    matches = (candidates[..., None] == target[None, :, None, :]).sum(axis=1)
    best = matches.max(axis=0)
    scores = best[ORDERS, np.arange(3)].sum(axis=1)
    order = ORDERS[scores.argmax()]
    names = matches.argmax(axis=0)[order, np.arange(3)]
    return Translation(order, RENAMES[names])


def exact(left, right):
    return float((left == right).all(axis=-1).mean())


def text_of(message):
    return ''.join(TOKENS[x] for x in message)


def assess(rep, generation, ids, test, team, ancestor, previous, mode):
    train_words = team.send[ids]
    novel = team.send[test]
    rule = align(STATES[ids], train_words)
    role = rule.apply(STATES[ids])
    return dict(rep=rep, generation=generation, mode=mode, train=exact(team.decode(train_words), STATES[ids]),
                unseen=exact(team.decode(novel), STATES[test]),
                unique=len(np.unique(train_words @ POWERS)),
                regularity=float((role == train_words).mean()),
                rule_unseen=exact(rule.apply(STATES[test]), novel),
                order=''.join('PAS'[i] for i in rule.order),
                agreement=exact(previous.send[test], novel),
                ancestor=exact(ancestor.decode(novel), STATES[test]))


def evaluate(rep, ids, test, a, b, fresh, holistic, plain, plain_b):
    src = a.send[test]
    goal = STATES[test]
    plain_table = align(plain.send[ids[:32]], plain_b.send[ids[:32]])
    row = dict(rep=rep, sparse=exact(a.decode(src), goal),
               plain=exact(plain.decode(plain.send[test]), goal),
               plain_translate=exact(plain_b.decode(plain_table.apply(plain.send[test])), goal),
               fresh=exact(fresh.decode(fresh.send[test]), goal),
               holistic=exact(holistic.decode(holistic.send[test]), goal),
               holistic_train=exact(holistic.decode(holistic.send[ids]), STATES[ids]),
               scrambled=float(np.mean([exact(a.decode(src[:, order]), goal) for order in ORDERS[1:]])),
               foreign=exact(b.decode(src), goal))
    for n in (4, 8, 16, 32):
        anchors = ids[:n]
        table = align(a.send[anchors], b.send[anchors])
        row[f'translate_{n}'] = exact(b.decode(table.apply(src)), goal)
    # A whole-message dictionary abstains when a source string is absent.
    lookup = {}
    for k in ids[:32]:
        lookup.setdefault(text_of(a.send[k]), b.send[k])
    row['lookup'] = sum(text_of(s) in lookup and np.array_equal(b.decode(lookup[text_of(s)]), meaning)
                        for s, meaning in zip(src, goal)) / len(test)
    row['coverage'] = sum(text_of(s) in lookup for s in src) / len(test)
    return row


def simulate(reps):
    splits = [split(rep) for rep in reps]
    train = np.stack([ids for ids, _ in splits])
    teams = []
    for sparse, side in ((True, 0), (True, 1), (False, 0), (False, 1)):
        history = []
        for generation in range(GENERATIONS):
            seeds = [2700000 + side*100000 + rep*GENERATIONS + generation for rep in reps]
            # Rotate demonstrations, keeping all held-out situations invisible.
            inputs = np.roll(train, -12*(generation-1), axis=1)
            history.append(fit(seeds, inputs, history[-1] if history else None, sparse=sparse))
        teams.append(history)
    final_seeds = [2700000 + rep*GENERATIONS + GENERATIONS-1 for rep in reps]
    inputs = np.roll(train, -12*(GENERATIONS-2), axis=1)
    fresh = fit(final_seeds, inputs, sparse=True)
    holistic = fit(final_seeds, inputs, holistic=True)
    for i, rep in enumerate(reps):
        yield (rep, *splits[i], [batch[i] for batch in teams[0]], teams[1][-1][i],
               fresh[i], holistic[i], [batch[i] for batch in teams[2]], teams[3][-1][i])


def comparisons(rows):
    rng = np.random.default_rng(2600)
    draws = rng.integers(len(rows), size=(10000, len(rows)))
    pairs = [('sparse', x) for x in ('plain', 'fresh', 'holistic', 'scrambled', 'foreign')]
    pairs.extend((f'translate_{n}', 'foreign') for n in (4, 8, 16, 32))
    pairs.extend([('translate_32', 'lookup'), ('translate_32', 'plain_translate'), ('sparse', 'translate_32')])
    for left, right in pairs:
        diff = np.array([100*(r[left]-r[right]) for r in rows])
        lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
        yield dict(left=left, right=right, difference_pp=round(float(diff.mean()), 4),
                   low95=round(float(lo), 4), high95=round(float(hi), 4),
                   wins=int(sum(diff > 0)), ties=int(sum(diff == 0)), losses=int(sum(diff < 0)))


def benchmark():
    history, results, messages = [], [], []
    for start in range(PILOT, PILOT+RUNS, BATCH):
        batch = range(start, min(start+BATCH, PILOT+RUNS))
        for rep, ids, test, gens, b, fresh, holistic, plain, plain_b in simulate(batch):
            for mode, series in [('sparse', gens), ('plain', plain)]:
                for i, team in enumerate(series):
                    history.append(assess(rep, i+1, ids, test, team, series[0], series[max(0, i-1)], mode))
            a = gens[-1]
            results.append(evaluate(rep, ids, test, a, b, fresh, holistic, plain[-1], plain_b))
            table = align(a.send[ids[:32]], b.send[ids[:32]])
            for k in test:
                src = a.send[k]
                dest = table.apply(src)
                messages.append(dict(rep=rep, situation=int(k), signal=text_of(src),
                                     decoded=int(a.decode(src) @ POWERS), foreign=int(b.decode(src) @ POWERS),
                                     translated=text_of(dest), decoded_translation=int(b.decode(dest) @ POWERS)))
    for name, rows in [('grammar', results), ('grammar_learning', history),
                       ('grammar_messages', messages), ('grammar_pairs', list(comparisons(results)))]:
        with open(ROOT / (name+'.csv'), 'w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    for key in results[0]:
        if key != 'rep':
            print(key, round(100*np.mean([r[key] for r in results]), 3))


SIZE = (1140, 752)
ANCHORS = (4, 8, 16, 32)


class Example:
    def __init__(self, rep):
        self.rep, self.index, self.count, self.sparse = rep, 0, 32, True
        (_, self.ids, self.test, self.gens, self.other, _, _,
         self.baseline, self.baseline_other) = next(simulate([rep]))

    def inspect(self):
        series, b = ((self.gens, self.other) if self.sparse else (self.baseline, self.baseline_other))
        a = series[-1]
        k = self.test[self.index]
        anchor = self.ids[:self.count]
        table = align(a.send[anchor], b.send[anchor])
        signal = a.send[k]
        translated = table.apply(signal)
        readouts = [a.decode(signal), b.decode(signal), b.decode(translated)]
        return series, b, table, signal, translated, readouts


def panel(screen, example):
    screen.fill(BG)
    series, b, table, signal, translated, readouts = example.inspect()
    a = series[-1]
    ids, test = example.ids, example.test
    answer = STATES[test[example.index]]
    rule = align(STATES[ids], a.send[ids])
    fit_score = (rule.apply(STATES[ids]) == a.send[ids]).mean()

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    def token(x, y, value):
        box(x-23, y-23, 46, 46, PALETTE[value], 9)
        label(x, y, TOKENS[value], BG, 33, True)

    label(26, 19, 'NEUROCATCH    /    26', MINT, 22)
    label(26, 45, 'Message structure', INK, 37)
    label(366, 19, f'PAIR   {example.rep-PILOT+1:03d} / {RUNS}', MUTED, 20)
    label(366, 48, 'Sparse connections' if example.sparse else 'No penalty', GOLD, 28)
    label(690, 19, 'HELD OUT', MUTED, 20)
    label(690, 48, f'Case   {example.index+1:02d} / 16', INK, 27)
    label(905, 19, 'TRANSLATION', MUTED, 20)
    label(905, 48, f'{example.count} paired examples', INK, 25)

    box(25, 98, 463, 328)
    label(47, 119, 'SIGNAL    /    Group A to B', INK, 22)
    label(47, 163, 'Sent by A', MUTED, 20)
    label(47, 354, 'For B', MUTED, 20)
    xs = [189, 302, 415]
    for j, i in enumerate(table.order):
        # Line color identifies the incoming symbol, not its meaning.
        pg.draw.line(screen, PALETTE[signal[i]], (xs[i], 225), (xs[j], 325), 3)
    for j, x in enumerate(xs):
        label(x, 161, FIELDS[rule.order[j]], MUTED, 19, True)
        token(x, 199, signal[j])
        token(x, 351, translated[j])
        label(x, 395, f'from slot {table.order[j]+1}', MUTED, 18, True)
    label(46, 259, 'Reorder', INK, 20)
    label(46, 282, '+ relabel', INK, 20)

    box(505, 98, 610, 328)
    label(528, 119, 'WHAT DID THE LISTENER UNDERSTAND?', INK, 22)
    for j, title in enumerate(FIELDS):
        label(770 + j*128, 168, title.upper(), MUTED, 18, True)
    for i, (name, values) in enumerate(zip(('Intended', 'A reads A', 'B reads A', 'B after translation'),
                                            (answer, *readouts))):
        y = 211 + i*55
        if not i:
            box(521, y-22, 578, 44, (39, 56, 80), 7)
        label(534, y-8, name, INK if not i else MUTED, 21)
        for j, value in enumerate(values):
            color = INK if not i else MINT if value == answer[j] else PINK
            label(770 + j*128, y, WORDS[j][value], color, 23, True)

    box(25, 443, 463, 225)
    label(47, 462, 'NEW COMBINATIONS', INK, 21)
    label(340, 463, 'Group A', MUTED, 19)
    for j, team in enumerate(series):
        value = exact(team.decode(team.send[test]), STATES[test])
        x, h = 85 + 85*j, round(99*value)
        box(x-22, 514, 44, 99, (38, 55, 77), 6)
        if h:
            box(x-22, 613-h, 44, h, MINT, 6)
        label(x, 600-h, f'{value:.0%}', INK, 20, True)
        label(x, 639, f'G{j+1}', MUTED, 20, True)

    box(505, 443, 610, 225)
    label(528, 462, 'ACROSS ALL 16 CASES', INK, 21)
    label(884, 462, f'Slot fit   {fit_score:.1%}', GOLD, 21)
    for i, (name, decoded) in enumerate([('A reads A', a.decode(a.send[test])),
                                         ('B reads A', b.decode(a.send[test])),
                                         ('B after translation', b.decode(table.apply(a.send[test])))]):
        y = 520 + 51*i
        hits = (decoded == STATES[test]).all(axis=1)
        label(528, y-7, name, MUTED, 20)
        for k, hit in enumerate(hits):
            x = 698 + 20*k
            if k == example.index:
                box(x-2, y-14, 19, 28, INK, 4)
            box(x, y-11, 15, 22, MINT if hit else (132, 65, 89), 3)
        label(1063, y, f'{sum(hits)}/16', INK, 21, True)

    label(27, 700, 'LEFT / RIGHT   Case       M   Model       E   Example count       G   Next pair       R   Reset       ESC   Close', INK, 22)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Message structure')
    example = Example(PILOT)
    while True:
        panel(screen, example)
        pg.display.flip()
        event = pg.event.wait()
        if event.type == pg.QUIT:
            return
        if event.type != pg.KEYDOWN:
            continue
        key = event.key
        if key == pg.K_ESCAPE:
            return
        if key in (pg.K_RIGHT, pg.K_LEFT):
            example.index = (example.index + (1 if key == pg.K_RIGHT else -1)) % len(example.test)
        if key == pg.K_m:
            example.sparse = not example.sparse
        if key == pg.K_e:
            example.count = ANCHORS[(ANCHORS.index(example.count)+1) % len(ANCHORS)]
        if key == pg.K_g:
            example = Example(PILOT + (example.rep-PILOT+1) % RUNS)
        if key == pg.K_r:
            example = Example(PILOT)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
