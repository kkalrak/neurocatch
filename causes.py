"""Experiment 31. Separate causes from correlated cues by controlled interventions."""
import csv
import random
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

import rules
from synthesis import (Layout, Model, Library, Search, STEPS, INSTALLED, edge, action_name,
                       ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE)

FEATURES = ('Ring', 'Bars', 'Dot', 'Arc', 'Tile', 'Wave')
K = len(FEATURES)
VALUES = tuple(range(1 << K))
PILOT, RUNS, MAPS, CHECKS = 16, 128, 8, 4096
INITIAL, EXTRA = 6, 5
POLICIES = ('active', 'random_flip', 'passive', 'random_mix')
MODES = POLICIES + ('initial', 'oracle')
COMMON = len(VALUES)


def bit(x, i):
    return (x >> i) & 1


def pattern(x):
    return ''.join(str(bit(x, i)) for i in range(K))


@dataclass(frozen=True)
class Hypothesis:
    features: tuple
    table: int

    def predict(self, x):
        row = sum(bit(x, i) << j for j, i in enumerate(self.features))
        return bit(self.table, row)


def enumerate_rules():
    # Keep a single representation of each function, dropping redundant inputs.
    for arity in range(3):
        for features in combinations(range(K), arity):
            for table in range(1 << (1 << arity)):
                if all(any(bit(table, r) != bit(table, r ^ (1 << j))
                           for r in range(1 << arity)) for j in range(arity)):
                    yield Hypothesis(features, table)


HYPOTHESES = tuple(enumerate_rules())
OUTPUT = tuple(tuple(h.predict(x) for x in VALUES) for h in HYPOTHESES)
ALL = tuple(range(len(HYPOTHESES)))
PAIRS = tuple(i for i in ALL if len(HYPOTHESES[i].features) == 2)


@dataclass(frozen=True)
class World:
    target: int
    copies: tuple
    ordinary: tuple
    shifted: tuple

    def outcome(self, x):
        return OUTPUT[self.target][x]


def generate(rep):
    rng = random.Random(3100000+rep)
    target = rng.choice(PAIRS)
    causes = HYPOTHESES[target].features
    copies = tuple(rng.sample([i for i in range(K) if i not in causes], 2))
    ordinary, shifted = [], []
    for x in VALUES:
        matched = all(bit(x, i) == bit(x, j) for i, j in zip(causes, copies))
        (ordinary if matched else shifted).append(x)
    rng.shuffle(ordinary)
    return World(target, copies, tuple(ordinary), tuple(shifted))


def votes(ids, x):
    return sum(OUTPUT[i][x] for i in ids)


def update(ids, x, y):
    return tuple(i for i in ids if OUTPUT[i][x] == y)


def candidates(initial):
    # Only one-switch changes from a measured baseline are allowed.
    origins = {}
    for source in initial:
        for i in range(K):
            origins.setdefault(source ^ (1 << i), source)
    return {x: source for x, source in origins.items() if x not in initial}


def choose(pool, ids, rng, active):
    if active:
        differences = {x: abs(2*votes(ids, x)-len(ids)) for x in pool}
        best = min(differences.values())
        return rng.choice([x for x in pool if differences[x] == best])
    return rng.choice(list(pool))


@dataclass(frozen=True)
class Trial:
    source: int | None
    x: int
    y: int
    before: tuple
    after: tuple


def learn(policy, ordinary, outcome, seed):
    initial = ordinary[:INITIAL]
    pool = candidates(initial)
    if policy == 'random_mix':
        pool = {x: None for x in VALUES if x not in initial}
    rng = random.Random(seed)
    ids, trace = ALL, []
    for step in range(INITIAL+EXTRA):
        source = None
        if step < INITIAL or policy == 'passive':
            x = ordinary[step]
        else:
            x = choose(pool, ids, rng, policy == 'active')
            source = pool.pop(x)
        y = outcome(x)
        after = update(ids, x, y)
        if not after:
            raise ValueError('Observation outside the hypothesis family')
        trace.append(Trial(source, x, y, ids, after))
        ids = after
    return trace


def prepare(rep):
    world = generate(rep)
    traces = {}
    for m in POLICIES:
        count = INITIAL+EXTRA if m == 'passive' else INITIAL
        traces[m] = learn(m, world.ordinary[:count], world.outcome, 3200000+rep)
    banks = {m: trace[-1].after for m, trace in traces.items()}
    banks['initial'] = traces['active'][INITIAL-1].after
    banks['oracle'] = (world.target,)
    return world, traces, banks


def probabilities(ids):
    return tuple(votes(ids, x)/len(ids) for x in VALUES)


def masks(probs):
    # Each marked path admits exactly one carrier. A tied vote picks A.
    return tuple(2 if p > .5 else 1 for p in probs)+(3,)


def boards(rep, world):
    rng = random.Random(3300000+rep)
    seen = set()
    for case in range(MAPS):
        while True:
            b = rules.board(rng)
            shape = tuple(dict(b.marks))
            if shape not in seen:
                seen.add(shape)
                break
        shared = set(rng.sample(shape, 4))
        for group, pool in [('matched', world.ordinary), ('shifted', world.shifted)]:
            values = iter(rng.sample(pool, len(shape)-len(shared)))
            marks = tuple((link, COMMON if link in shared else next(values)) for link in shape)
            yield case, group, replace(b, marks=marks)


def deliver(b, predicted, physical):
    state, plan, actions = b.start, (), []
    links = dict(rules.layout(b, predicted).links)
    failures = 0
    while len(actions) < STEPS and state[2] != INSTALLED:
        if not plan:
            view = Layout(b.depot, b.goal, b.start, tuple(links.items()))
            plan = Search(view, Library(), 'unlimited').plan(state, STEPS-len(actions))
            if not plan:
                break
        action, plan = plan[0], plan[1:]
        nxt = physical.predict(state, action)
        actions.append(action_name(action)+('!' if nxt is None else ''))
        if nxt is None:
            # The failed path admits only the other carrier. Keep the learned
            # hypotheses fixed and correct only the link actually tried.
            actor, dest = action
            links[edge(state[actor], dest)] = 1 << (1-actor)
            failures += 1
            plan = ()
        else:
            state = nxt
    return int(state[2] == INSTALLED), failures, ' '.join(actions)


def run(rep):
    world, traces, banks = prepare(rep)
    target = HYPOTHESES[world.target]
    history, scores, tasks = [], [], []
    for m, trace in traces.items():
        for step, t in enumerate(trace, 1):
            history.append(dict(rep=rep, mode=m, step=step,
                                baseline=pattern(t.source) if t.source is not None else '',
                                profile=pattern(t.x), carrier='AB'[t.y], before=len(t.before),
                                votes_b=votes(t.before, t.x), after=len(t.after)))
    # Use the same untouched profiles for all methods, excluding every probe
    # from every policy. Test maps separately sample the entire regime.
    queried = {t.x for trace in traces.values() for t in trace}
    unseen = [x for x in world.shifted if x not in queried]
    learned = {}
    for m, ids in banks.items():
        probs = probabilities(ids)
        learned[m] = masks(probs)
        same = {HYPOTHESES[i].features for i in ids} == {target.features}

        def error(pool):
            return round(sum((probs[x]-world.outcome(x))**2 for x in pool)/len(pool), 8)

        scores.append(dict(rep=rep, mode=m, target=world.target,
                           causes='+'.join(FEATURES[i] for i in target.features),
                           copies='+'.join(FEATURES[i] for i in world.copies),
                           candidates=len(ids), causes_found=int(same), exact=int(len(ids) == 1),
                           matched_mse=error(world.ordinary), shifted_mse=error(world.shifted),
                           unseen_n=len(unseen), unseen_mse=error(unseen)))
    for case, group, b in boards(rep, world):
        physical = Model(rules.layout(b, learned['oracle']))
        for m in MODES:
            ok, failures, actions = deliver(b, learned[m], physical)
            tasks.append(dict(rep=rep, case=case, group=group, mode=m, success=ok,
                              failures=failures, actions=actions))
    return history, scores, tasks


def comparisons(scores, tasks, runs):
    draws = np.random.default_rng(3100).integers(runs, size=(10000, runs))
    metrics = [(scores, k, 'rules') for k in ('exact', 'causes_found', 'unseen_mse')]
    metrics += [([t for t in tasks if t['group'] == g], 'success', g)
                for g in ('matched', 'shifted')]
    for rows, metric, group in metrics:
        values = {m: np.array([r[metric] for r in rows if r['mode'] == m]) for m in MODES}
        for m in MODES[1:]:
            diff = values['active']-values[m]
            means = diff.reshape(runs, -1).mean(axis=1)
            lo, hi = np.quantile(means[draws].mean(axis=1), (.025, .975))
            yield dict(left='active', right=m, group=group, metric=metric,
                       difference=round(means.mean(), 7), low95=round(lo, 7), high95=round(hi, 7),
                       greater=int(sum(diff > 0)), equal=int(sum(diff == 0)), less=int(sum(diff < 0)))


def check_budgets(start=PILOT+RUNS, runs=CHECKS):
    """Independent rule checks without route planning, from zero to five extra trials."""
    counts = {m: [0]*(EXTRA+1) for m in POLICIES}
    for rep in range(start, start+runs):
        _, traces, _ = prepare(rep)
        for m, trace in traces.items():
            for j, t in enumerate(trace[INITIAL-1:]):
                counts[m][j] += int(len(t.after) == 1)
    return [dict(mode=m, first_rep=start, sets=runs, extra=j, exact=count)
            for m, data in counts.items() for j, count in enumerate(data)]


def benchmark(start=PILOT, runs=RUNS, write=True):
    history, scores, tasks = [], [], []
    for rep in range(start, start+runs):
        h, s, t = run(rep)
        history.extend(h)
        scores.extend(s)
        tasks.extend(t)
    pairs = list(comparisons(scores, tasks, runs))
    if write:
        for name, rows in [('causes_learning', history), ('causes', scores),
                           ('causes_tasks', tasks), ('causes_pairs', pairs),
                           ('causes_check', check_budgets())]:
            with open(ROOT/(name+'.csv'), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
    for m in MODES:
        data = [r for r in scores if r['mode'] == m]
        print(m, 'causes, exact', *(sum(r[k] for r in data) for k in ('causes_found', 'exact')),
              'mse', *(round(np.mean([r[k] for r in data]), 5)
                       for k in ('matched_mse', 'shifted_mse', 'unseen_mse')),
              'deliveries', *(sum(r['success'] for r in tasks if r['mode'] == m and r['group'] == g)
                              for g in ('matched', 'shifted')))
    return history, scores, tasks, pairs


SIZE = (1140, 754)
NAMES = dict(active='Targeted flip', random_flip='Random flip', passive='Observation only',
             random_mix='Random settings')
LIMIT = INITIAL+EXTRA
HARD_REP = 341


def panel(screen, traces, rep, mode, step, paused):
    screen.fill(BG)
    trial = traces[mode][step-1]
    ids = trial.after
    src = trial.source
    changed = (src ^ trial.x).bit_length()-1 if src is not None else None
    before = len(trial.before)
    b_votes = votes(trial.before, trial.x)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, w, h, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, w, h), border_radius=radius)

    def meter(x, y, w, frac, color):
        box(x, y, w, 9, BG, 4)
        if frac:
            box(x, y, max(2, round(w*frac)), 9, color, 4)

    label(26, 19, 'NEUROCATCH    /    31', MINT, 21)
    label(26, 45, 'Cause or coincidence?', INK, 35)
    label(401, 19, f'SET   {rep-PILOT+1:03d}' if rep < PILOT+RUNS else f'EXTRA CHECK   {rep}', MUTED, 19)
    label(401, 46, NAMES[mode], GOLD, 28)
    label(715, 19, 'EVIDENCE', MUTED, 19)
    label(715, 46, f'Trial   {step:02d} / {LIMIT}', INK, 27)
    label(918, 19, 'STATUS', MUTED, 19)
    status = 'Rule identified' if len(ids) == 1 else 'Unresolved' if step == LIMIT else (
        'Paused' if paused else 'Testing')
    label(918, 46, status, PINK if status == 'Unresolved' else MINT, 26)

    box(25, 99, 676, 388)
    title = 'ONE FEATURE CHANGED' if src is not None else (
        'SHARED OBSERVATION' if step <= INITIAL else 'NEW OBSERVATION' if mode == 'passive'
        else 'RANDOM COMBINATION')
    label(46, 122, title, INK, 21)
    label(523, 122, '1 = ON     0 = OFF', MUTED, 18)
    for i, name in enumerate(FEATURES):
        x = 180+73*i
        label(x, 176, name, GOLD if changed == i else MUTED, 20, True)
    label(638, 176, 'Passes', MUTED, 20, True)
    source_y = next((t.y for t in traces[mode][:INITIAL] if t.x == src), None)
    for row, (x, y) in enumerate(((src, source_y), (trial.x, trial.y))):
        cy = 219+66*row
        label(47, cy-8, 'Baseline' if not row else 'Observed', MUTED if not row else INK, 21)
        for i in range(K):
            cx = 180+73*i
            on = x is not None and bit(x, i)
            box(cx-29, cy-23, 58, 46, (44, 83, 87) if on else BG, 7)
            if i == changed:
                pg.draw.rect(screen, GOLD, (cx-29, cy-23, 58, 46), 2, border_radius=7)
            label(cx, cy+1, '-' if x is None else bit(x, i), MINT if on else MUTED, 26, True)
        label(638, cy, '-' if y is None else 'AB'[y],
              MUTED if y is None else (MINT, BLUE)[y], 32, True)
    pg.draw.line(screen, (57, 74, 97), (46, 338), (680, 338))
    label(46, 359, 'PREDICTIONS BEFORE THE TRIAL', MUTED, 18)
    label(47, 390, f'A    {before-b_votes}', MINT, 25)
    label(225, 390, f'B    {b_votes}', BLUE, 25)
    box(47, 427, 277, 12, BLUE, 5)
    if before != b_votes:
        box(47, 427, round(277*(before-b_votes)/before), 12, MINT, 5)
    label(376, 359, 'RULES STILL POSSIBLE', MUTED, 18)
    label(376, 390, f'{before}   to   {len(ids)}', INK, 27)
    label(376, 427, f'{before-len(ids)} ruled out by this result', GOLD, 20)

    box(716, 99, 399, 388)
    label(738, 122, 'FEATURES IN REMAINING RULES', INK, 20)
    for i, name in enumerate(FEATURES):
        n = sum(i in HYPOTHESES[h].features for h in ids)
        y = 171+37*i
        label(738, y, name, INK if n else MUTED, 21)
        meter(824, y+3, 171, n/len(ids), MINT if n == len(ids) else GOLD)
        label(1015, y, f'{n} / {len(ids)}', MINT if n == len(ids) else MUTED, 20)
    pg.draw.line(screen, (57, 74, 97), (737, 397), (1094, 397))
    if len(ids) == 1:
        h = HYPOTHESES[ids[0]]
        label(738, 413, '   +   '.join(FEATURES[i] for i in h.features), MINT, 24)
        table = '     '.join(f'{bit(j, 0)}{bit(j, 1)}  {"AB"[bit(h.table, j)]}' for j in range(4))
        label(738, 449, table, INK, 22)
    else:
        label(738, 415, 'More than one rule fits.', GOLD, 22)
        label(738, 449, 'Counts show how often each feature occurs.', MUTED, 18)

    box(25, 502, 1090, 155)
    label(46, 521, 'REMAINING RULES AFTER EACH TRIAL', INK, 19)
    label(801, 521, 'Extra trials start after the divider', MUTED, 18)
    modes = (mode, 'passive' if mode != 'passive' else 'active')
    for row, m in enumerate(modes):
        y = 569+46*row
        label(46, y-8, NAMES[m], GOLD if not row else MUTED, 21)
        for i, t in enumerate(traces[m]):
            x = 236+78*i
            n = len(t.after) if i < step else None
            box(x-31, y-18, 62, 36, (43, 62, 83) if n else BG, 6)
            label(x, y, n or '-', MINT if n == 1 else INK if n else MUTED, 22, True)
    pg.draw.line(screen, GOLD, (665, 551), (665, 635), 2)
    label(27, 681, 'LEFT / RIGHT   Set      M   Method      F   Targeted / observation      D   Demo      H   Hard case', INK, 21)
    label(27, 715, 'SPACE   Pause / play      N   Next trial      B   Previous trial      R   Replay      ESC   Close', MUTED, 20)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Testing causes')
    rep, mode, step, paused = PILOT, 'active', 1, False
    traces = prepare(rep)[1]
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
                paused = True
                step = min(LIMIT, step+1) if key == pg.K_n else max(1, step-1)
            if key == pg.K_r:
                step, paused = 1, False
            if key == pg.K_m:
                mode = POLICIES[(POLICIES.index(mode)+1) % len(POLICIES)]
            if key == pg.K_f:
                mode = 'passive' if mode == 'active' else 'active'
            if key in (pg.K_d, pg.K_h, pg.K_LEFT, pg.K_RIGHT):
                if key == pg.K_d:
                    rep, step, mode, paused = PILOT, INITIAL+2, 'active', True
                elif key == pg.K_h:
                    rep, step, mode, paused = HARD_REP, LIMIT, 'active', True
                else:
                    rep = PILOT+(rep-PILOT+(1 if key == pg.K_RIGHT else -1)) % RUNS
                traces = prepare(rep)[1]
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= 1200:
            step = min(LIMIT, step+1)
            last = now
        panel(screen, traces, rep, mode, step, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
