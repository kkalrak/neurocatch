"""Experiment 28. Learn simultaneous offers, task assignments and retries."""
import csv
from dataclasses import dataclass
from itertools import product

import numpy as np

from rendezvous import STATIONS, LEFT, RIGHT, ROOT, pg, watch, BG, MINT, INK, MUTED, GOLD, PINK, CARD, BLUE

PILOT, RUNS, TEST, ROUNDS = 32, 64, 128, 6
CANDIDATES, BATCH, EPOCHS = 24, 40, 24
CALIBRATE = 10
# Plan fields: station, agent on the left pad, agent acting first.
PLANS = np.array(list(product(range(4), range(2), range(2))))
SITE, LEFT_ID, FIRST = PLANS.T
AGENTS = np.arange(2)[None, :, None]
PAD = (AGENTS != LEFT_ID).astype(int)
LEAD = AGENTS == FIRST
DEST = np.array([LEFT, RIGHT])[PAD, SITE]
MODES = ('learned', 'silent', 'one_round', 'no_retry', 'no_model', 'no_history',
         'fixed_role', 'fixed_order', 'random', 'greedy', 'yield_if_safe', 'ranked', 'oracle')
FEATURES = ('margin', 'affordable', 'left', 'first', 'failed_site', 'repeat', 'adopt',
            'repeat_priority', 'adopt_priority', 'same_site', 'rejected', 'ability', 'intent',
            'unsuccessful', 'declined')


@dataclass
class Tasks:
    starts: np.ndarray
    energy: np.ndarray
    costs: np.ndarray
    priority: np.ndarray
    fault: np.ndarray
    key: np.ndarray

    def repeat(self, n):
        return Tasks(*(np.tile(a, (n,) + (1,)*(a.ndim-1)) for a in vars(self).values()))


def tasks(seed, count):
    rng = np.random.default_rng(seed)
    starts = rng.integers([0, 0], [11, 9], size=(count, 2, 2))
    energy = rng.integers(10, 18, (count, 2))
    distance = np.abs(starts[:, :, None, :] - DEST).sum(axis=3)
    role_cost = rng.integers(1, 8, (count, 2, 2))
    terrain = rng.integers(0, 6, (count, 2, 4))
    startup = rng.integers(2, 6, (count, 2, 1))
    costs = (distance + np.take_along_axis(role_cost, PAD, axis=2)
             + terrain[:, :, SITE] + LEAD*startup)
    return Tasks(starts, energy, costs, rng.integers(2, size=count), rng.random(count) < .5,
                 seed*10000 + np.arange(count, dtype=np.int64))


class Predictor:
    """Frequency estimates from a separate self-play sample, frozen for deployment."""
    def __init__(self):
        self.n = np.zeros(128)
        self.can = np.zeros(128)
        self.will = np.zeros(128)

    def record(self, bins, affordable, actions, active):
        keys = bins[active].ravel()
        self.n += np.bincount(keys, minlength=128)
        self.can += np.bincount(keys, affordable[active, ::-1].ravel(), minlength=128)
        chosen = actions[:, ::-1, None] == np.arange(len(PLANS))
        self.will += np.bincount(keys, chosen[active].ravel(), minlength=128)

    def estimates(self):
        return (self.can+1)/(self.n+2), (self.will+1)/(self.n+len(PLANS))


def context(priority, own, heard, failed):
    repeat = own == np.arange(len(PLANS))
    adopt = heard == np.arange(len(PLANS))
    same = (heard >= 0) & (heard//4 == SITE)
    # Public history only. A partner's present choice and battery are hidden.
    bins = (priority*64 + repeat*32 + adopt*16 + same*8 + failed*4 + PAD*2 + LEAD).astype(int)
    return bins, repeat, adopt, same


def scores(weights, margin, priority, failed, repeat, adopt, same, ability, intent, unsuccessful, declined):
    # Each row is an agent's private observation. No cross-agent reduction.
    features = (np.clip(margin/6, -1, 1), margin >= 0, 1-PAD, LEAD, failed, repeat, adopt,
                repeat*priority, adopt*priority, same, repeat & ~adopt, ability-.5, intent-1/16,
                unsuccessful, declined)
    return sum(weight[:, None, None]*feature for weight, feature in zip(weights.T, features))


def play(batch, weights, predictor, mode='learned', *, collect=None, trace=None, audit=False):
    n = len(batch.energy)
    idx = np.arange(n)
    weights = np.broadcast_to(weights, (n, len(FEATURES)))
    priority = (batch.priority[:, None, None] == AGENTS).astype(int)
    energy = batch.energy.copy()
    prior = np.full((n, 2, 1), -1)
    failed = np.zeros((n, 1, 16), dtype=bool)
    unsuccessful = np.zeros_like(failed)
    declined = np.zeros((n, 2, 16), dtype=bool)
    success = np.zeros(n, dtype=bool)
    blocked = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    turns = np.zeros(n, dtype=int)
    attempts = np.zeros(n, dtype=int)
    changes = np.zeros(n, dtype=int)
    accepts = np.zeros(n, dtype=int)
    final = np.full(n, -1)
    can_table, will_table = predictor.estimates()
    error = np.zeros((n, 4))
    if mode == 'random':
        random = np.stack([np.random.default_rng(key).integers(16, size=(ROUNDS, 2))
                           for key in batch.key])
    for turn in range(1, ROUNDS+1):
        if not active.any():
            break
        turns[active] = turn
        margin = energy[:, :, None] - batch.costs
        heard = np.full_like(prior, -1) if mode == 'silent' else prior[:, ::-1]
        bins, repeat, adopt, same = context(priority, prior, heard, failed)
        ability, intent = can_table[bins], will_table[bins]
        intent /= intent.sum(axis=2, keepdims=True)
        if mode in ('no_model', 'silent'):
            ability, intent = np.full_like(ability, .5), np.full_like(intent, 1/16)
        value = scores(weights, margin, priority, failed, repeat, adopt, same, ability, intent,
                       unsuccessful, declined)
        if mode == 'fixed_role':
            value[:, :, LEFT_ID != 0] = -np.inf
        if mode == 'fixed_order':
            value[:, :, FIRST != 0] = -np.inf
        if mode in ('greedy', 'yield_if_safe', 'ranked'):
            value = margin - 100*failed
            if mode == 'yield_if_safe':
                value += 100*(adopt & (priority == 0) & (margin >= 0) & ~failed)
            if mode == 'ranked':
                # The proposer holds each affordable bid for two turns.
                value -= 100*unsuccessful
                if turn % 2 == 0:
                    value += 100*((priority == 1) & repeat & ~failed)
                    value += 100*((priority == 0) & adopt & (margin >= 0) & ~failed)
                else:
                    value -= 100*declined
        if mode == 'oracle':
            value = np.broadcast_to((margin.min(axis=1)-100*failed[:, 0])[:, None], value.shape)
        offers = random[:, turn-1] if mode == 'random' else value.argmax(axis=2)
        if collect is not None:
            collect.record(bins, margin >= 0, offers, active)
        if audit:
            target = offers[:, ::-1, None] == np.arange(16)
            truth = margin[:, ::-1] >= 0
            for j, (prediction, actual) in enumerate(((ability, truth), (intent, target),
                                                      (np.full_like(ability, predictor.can.sum()/max(1, predictor.n.sum())), truth),
                                                      (1/16, target))):
                error[active, j] += ((prediction-actual)**2).mean(axis=(1, 2))[active]
        agreed = active & (offers[:, 0] == offers[:, 1])
        plan = offers[:, 0]
        viable = (margin[idx, :, plan] >= 0).all(axis=1)
        outage = agreed & batch.fault & (attempts == 0)
        good = agreed & viable & ~outage & ~failed[idx, 0, plan]
        bad = agreed & ~good
        if trace is not None:
            trace.append((offers[0].copy(), energy[0].copy(), ability[0].copy(), intent[0].copy(),
                          'Charged' if good[0] else 'Outage' if outage[0] else
                          'Site closed' if failed[0, 0, plan[0]] and agreed[0] else
                          'Insufficient energy' if bad[0] else 'Different offers'))
        attempts += agreed
        changes += active & (prior[:, 0, 0] >= 0) & (offers != prior[:, :, 0]).any(axis=1)
        accepts += agreed & (prior[:, 0, 0] != prior[:, 1, 0]) & (
            adopt & (offers[:, :, None] == np.arange(16))).any(axis=(1, 2))
        final[good] = plan[good]
        energy[good] -= batch.costs[idx[good], :, plan[good]]
        energy[bad] -= 1
        failed[:, 0] |= outage[:, None] & (SITE == SITE[plan, None])
        if mode != 'no_history':
            unsuccessful[:, 0] |= bad[:, None] & (np.arange(16) == plan[:, None])
            declined |= repeat & (offers[:, ::-1, None] != prior) & (mode != 'silent')
        blocked |= outage
        success |= good
        prior = offers[..., None]
        active &= ~good
        if mode == 'no_retry':
            active &= ~bad
        if mode == 'one_round':
            break
    reward = success * (1 + .01*energy.sum(axis=1))
    return dict(reward=reward, success=success, turns=turns, attempts=attempts,
                blocked=blocked, changes=changes, accepts=accepts, plan=final,
                reserve=energy.sum(axis=1), errors=error / turns[:, None])


def train(rep):
    rng = np.random.default_rng(2820000 + rep)
    avg = np.zeros(len(FEATURES))
    sd = np.ones_like(avg)
    model = Predictor()
    validation = tasks(2860000+rep, 128)
    best_score = -1
    history = []
    for epoch in range(EPOCHS):
        if epoch == CALIBRATE:
            play(tasks(2830000+rep, 512), avg, model, collect=model)
        candidates = rng.normal(avg, sd, (CANDIDATES, len(avg)))
        candidates[0] = avg
        scenarios = tasks(2840000 + rep*EPOCHS + epoch, BATCH)
        result = play(scenarios.repeat(CANDIDATES), np.repeat(candidates, BATCH, axis=0), model)
        rewards = result['reward'].reshape(CANDIDATES, BATCH).mean(axis=1)
        elite = candidates[rewards.argsort()[-6:]]
        avg = .25*avg + .75*elite.mean(axis=0)
        sd = np.maximum(.12, .25*sd + .75*elite.std(axis=0))
        score = float(play(validation, avg, model)['reward'].mean()) if epoch >= CALIBRATE else -1
        if score > best_score:
            best_score, checkpoint = score, avg.copy()
        history.append(dict(rep=rep, epoch=epoch+1, mean_reward=float(rewards.mean()), validation=score,
                            **dict(zip(FEATURES, avg))))
    return checkpoint, model, history


def evaluate(rep, weights, predictor, batch, mode):
    result = play(batch, weights, predictor, mode, audit=mode=='learned')
    for i in range(len(batch.energy)):
        required = batch.costs[i] + int(batch.fault[i])
        feasible = (required <= batch.energy[i, :, None]).all(axis=0).any()
        row = dict(rep=rep, case=i, mode=mode, outage=int(batch.fault[i]), feasible=int(feasible))
        row.update({k: int(result[k][i]) for k in ('success', 'turns', 'attempts', 'blocked',
                                                    'changes', 'accepts', 'plan', 'reserve')})
        for key, v in zip(('ability_mse', 'intent_mse', 'base_ability', 'base_intent'), result['errors'][i]):
            row[key] = float(v) if mode == 'learned' else ''
        yield row


def comparisons(rows):
    samples = np.random.default_rng(2800).integers(RUNS, size=(10000, RUNS))
    for condition in ('all', 'outage', 'normal'):
        values = {m: [[] for _ in range(RUNS)] for m in MODES}
        for r in rows:
            if condition == 'all' or r['outage'] == (condition == 'outage'):
                values[r['mode']][r['rep']-PILOT].append(r['success'])
        rates = {m: np.array([np.mean(batch) for batch in values[m]]) for m in MODES}
        for m in MODES[1:]:
            diff = 100*(rates['learned']-rates[m])
            lo, hi = np.quantile(diff[samples].mean(axis=1), [.025, .975])
            yield dict(condition=condition, left='learned', right=m,
                       difference_pp=round(float(diff.mean()), 4), low95=round(float(lo), 4),
                       high95=round(float(hi), 4), wins=int(sum(diff>0)),
                       ties=int(sum(diff==0)), losses=int(sum(diff<0)))


def benchmark():
    history, rows = [], []
    for rep in range(PILOT, PILOT+RUNS):
        weights, model, log = train(rep)
        history.extend(log)
        batch = tasks(2850000 + rep, TEST)
        for mode in MODES:
            rows.extend(evaluate(rep, weights, model, batch, mode))
    for name, records in [('bargain', rows), ('bargain_learning', history),
                          ('bargain_pairs', list(comparisons(rows)))]:
        with open(ROOT / (name+'.csv'), 'w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    for mode in MODES:
        print(mode, sum(r['success'] for r in rows if r['mode'] == mode), '/', RUNS*TEST)


SIZE = (1152, 763)
NAMES = ('Dock', 'Hill', 'Lake', 'Cave')
TITLES = ('Learned offers', 'Partner muted', 'One round', 'Stop on failure', 'No predictions',
          'No rejection history', 'A always left', 'A always first', 'Random bids', 'Lowest cost',
          'Yield if affordable', 'Ranked proposals', 'Full information')


def case_at(batch, case):
    return Tasks(*(a[case:case+1] for a in vars(batch).values()))


def plan_text(plan):
    site, left, first = PLANS[plan]
    return f'{NAMES[site]}   /   {"AB"[left]} left   /   {"AB"[first]} first'


def execution(task, energy, plan):
    """Expand the successful plan's distance and pad costs into replay frames."""
    positions = task.starts[0].copy()
    target = DEST[0, :, plan, :]
    balance = energy.copy()
    fees = task.costs[0, :, plan] - np.abs(positions-target).sum(axis=1)
    while np.any(positions != target):
        for i in range(2):
            for axis in range(2):
                delta = target[i, axis]-positions[i, axis]
                if delta:
                    positions[i, axis] += np.sign(delta)
                    balance[i] -= 1
                    break
        yield positions.copy(), balance.copy(), 'In transit'
    for i in (FIRST[plan], 1-FIRST[plan]):
        balance[i] -= fees[i]
        yield positions.copy(), balance.copy(), f'{"AB"[i]} activates'


class Replay:
    def __init__(self, batch, case, weights, model, mode):
        self.task = case_at(batch, case)
        self.mode = mode
        self.trace = []
        self.result = play(self.task, weights, model, mode, trace=self.trace)
        self.frames = []
        if self.result['success'][0]:
            offers, energy = self.trace[-1][:2]
            self.frames = list(execution(self.task, energy, offers[0]))
        self.index = 0

    @property
    def turn(self):
        return min(self.index, len(self.trace)-1)

    def done(self):
        return self.index+1 >= len(self.trace)+len(self.frames)

    def step(self):
        if not self.done():
            self.index += 1

    def current(self):
        if self.index >= len(self.trace):
            return self.frames[self.index-len(self.trace)]
        _, energy, _, _, event = self.trace[self.index]
        if event == 'Charged':
            event = 'Plan approved'
        return self.task.starts[0], energy, event


def panel(screen, replay, rep, case, paused):
    screen.fill(BG)
    task = replay.task
    offers, _, ability, intent, result = replay.trace[replay.turn]
    positions, energy, event = replay.current()
    colors = (MINT, BLUE)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    def center(pos):
        return 49+47*int(pos[0]), 128+47*int(pos[1])

    label(27, 19, 'NEUROCATCH    /    28', MINT, 21)
    label(27, 45, 'Joint planning', INK, 37)
    label(349, 19, f'TEAM   {rep-PILOT+1:02d}   /   TASK   {case+1:03d}', MUTED, 20)
    label(349, 47, TITLES[MODES.index(replay.mode)], GOLD, 28)
    label(724, 19, f'ROUND   {replay.turn+1} / {ROUNDS}', MUTED, 20)
    label(724, 47, event, PINK if event in ('Outage', 'Site closed', 'Insufficient energy') else INK, 26)
    state = ('CHARGED' if replay.result['success'][0] else 'FAILED') if replay.done() else (
        'PAUSED' if paused else 'LIVE')
    label(1013, 44, state, PINK if state == 'FAILED' else MINT, 22)

    for x in range(11):
        for y in range(9):
            cx, cy = center((x, y))
            box(cx-22, cy-22, 44, 44, (33, 47, 68), 6)
    closed = {SITE[row[0][0]] for row in replay.trace[:replay.turn+1] if row[-1] == 'Outage'}
    for j, station in enumerate(STATIONS):
        x, y = center(station)
        color = PINK if j in closed else GOLD if j in SITE[offers] else MUTED
        box(x-22, y-22, 44, 44, (99, 50, 69) if j in closed else CARD, 6)
        label(x, y, NAMES[j], color, 18, True)
        for k, pad in enumerate((LEFT[j], RIGHT[j])):
            px, py = center(pad)
            pg.draw.rect(screen, color, (px-20, py-20, 40, 40), 2, border_radius=5)
            label(px, py, 'LR'[k], MUTED, 17, True)

    for i, offer in enumerate(offers):
        color = colors[i]
        x, y = center(task.starts[0, i])
        dx, dy = center(DEST[0, i, offer])
        offset = 6 if i else -6
        pg.draw.lines(screen, color, False, [(x, y+offset), (dx, y+offset), (dx, dy)], 3)
        pg.draw.circle(screen, color, (dx, dy), 8, 2)
        ax, ay = center(positions[i])
        if np.array_equal(positions[0], positions[1]):
            ax += 12 if i else -12
        pg.draw.circle(screen, color, (ax, ay), 14)
        label(ax, ay, 'AB'[i], BG, 22, True)

    for i, offer in enumerate(offers):
        x = 565 + i*287
        color = colors[i]
        box(x, 106, 273, 259)
        label(x+18, 124, 'AGENT  ' + 'AB'[i], color, 22)
        label(x+18, 155, NAMES[SITE[offer]], INK, 33)
        label(x+18, 192, ('Left pad' if LEFT_ID[offer] == i else 'Right pad') +
              ('    /    First' if FIRST[offer] == i else '    /    Second'), INK, 21)
        label(x+18, 224, f'Energy  {energy[i]}      Plan cost  {task.costs[0, i, offer]}', MUTED, 20)
        pg.draw.line(screen, (56, 70, 92), (x+18, 251), (x+250, 251))
        label(x+18, 267, 'Estimate for partner', MUTED, 20)
        for j, (name, value) in enumerate([('Can afford', ability[i, offer]), ('Will propose', intent[i, offer])]):
            label(x+18, 294+j*26, name, INK, 20)
            display = 'off' if replay.mode in ('silent', 'no_model') else f'{value:.0%}'
            label(x+194, 294+j*26, display, color, 21)

    box(565, 380, 560, 293)
    label(583, 398, 'PROPOSALS', INK, 21)
    label(583, 428, 'A', MINT, 19)
    label(775, 428, 'B', BLUE, 19)
    label(969, 428, 'RESULT', MUTED, 19)
    for k, row in enumerate(replay.trace[:replay.turn+1]):
        y = 459 + k*34
        for i, offer in enumerate(row[0]):
            label(583+192*i, y, plan_text(offer), colors[i], 17)
        outcome = row[-1]
        if outcome == 'Charged' and not replay.done():
            outcome = 'Approved'
        label(969, y, outcome, GOLD if outcome == 'Different offers' else
              MINT if outcome in ('Charged', 'Approved') else PINK, 17)

    box(27, 544, 513, 129)
    label(46, 561, 'PLAN KEY', MUTED, 19)
    label(46, 587, 'Station    /    Left pad operator    /    First to act', INK, 21)
    label(46, 618, 'Lines show proposed paths. Movement starts after', MUTED, 19)
    label(46, 640, 'both proposals match and the station accepts.', MUTED, 19)
    label(27, 713, 'LEFT / RIGHT   Task       M   Mode       G   Team       R   Replay       SPACE   Pause       N   Step       ESC   Close', INK, 22)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Joint planning')
    rep, case, mode = PILOT, 0, 0
    weights, predictor, _ = train(rep)
    batch = tasks(2850000+rep, TEST)
    replay = Replay(batch, case, weights, predictor, MODES[mode])
    paused = False
    last = pg.time.get_ticks()
    while True:
        single = False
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
            if key == pg.K_n:
                paused = single = True
            if key in (pg.K_m, pg.K_g, pg.K_r, pg.K_LEFT, pg.K_RIGHT):
                if key == pg.K_m:
                    mode = (mode+1) % len(MODES)
                if key == pg.K_g:
                    rep = PILOT + (rep-PILOT+1) % RUNS
                    weights, predictor, _ = train(rep)
                    batch = tasks(2850000+rep, TEST)
                if key in (pg.K_LEFT, pg.K_RIGHT):
                    case = (case+(1 if key == pg.K_RIGHT else -1)) % TEST
                replay = Replay(batch, case, weights, predictor, MODES[mode])
                last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if single or (not paused and now-last >= (1200 if replay.index < len(replay.trace) else 420)):
            replay.step()
            last = now
        panel(screen, replay, rep, case, paused)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
