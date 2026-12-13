"""Experiment 27. Act on learned messages in a two-agent charging mission."""
import csv
import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import grammar as language
from goals import routes
from signals import ROOT, pg, watch, BG, MINT, GOLD, INK, MUTED, PINK, CARD, PALETTE

STATIONS = ((2, 1), (8, 1), (2, 7), (8, 7))
LEFT = tuple((x-1, y) for x, y in STATIONS)
RIGHT = tuple((x+1, y) for x, y in STATIONS)
RISKS = tuple((x, y+1 if y == 1 else y-1) for x, y in RIGHT)
RELAY = (5, 4)
STARTS = ((0, 4), (10, 4))
BUDGET, LIMIT, REFILL = 18, 16, 24
READY, LOW, BUSY, OFFLINE = range(4)
SCAN, MOVE, WAIT, CHARGE = range(4)
MODES = ('learned', 'unchecked', 'silent', 'shuffled', 'plain', 'foreign', 'translated',
         'noise', 'echo', 'repeat', 'stale', 'stale_unchecked', 'oracle', 'solo')
TITLES = ('Local inspection', 'No inspection', 'Radio off', 'Shuffled requests',
          'No connection penalty', 'Foreign listener', '32-example translation',
          'Radio noise', 'Echo and retry', 'Always repeat', 'Stale report',
          'Stale, no inspection', 'Exact request', 'Operator alone')


@dataclass(frozen=True)
class Protocol:
    rep: int
    test: tuple
    code: language.Code
    foreign: language.Code
    plain: language.Code
    translator: language.Translation


def protocols(reps):
    for rep, ids, test, gens, b, _, _, plain, _ in language.simulate(reps):
        a = gens[-1]
        table = language.align(a.send[ids[:32]], b.send[ids[:32]])
        yield Protocol(rep, tuple(map(int, test)), a, b, plain[-1], table)


def state(index):
    return tuple(map(int, language.STATES[index]))


@dataclass(frozen=True)
class Request:
    report: int
    sent: tuple
    heard: tuple
    plan: tuple | None
    delay: int = 0
    corrupted: bool = False


def transmit(protocol, case, mode):
    index = protocol.test[case]
    if mode == 'silent':
        return Request(index, (), (), None)
    if mode == 'oracle':
        return Request(index, (), (), state(index))
    rng = random.Random(27000000 + 16*protocol.rep + case)
    if mode in ('stale', 'stale_unchecked'):
        # Outdated action or status. The scout knows the correct destination.
        fields = list(state(index))
        field = 1 + case % 2
        fields[field] = (fields[field] + rng.randrange(1, 4)) % 4
        index = int(np.array(fields) @ language.POWERS)
    source = protocol.plain if mode == 'plain' else protocol.code
    listener = protocol.foreign if mode in ('foreign', 'translated') else source
    sent = tuple(map(int, source.send[index]))
    heard = sent
    delay = 0
    corrupted = False
    if mode == 'shuffled':
        # Permute all sixteen messages without fixed points, not their tokens.
        shift = random.Random(27100000 + protocol.rep).randrange(1, 16)
        heard = tuple(map(int, source.send[protocol.test[(case + shift) % 16]]))
    if mode in ('noise', 'echo', 'repeat'):
        if rng.random() < .5:
            corrupted = True
            slot = rng.randrange(3)
            altered = list(sent)
            altered[slot] = (altered[slot] + rng.randrange(1, 4)) % 4
            heard = tuple(altered)
        if mode == 'repeat' or (mode == 'echo' and heard != sent):
            heard, delay = sent, 2
    if mode == 'translated':
        heard = tuple(map(int, protocol.translator.apply(np.array(sent))))
    return Request(index, sent, heard, tuple(map(int, listener.decode(np.array(heard)))),
                   delay, corrupted)


@lru_cache(maxsize=128)
def terrain(seed):
    # Keep the central corridor and all station approaches connected.
    rng = random.Random(seed)
    rocks = rng.sample([(x, y) for x in (2, 4, 6, 8) for y in (0, 2, 3, 5, 6, 8)], 7)
    return frozenset((x, y) for x in range(11) for y in range(9) if (x, y) not in rocks)


@lru_cache(maxsize=4096)
def paths(seed, pos, avoid=None):
    cells = terrain(seed)
    if avoid is not None and avoid != pos:
        cells = cells - {avoid}
    return routes(pos, cells)


class Operator:
    """Private controller. Only inspection at the current pad reveals its contents."""
    def __init__(self, seed, request, inspect):
        self.seed, self.inspect = seed, inspect
        self.pos = STARTS[1]
        self.delay = request.delay
        self.excluded = set()
        self.plan = request.plan or self.next_station()
        self.inspected = self.relay = self.latched = False
        self.progress = self.checks = self.replans = 0
        self.activity = 'Plan received' if request.plan else 'Search nearest'

    def next_station(self):
        options = [k for k in range(4) if k not in self.excluded]
        distances = paths(self.seed, self.pos)
        place = min(options, key=lambda i: len(distances[RIGHT[i]]))
        return place, SCAN, READY

    def verify(self, local):
        self.checks += 1
        if local is None:
            self.excluded.add(self.plan[0])
            self.plan = self.next_station()
            self.replans += 1
            self.activity = 'Empty site / reroute'
        else:
            self.inspected = True
            revised = (self.plan[0], *local)
            self.replans += int(self.plan != revised)
            self.activity = 'Plan corrected' if self.plan != revised else 'Plan confirmed'
            self.plan = revised

    def act(self, tick, inspect_pad):
        place, action, status = self.plan
        if self.delay:
            self.delay -= 1
            self.activity = 'Wait for retry'
        elif self.latched:
            self.activity = 'Hold switch'
        elif status == OFFLINE and not self.relay:
            self.activity = 'Visit relay'
            self.pos = paths(self.seed, self.pos)[RELAY][0]
            self.relay = self.pos == RELAY
        elif self.pos != RIGHT[place]:
            avoid = RISKS[place] if status == LOW else None
            self.pos = paths(self.seed, self.pos, avoid)[RIGHT[place]][0]
            self.relay |= self.pos == RELAY
            self.activity = 'Avoid drain' if avoid else 'Move to pad'
        elif self.inspect and not self.inspected:
            self.verify(inspect_pad(self.pos))
        elif status == BUSY and tick < 11:
            self.activity = 'Wait for opening'
        else:
            self.progress += 1
            self.activity = language.WORDS[1][action]
            if action == MOVE:
                self.pos = STATIONS[place]
            self.latched = self.progress >= (2, 1, 3, 1)[action]
            if action == CHARGE:
                return 2
        return 0


class Mission:
    def __init__(self, protocol, case, mode, *, decision=None):
        self.rep, self.case, self.mode = protocol.rep, case, mode
        self.seed = 27200000 + protocol.rep*16 + case
        self.limit = LIMIT if decision is None else CHOICE_LIMIT
        self.index = protocol.test[case] if decision is None else decision.authorized
        self.truth = state(self.index)
        self.request = transmit(protocol, case, mode) if decision is None else decision.request
        self.operator = Operator(self.seed, self.request, mode not in ('unchecked', 'stale_unchecked', 'oracle'))
        self.scout = None if mode == 'solo' else STARTS[0]
        self.energy = [BUDGET if self.scout else 0, BUDGET]
        self.tick = self.hits = 0
        self.success = False
        self.trails = [[self.scout] if self.scout else [], [self.operator.pos]]

    def inspect_pad(self, position):
        if position != self.operator.pos or position not in RIGHT:
            raise ValueError('Inspection requires standing on the pad')
        return self.truth[1:] if position == RIGHT[self.truth[0]] else None

    def done(self):
        return (self.success or self.tick >= self.limit or not self.energy[1]
                or (self.scout is not None and not self.energy[0]))

    def step(self):
        if self.done():
            return
        self.tick += 1
        place, action, status = self.truth
        op = self.operator
        if self.scout is not None:
            if self.scout != LEFT[place]:
                self.scout = paths(self.seed, self.scout)[LEFT[place]][0]
            self.energy[0] -= 1
            self.trails[0].append(self.scout)
        before = op.pos
        extra = op.act(self.tick, self.inspect_pad)
        if status == LOW and op.pos == RISKS[place] and before != op.pos:
            self.hits += 1
            extra += 6
        self.energy[1] = max(0, self.energy[1]-1-extra)
        self.trails[1].append(op.pos)
        operational = (status != OFFLINE or op.relay) and (status != BUSY or self.tick >= 11)
        required = STATIONS[place] if action == MOVE else RIGHT[place]
        if (op.latched and op.pos == required and op.plan[1] == action
                and self.scout == LEFT[place] and operational and all(self.energy)):
            self.success = True
            self.energy = [e + REFILL for e in self.energy]

    def finish(self):
        while not self.done():
            self.step()
        return self

    def row(self):
        op, req = self.operator, self.request
        return dict(rep=self.rep, case=self.case, seed=self.seed, mode=self.mode,
                    situation=self.index, report=req.report, sent=language.text_of(req.sent),
                    heard=language.text_of(req.heard), corrupted=int(req.corrupted), retry=int(req.delay > 0),
                    decoded=int(np.array(req.plan) @ language.POWERS) if req.plan else -1,
                    initial_match=int(req.plan == self.truth), checks=op.checks, replans=op.replans,
                    hazards=self.hits, relay=int(op.relay), ticks=self.tick,
                    scout_energy=self.energy[0], operator_energy=self.energy[1], success=int(self.success))


CHOICE_LIMIT = 12
CHOICES = ('first', 'reply', 'shuffled_reply', 'exact_reply', 'exact_both')
CHOICE_TITLES = ('First offer', 'Learned reply', 'Shuffled reply', 'Exact option ID', 'Exact both ways')


@dataclass(frozen=True)
class Decision:
    offers: tuple
    chosen: int
    reply: tuple
    accepted: int
    request: Request

    @property
    def authorized(self):
        return self.offers[self.accepted]


def estimate(seed, plan):
    """Roll out the decoded plan, assuming it is true. No real sensors here."""
    tentative = Operator(seed, Request(-1, (), (), plan), True)
    for tick in range(1, LIMIT+1):
        tentative.act(tick, lambda pos: plan[1:])
        if tentative.latched:
            return max(tick, len(paths(seed, STARTS[0])[LEFT[plan[0]]]))
    return LIMIT+1


def negotiate(protocol, case, mode):
    # The scout offers two distinct locations. The only returned information
    # in the learned condition is a fresh encoding of the operator's plan.
    seed = 27200000 + protocol.rep*16 + case
    first = protocol.test[case]
    other = random.Random(seed).choice([k for k, value in enumerate(protocol.test)
                                      if value//16 != first//16])
    offers = (first, protocol.test[other])
    source = 'oracle' if mode == 'exact_both' else 'learned'
    requests = [transmit(protocol, k, source) for k in (case, other)]
    if mode == 'first':
        return Decision(offers, 0, (), 0, requests[0])
    chosen = min(range(2), key=lambda i: estimate(seed, requests[i].plan))
    request = requests[chosen]
    if mode in ('exact_reply', 'exact_both'):
        return Decision(offers, chosen, (), chosen, request)
    signal = protocol.code.send[np.array(request.plan) @ language.POWERS]
    if mode == 'shuffled_reply':
        shift = random.Random(27300000 + protocol.rep).randrange(1, 16)
        signal = np.array(negotiate(protocol, (case+shift) % 16, 'reply').reply)
    place = int(protocol.code.decode(signal)[0])
    accepted = int(place == offers[1]//16)
    return Decision(offers, chosen, tuple(map(int, signal)), accepted, request)


def choice_trial(protocol, case, mode):
    decision = negotiate(protocol, case, mode)
    w = Mission(protocol, case, mode, decision=decision).finish()
    return dict(rep=protocol.rep, case=case, mode=mode, first=decision.offers[0],
                second=decision.offers[1], chosen=decision.chosen, accepted=decision.accepted,
                reply=language.text_of(decision.reply), agreed=int(decision.chosen == decision.accepted),
                same_place=int(w.request.plan[0] == w.truth[0]), ticks=w.tick, success=int(w.success))


def comparisons(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault((r['rep'], r['mode']), []).append(r['success'])
    reps = range(language.PILOT, language.PILOT+language.RUNS)
    draws = np.random.default_rng(2700).integers(len(reps), size=(10000, len(reps)))
    pairs = [('learned', k) for k in ('unchecked', 'silent', 'shuffled', 'plain', 'oracle', 'solo')]
    pairs += [('translated', 'foreign'), ('echo', 'noise'), ('echo', 'repeat'),
              ('stale', 'stale_unchecked'), ('learned', 'stale'),
              ('reply', 'first'), ('reply', 'shuffled_reply'), ('reply', 'exact_reply'),
              ('reply', 'exact_both')]
    for left, right in pairs:
        diff = np.array([100*(np.mean(grouped[i, left])-np.mean(grouped[i, right])) for i in reps])
        lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
        yield dict(left=left, right=right, difference_pp=round(float(diff.mean()), 4),
                   low95=round(float(lo), 4), high95=round(float(hi), 4),
                   wins=int(sum(diff > 0)), ties=int(sum(diff == 0)), losses=int(sum(diff < 0)))


def benchmark():
    rows = []
    choices = []
    end = language.PILOT + language.RUNS
    for start in range(language.PILOT, end, language.BATCH):
        for protocol in protocols(range(start, min(end, start+language.BATCH))):
            for case in range(len(protocol.test)):
                rows.extend(Mission(protocol, case, mode).finish().row() for mode in MODES)
                choices.extend(choice_trial(protocol, case, mode) for mode in CHOICES)
    for name, records in [('rendezvous', rows), ('rendezvous_choices', choices),
                          ('rendezvous_pairs', list(comparisons(rows + choices)))]:
        with open(ROOT / (name+'.csv'), 'w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    for mode in MODES + CHOICES:
        batch = [r for r in rows + choices if r['mode'] == mode]
        print(mode, sum(r['success'] for r in batch), '/', len(batch))


SIZE = (1152, 762)
BLUE = PALETTE[1]


def describe(plan):
    if plan is None:
        return 'No message'
    return '   /   '.join(language.WORDS[k][value] for k, value in enumerate(plan))


def panel(screen, w, paused, decision=None):
    screen.fill(BG)
    op, req = w.operator, w.request

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, width, height, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, width, height), border_radius=radius)

    def center(pos):
        return 55 + pos[0]*58, 131 + pos[1]*58

    def symbols(x, y, values):
        if not values:
            label(x, y, '---', MUTED)
        for i, s in enumerate(values):
            box(x+36*i, y, 30, 30, PALETTE[s], 6)
            label(x+36*i+15, y+15, language.TOKENS[s], BG, 23, True)

    mode = CHOICE_TITLES[CHOICES.index(w.mode)] if decision else TITLES[MODES.index(w.mode)]
    label(28, 20, 'NEUROCATCH    /    27', MINT, 22)
    label(28, 45, 'Rendezvous', INK, 38)
    label(312, 20, f'TEAM  {w.rep-language.PILOT+1:03d}    /    CASE  {w.case+1:02d}', MUTED, 20)
    label(312, 48, mode, GOLD, 29)
    label(695, 20, 'TWO OFFERS' if decision else 'ONE TARGET', MUTED, 20)
    label(695, 48, f'Step   {w.tick:02d} / {w.limit}', INK, 29)
    status = 'CHARGED' if w.success else 'FAILED' if w.done() else 'PAUSED' if paused else 'LIVE'
    label(955, 20, status, PINK if w.done() and not w.success else MINT, 21)
    label(955, 48, f'{op.checks} checks', INK, 26)

    for x, y in terrain(w.seed):
        cx, cy = center((x, y))
        box(cx-27, cy-27, 54, 54, (34, 49, 71), 6)
    for i, station in enumerate(STATIONS):
        cx, cy = center(station)
        color = MINT if i == w.truth[0] else MUTED
        box(cx-27, cy-27, 54, 54, (24, 79, 75) if i == w.truth[0] else CARD, 6)
        label(cx, cy, language.WORDS[0][i], color, 19, True)
        for pad, outline in ((LEFT[i], MINT), (RIGHT[i], BLUE)):
            px, py = center(pad)
            pg.draw.rect(screen, outline if i == w.truth[0] else (83, 102, 128),
                         (px-25, py-25, 50, 50), 2, border_radius=6)
    if w.truth[2] == LOW:
        cx, cy = center(RISKS[w.truth[0]])
        box(cx-26, cy-26, 52, 52, (117, 49, 72), 6)
        label(cx, cy, '-6', PINK, 25, True)
    rx, ry = center(RELAY)
    pg.draw.circle(screen, GOLD, (rx, ry), 22, 2)
    label(rx, ry, 'ON' if op.relay else 'R', GOLD, 21, True)
    for j, (trail, color) in enumerate(zip(w.trails, (MINT, BLUE))):
        if not trail:
            continue
        def point(p):
            x, y = center(p)
            return x, y+(-10 if j == 0 else 10)
        if len(trail) > 1:
            pg.draw.lines(screen, color, False, [point(p) for p in trail], 3)
        for pos in trail[:-1]:
            pg.draw.circle(screen, color, point(pos), 4)
        end = center(trail[-1])
        if w.scout == op.pos:
            end = (end[0]+(-13 if j == 0 else 13), end[1])
        pg.draw.circle(screen, color, end, 15)
        label(*end, 'SO'[j], BG, 24, True)

    label(28, 644, 'S   Scout', MINT, 21)
    label(161, 644, 'O   Operator', BLUE, 21)
    label(325, 644, 'R   Relay', GOLD, 21)
    label(472, 644, '-6   Energy drain', PINK, 21)
    box(686, 104, 440, 222)
    label(708, 122, 'AUTHORIZED STATION', MUTED, 19)
    label(708, 149, describe(w.truth), MINT, 26)
    if decision:
        names = [language.WORDS[0][k//16] for k in decision.offers]
        label(708, 187, 'Offers     ' + '   /   '.join(names), INK, 20)
        label(708, 221, 'Selected request', MUTED, 18)
        label(914, 221, 'Reply', MUTED, 18)
        symbols(708, 249, req.sent)
        symbols(914, 249, decision.reply)
        label(708, 294, f'Chosen  {decision.chosen+1}     /     Authorized  {decision.accepted+1}', INK, 20)
    else:
        label(708, 187, 'Sent', MUTED, 19)
        label(914, 187, 'Received', MUTED, 19)
        symbols(708, 211, req.sent)
        symbols(914, 211, req.heard)
        note = ('Retransmission   +2 steps' if req.delay else 'Signal changed' if req.corrupted
                else 'Outdated telemetry' if req.report != w.index else 'Direct assignment' if w.mode == 'oracle'
                else 'Local search' if w.mode == 'silent' else 'Initial request')
        label(708, 277, note, GOLD if req.delay or req.corrupted or req.report != w.index else MUTED, 21)

    box(686, 339, 440, 183)
    label(708, 358, 'INITIAL INTERPRETATION', MUTED, 18)
    label(708, 382, describe(req.plan), INK, 23)
    label(708, 418, 'CURRENT PLAN', MUTED, 18)
    label(708, 442, describe(op.plan), BLUE, 23)
    label(708, 483, op.activity, GOLD, 21)
    label(974, 483, f'Revisions  {op.replans}', MUTED, 20)

    box(686, 535, 440, 140)
    label(708, 553, 'ENERGY', MUTED, 19)
    label(959, 553, f'Drain hits   {w.hits}', MUTED, 19)
    for j, color in enumerate((MINT, BLUE)):
        y = 590 + j*38
        label(708, y, ('Scout', 'Operator')[j], color, 21)
        box(807, y+3, 234, 10, (47, 63, 84), 4)
        if w.energy[j]:
            box(807, y+3, round(234*w.energy[j]/(BUDGET+REFILL if w.success else BUDGET)), 10, color, 4)
        label(1075, y, w.energy[j], INK, 21)
    label(28, 712, 'LEFT / RIGHT   Case      C   One / two sites      M   Mode      G   Team      R   Replay      SPACE   Pause      N   Step      ESC   Close', INK, 21)


def demo():
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Rendezvous')
    rep, case, mode = language.PILOT, 0, 0
    protocol = next(protocols([rep]))
    choice = paused = False
    decision = None
    w = Mission(protocol, case, MODES[mode])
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
            if key in (pg.K_c, pg.K_m, pg.K_g, pg.K_r, pg.K_LEFT, pg.K_RIGHT):
                target = w.tick if key == pg.K_m else 0
                if key == pg.K_c:
                    choice = not choice
                    mode = 1 if choice else 0
                modes = CHOICES if choice else MODES
                if key == pg.K_m:
                    mode = (mode + 1) % len(modes)
                if key == pg.K_g:
                    rep = language.PILOT + (rep-language.PILOT+1) % language.RUNS
                    protocol = next(protocols([rep]))
                if key in (pg.K_LEFT, pg.K_RIGHT):
                    case = (case + (1 if key == pg.K_RIGHT else -1)) % len(protocol.test)
                decision = negotiate(protocol, case, modes[mode]) if choice else None
                w = Mission(protocol, case, modes[mode], decision=decision)
                for _ in range(target):
                    w.step()
                last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if single or (not paused and now-last >= 550):
            w.step()
            last = now
        panel(screen, w, paused, decision)
        pg.display.flip()
        pg.time.wait(40)


if __name__ == '__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
