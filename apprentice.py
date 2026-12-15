"""Screen-only learner for experiments 43–48. No simulator imports."""
import json
import random
from collections import deque
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from tempfile import NamedTemporaryFile

from sense import components

KEYS = (0, 1, 2)
MAPPINGS = tuple(permutations((-1, 0, 1)))+((0, 0, 0),)
STEPS = 12


@dataclass(frozen=True)
class View:
    lanes: tuple
    token: float | None
    size: str
    lamp: int | None
    vertical: bool


def read(screen):
    """Known interface: nine positions, three rails, one status light."""
    _, boxes = components(screen.copy())
    pads = [r for r in boxes if max(r.size) >= 1.8*min(r.size)]
    if len(pads) != 3:
        raise ValueError('Expected three visible paddles')
    vertical = pads[0].h > pads[0].w
    axis = int(vertical)
    pads.sort(key=lambda r: r.center[1-axis])
    lanes = tuple(round((r.center[axis]-16)/16) for r in pads)
    token = next((r for r in boxes if r not in pads), None)
    lamp = screen.get_at((3, 3))
    return View(lanes, (token.center[axis]-16)/16 if token else None,
                ('large' if max(token.size) > 10 else 'small') if token else '',
                int(lamp.g > lamp.r) if max(lamp[:3]) > 160 else None, vertical)


def move(x, step):
    return max(0, min(8, x+step))


class Motor:
    """Compare observed displacements with candidate key layouts on each rail."""
    def __init__(self, fixed=False):
        self.fixed = fixed
        self.samples = deque(maxlen=36)
        self.owner = self.layout = None
        self.resets = 0

    def observe(self, before, key, after, phase):
        if self.layout is not None:
            x = before[self.owner]
            if self.fixed or move(x, self.layout[phase][key]) == after[self.owner]:
                return
            self.owner = self.layout = None
            self.samples.clear()
            self.resets += 1
        self.samples.append((before, key, after, phase))
        if len(self.samples) < 12 or len(self.samples) % 3:
            return
        candidates = []
        for index in range(3):
            layout = []
            for p in range(2):
                fits = [perm for perm in MAPPINGS
                        if all(move(a[index], perm[k]) == b[index]
                               for a, k, b, parity in self.samples if parity == p)]
                if len(fits) != 1:
                    break
                layout.append(fits[0])
            if len(layout) == 2 and any(any(row) for row in layout):
                candidates.append((index, tuple(layout)))
        if len(candidates) == 1:
            self.owner, self.layout = candidates[0]


@dataclass
class Memory:
    landings: dict = field(default_factory=dict)
    gaps: dict = field(default_factory=dict)
    rounds: int = 0

    def learn(self, code, terminal, size, gap, lamp):
        hist = self.landings.setdefault(code, [0]*9)
        hist[terminal] += 1
        if gap is not None:
            counts = self.gaps.setdefault(size, [[0, 0] for _ in range(9)])
            counts[gap][lamp] += 1
        self.rounds += 1

    def forecast(self, code):
        counts = self.landings.get(code)
        return counts.index(max(counts)) if counts else None

    def values(self, size):
        return [(yes+1)/(yes+no+2) for no, yes in self.gaps.get(size, [[0, 0]]*9)]

    def best_gap(self, size):
        values = self.values(size)
        return values.index(max(values)) if max(values) > .5 else None

    def save(self, path):
        path = Path(path)
        data = dict(version=1, landings=self.landings, gaps=self.gaps, rounds=self.rounds)
        with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, suffix='.tmp') as out:
            json.dump(data, out, sort_keys=True)
        tmp = Path(out.name)
        try:
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.pop('version', None) != 1:
            raise ValueError('Unknown memory version')
        return cls(**data)


def plan(start, target, values, layout, tick, horizon):
    """Generate command sequences. Keep the cheapest prefix for each reachable lane."""
    states = {start: (0, ())}
    for step in range(tick, tick+horizon):
        reachable = {}
        for lane, (cost, actions) in states.items():
            for key, delta in enumerate(layout[step % 2]):
                dest = move(lane, delta)
                candidate = cost+(step+1)*abs(delta), actions+(key,)
                if dest not in reachable or candidate < reachable[dest]:
                    reachable[dest] = candidate
        states = reachable
    # Untried gaps score 1/2. Prefer proximity to the best estimated gap on ties.
    preferred = values.index(max(values))
    def rank(dest):
        gap = abs(dest-target)
        return -values[gap], abs(gap-preferred), states[dest]
    goal = min(states, key=rank)
    return states[goal][1], goal


class Brain:
    def __init__(self, seed, memory=None, mode='learn', update=True):
        self.rng = random.Random(460000+seed)
        self.memory = memory if memory is not None else Memory()
        self.motor = Motor(fixed=mode == 'locked')
        self.mode = mode
        self.update = update
        self.reset()

    def reset(self):
        self.tick = 0
        self.code = None
        self.last = self.key = None
        self.expected = self.goal = None
        self.actions = ()

    def observe(self, screen):
        v = read(screen)
        if self.tick == 0:
            self.origin = v.token
            self.size = v.size
        else:
            self.motor.observe(self.last.lanes, self.key, v.lanes, (self.tick-1) % 2)
            if self.tick == 1:
                self.code = f'{self.origin:.2f}/{v.token:.2f}'
        self.last = v
        if v.token is not None:
            self.visible = round(v.token)
        return v

    def act(self, screen):
        v = self.observe(screen)
        self.expected = self.memory.forecast(self.code) if self.mode != 'track' else None
        self.actions, self.goal = (), None
        if self.motor.owner is None or self.mode == 'random':
            key = self.rng.choice(KEYS)
        else:
            target = self.expected if self.expected is not None else self.visible
            values = self.memory.values(self.size) if self.mode != 'align' else [1.]+[0.]*8
            if self.mode == 'pursuit':
                preferred = values.index(max(values))
                values = [-abs(gap-preferred) for gap in range(9)]
            horizon = 1 if self.mode in ('greedy', 'pursuit') else STEPS-self.tick
            self.actions, self.goal = plan(v.lanes[self.motor.owner], target, values,
                                           self.motor.layout, self.tick, horizon)
            key = self.actions[0]
        self.key = key
        self.tick += 1
        return key

    def finish(self, screen):
        if self.tick != STEPS:
            raise ValueError('Incomplete round')
        v = self.observe(screen)
        if v.lamp is None or v.token is None:
            raise ValueError('Missing terminal feedback')
        if self.update:
            terminal = round(v.token)
            # This simulator has deterministic motion. Invalidate only the contradicted key.
            if self.mode == 'guard' and self.expected is not None and self.expected != terminal:
                self.memory.landings.pop(self.code, None)
            gap = None if self.motor.owner is None else abs(v.lanes[self.motor.owner]-terminal)
            self.memory.learn(self.code, terminal, self.size, gap, v.lamp)
        self.reset()
        return v.lamp
