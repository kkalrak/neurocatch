"""Local arcade simulators for 43–48. No controller imports this module."""
import random

from sense import pg

SIZE = 160
ROUNDS = 12
BG = (16, 25, 42)


def bounce(start, direction, tick):
    # Lab 01 trajectory, sampled in quarter steps.
    x = (4*start+direction*tick) % 64
    return min(x, 64-x)/4


class Arcade:
    """Three independent paddles. The player can only send a key and see a surface."""
    def __init__(self, seed, game='catch', change=None, invert=False):
        if game not in ('catch', 'ring', 'dock', 'drift'):
            raise ValueError(game)
        self.game = game
        self.paired = game in ('dock', 'drift')
        self.change = change
        self.invert = invert
        self.first_lock = False
        self.deliveries = 0
        self.source = random.Random(430000+seed)
        self.decoys = random.Random(440000+seed)
        mapping = random.Random(450000+seed)
        self.owner = mapping.randrange(3)
        self.keys = mapping.sample([-1, 0, 1], 3)
        self.index = -1
        self.start()

    def start(self):
        self.index += 1
        if self.index == self.change:
            self.keys = [-v for v in self.keys]
        self.tick = 0
        if not self.paired or self.index % 2 == 0:
            self.lanes = [self.source.randrange(9) for _ in range(3)]
        self.origin = self.source.randrange(9)
        self.direction = self.source.choice((-1, 1))
        self.ring = self.game == 'ring' or (self.paired and self.index % 2 == 1)

    def step(self, key):
        if self.tick >= ROUNDS or key not in range(3):
            raise ValueError('Invalid move')
        for i in range(3):
            move = self.decoys.choice((-1, 0, 1))
            if i == self.owner:
                move = self.keys[key]
            if not self.paired or self.tick % 2 == 0:
                self.lanes[i] = max(0, min(8, self.lanes[i]+move))
        self.tick += 1
        if self.paired and self.tick == ROUNDS:
            if self.index % 2:
                self.deliveries += int(self.first_lock and self.won())
            else:
                self.first_lock = self.won()

    def target(self):
        extra = max(0, self.tick-4) if self.game == 'drift' else 0
        return bounce(self.origin, self.direction, self.tick+extra)

    def won(self):
        return self.tick == ROUNDS and abs(self.lanes[self.owner]-self.target()) == int(self.ring ^ self.invert)

    def frame(self):
        img = pg.Surface((SIZE, SIZE))
        img.fill(BG)
        dock = self.paired
        if self.tick == ROUNDS:
            lamp = (86, 240, 166) if self.won() else (252, 87, 101)
            pg.draw.rect(img, lamp, (2, 2, 3, 3))
        if self.tick <= 4 or self.tick == ROUNDS:
            a = int(16+16*self.target())
            b = 12+8*self.tick
            x, y = (b, a) if dock else (a, b)
            radius = 6 if self.ring else 4
            color = (248, 191, 80) if not dock else (201, 158, 255)
            if dock:
                points = [(x, y-radius), (x+radius, y), (x, y+radius), (x-radius, y)]
                pg.draw.polygon(img, color, points, 2 if self.ring else 0)
            else:
                pg.draw.circle(img, color, (x, y), radius, 2 if self.ring else 0)
        for i, lane in enumerate(self.lanes):
            a, b = 16+16*lane, 121+15*i
            box = (b-3, a-6, 6, 12) if dock else (a-6, b-3, 12, 6)
            pg.draw.rect(img, (96, 202, 255) if dock else (85, 231, 181), box, border_radius=2)
        return img
