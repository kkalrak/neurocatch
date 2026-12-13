"""Simulation used by NeuroCatch experiments 02 through 08."""
import pygame
import random

pygame.init()

WIDTH, HEIGHT = 480, 640
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("NeuroCatch | Simulation")

clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)
small_font = pygame.font.Font(None, 24)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (220, 20, 60)
BLUE = (70, 130, 180)
YELLOW = (255, 215, 0)
DARK_BG = (15, 15, 35)

class Player:
    def __init__(self):
        self.x = WIDTH // 2
        self.y = HEIGHT - 50
        self.w = 50
        self.h = 30
        self.speed = 6
        self.lives = 3
        self.cooldown = 0

    def draw(self):
        pts = [(self.x, self.y - self.h // 2),
               (self.x - self.w // 2, self.y + self.h // 2),
               (self.x + self.w // 2, self.y + self.h // 2)]
        pygame.draw.polygon(screen, BLUE, pts)
        pygame.draw.polygon(screen, WHITE, pts, 2)

    def move(self, dx):
        self.x = max(self.w // 2, min(WIDTH - self.w // 2, self.x + dx * self.speed))

    def shoot(self):
        if self.cooldown == 0:
            self.cooldown = 10
            return Bullet(self.x, self.y - self.h // 2, 0, -10)
        return None

    def tick(self):
        if self.cooldown > 0:
            self.cooldown -= 1


class Enemy:
    def __init__(self):
        self.x = random.randint(40, WIDTH - 40)
        self.y = -30
        self.w = 40
        self.h = 30
        self.speed = 2
        self.mt = 0
        self.st = random.randint(60, 180)

    def draw(self):
        pts = [(self.x, self.y + self.h // 2),
               (self.x - self.w // 2, self.y - self.h // 2),
               (self.x + self.w // 2, self.y - self.h // 2)]
        pygame.draw.polygon(screen, RED, pts)
        pygame.draw.polygon(screen, WHITE, pts, 2)

    def move(self):
        self.y += self.speed
        self.mt += 1
        if self.mt > 20:
            self.x += random.choice([-2, 2])
            self.mt = 0

    def shoot(self):
        self.st -= 1
        if self.st <= 0:
            self.st = random.randint(80, 200)
            return Bullet(self.x, self.y + self.h // 2, 0, 6)
        return None


class Bullet:
    def __init__(self, x, y, dx, dy):
        self.x, self.y = x, y
        self.dx, self.dy = dx, dy
        self.w, self.h = 4, 12
        self.active = True

    def draw(self):
        c = YELLOW if self.dy < 0 else RED
        pygame.draw.rect(screen, c, (self.x - 2, self.y - 6, 4, 12))

    def move(self):
        self.x += self.dx
        self.y += self.dy
        if self.y < -10 or self.y > HEIGHT + 10:
            self.active = False


class Game:
    def __init__(self, ai, manual=False):
        self.player = Player()
        self.enemies = []
        self.bullets = []
        self.ebullets = []
        self.score = 0
        self.ai = ai
        self.manual = manual
        self.episode = 0
        self.frame = 0
        self.prev_s = None
        self.prev_a = None

    def reset(self):
        self.player = Player()
        self.enemies = []
        self.bullets = []
        self.ebullets = []
        self.score = 0
        self.frame = 0
        self.episode += 1
        self.prev_s = None
        self.prev_a = None

    def spawn(self):
        if len(self.enemies) < 6 and self.frame % 40 == 0:
            self.enemies.append(Enemy())

    def collide(self):
        r = 0
        for b in self.bullets[:]:
            for e in self.enemies[:]:
                if abs(b.x - e.x) < e.w // 2 + 5 and abs(b.y - e.y) < e.h // 2 + 5:
                    self.enemies.remove(e)
                    self.bullets.remove(b)
                    self.score += 10
                    r += 15
                    break
        for b in self.ebullets[:]:
            if abs(b.x - self.player.x) < self.player.w // 2 and abs(b.y - self.player.y) < self.player.h // 2:
                self.player.lives -= 1
                self.ebullets.remove(b)
                r -= 30
                if self.player.lives <= 0:
                    r -= 100
        for e in self.enemies[:]:
            if e.y > HEIGHT + 30:
                self.enemies.remove(e)
                r -= 10
        if self.player.x < 30 or self.player.x > WIDTH - 30:
            r -= 1
        return r

    def step(self):
        self.frame += 1
        self.spawn()

        s = self.ai.state(self.player, self.enemies, self.ebullets)
        a = self.ai.choose(s)

        self.player.move(a)
        self.player.tick()
        b = self.player.shoot()
        if b:
            self.bullets.append(b)

        for bu in self.bullets[:]:
            bu.move()
            if not bu.active:
                self.bullets.remove(bu)
        for bu in self.ebullets[:]:
            bu.move()
            if not bu.active:
                self.ebullets.remove(bu)

        for e in self.enemies[:]:
            e.move()
            eb = e.shoot()
            if eb:
                self.ebullets.append(eb)

        r = self.collide()

        ns = self.ai.state(self.player, self.enemies, self.ebullets)

        if self.prev_s is not None:
            self.ai.update(self.prev_s, self.prev_a, r, ns)

        self.prev_s = s
        self.prev_a = a
        return r, self.player.lives <= 0
