"""Experiment 10: pixel-only closed loop with a visible numeric HUD."""
import csv
import json
import random
from collections import deque
from statistics import mean
from agency import Observer
from sense import Input, ROOT, components, g, pg, shape, watch
from vision import render, numbers
from spikes import Predictor
from adaptive import save

MEMORY = ROOT / 'integrated_memory.json'
ACTIONS = (-1, 0, 1)
HORIZON = 16


class Memory:
    def __init__(self):
        self.games = 0
        self.motion = {}
        self.effects = {}

    def velocity(self, key):
        return self.motion.get(key, [0, 0, 0])[:2]

    def observe(self, key, dx, dy):
        # Exponentially discount stale estimates. Never use simulator velocity.
        row = self.motion.setdefault(key, [0., 0., 0])
        row[2] += 1
        rate = 1/min(32, row[2])
        row[0] += rate*(dx-row[0])
        row[1] += rate*(dy-row[1])

    def associate(self, key, reward, damage):
        row = self.effects.setdefault(key, [0., 0.])
        row[0] += reward
        row[1] += damage

    def rest(self):
        self.games += 1
        for key, row in list(self.effects.items()):
            row[:] = [x*0.95 for x in row]
            if sum(row)<0.1:
                del self.effects[key]

    @classmethod
    def load(cls, path):
        obj = cls()
        if path.exists():
            obj.__dict__.update(json.loads(path.read_text()))
        return obj


class Agent:
    def __init__(self, memory, seed, mode='integrated'):
        self.memory = memory
        self.rng = random.Random(seed+10000)
        self.mode = mode
        self.observer = Observer()
        self.motor = Predictor()
        self.owner = None
        self.gain = 0
        self.action = 0
        self.energy = 80.
        self.damage = 0.
        self.hud = None
        self.frame = 0
        self.paths = []
        self.recent = deque(maxlen=3)
        self.changes = 0

    def update_motor(self,old,candidate,tracks):
        if self.owner not in tracks:
            self.owner = None
        if self.owner is not None:
            dx = self.owner.rect.centerx-old[self.owner].centerx
            if self.action and dx*self.action*self.gain<0 and self.mode!='fixed':
                self.owner = None
                self.motor = Predictor()
                self.gain = 0
                self.changes += 1
                for t in tracks:
                    t.samples.clear()
                candidate = None
        if self.owner is None and candidate is not None:
            _,gain = candidate.effect()
            if abs(gain)>0.5:
                self.owner = candidate
                if not self.gain or self.mode!='fixed':
                    self.gain = gain
                    self.motor = Predictor()
                    for a,dx in candidate.samples:
                        self.motor.learn(('motor',a), (dx>0)-(dx<0))
        if self.owner is not None and self.owner in old and self.mode!='fixed':
            dx = self.owner.rect.centerx-old[self.owner].centerx
            if dx or not self.action:
                self.motor.learn(('motor',self.action),(dx>0)-(dx<0))

    def sense(self, screen):
        score,lives = numbers(screen)
        points,hurt = (0,0) if self.hud is None else (score-self.hud[0],self.hud[1]-lives)
        self.hud = score,lives
        self.energy = min(100,max(0,self.energy-0.11+0.8*points))
        self.damage = min(100,max(0,self.damage-0.025+25*hurt))
        _,rects = components(screen.subsurface((0,0,screen.get_width(),616)))
        old = {t:t.rect for t in self.observer.tracks}
        candidate,sign = self.observer.update(rects,self.action)
        tracks = self.observer.tracks
        self.update_motor(old,candidate,tracks)
        for t in tracks:
            if t in old and t is not self.owner:
                prev = old[t]
                dy = t.rect.centery-prev.centery
                t.pattern = shape(t.rect)+f'|{(dy>0)-(dy<0)}'
                self.memory.observe(t.pattern,t.rect.centerx-prev.centerx,dy)
        # Delayed attribution: match visible HUD changes to recently vanished tracks.
        gone = [(t.pattern,r) for t,r in old.items() if t not in tracks and hasattr(t,"pattern") and
                self.memory.velocity(t.pattern)[1]>0.2 and r.top>0 and r.bottom<615]
        self.recent.append(gone)
        if points or hurt:
            losses = [item for group in self.recent for item in group]
            if losses:
                if points:
                    key,_ = max(losses,key=lambda item:item[1].w)
                    self.memory.associate(key,1,0)
                if hurt and self.owner:
                    x,y = self.owner.rect.center
                    key,_ = min(losses,key=lambda item:abs(item[1].centerx-x)+abs(item[1].centery-y))
                    self.memory.associate(key,0,1)

    def probe(self):
        return self.rng.random()<0.04

    def select(self, values, informative):
        if not informative:
            return self.rng.choice(ACTIONS)
        return max((0,-1,1),key=values.get)

    def plan(self, width):
        self.paths = []
        if self.mode=='random' or self.owner is None or self.probe():
            return self.rng.choice(ACTIONS)
        body = self.owner.rect
        x,y = body.center
        options = {}
        for action in ACTIONS:
            step = abs(self.gain)*self.motor.predict(('motor',action))
            options[action] = [step,0.,0.]
        horizon = 1 if self.mode=='reactive' else HORIZON
        for t in self.observer.tracks:
            if t is self.owner:
                continue
            r = t.rect
            k = getattr(t,"pattern",None)
            good,bad = self.memory.effects.get(k,(0.,0.))
            vx,vy = self.memory.velocity(k)
            if vy<=0 or good+bad==0:
                continue
            self.paths.append((r.center,(int(r.centerx+horizon*vx),int(r.centery+horizon*vy))))
            for action,state in options.items():
                step = state[0]
                def position(dt):
                    return max(body.w//2,min(width-body.w//2,x+step*dt))
                if good>bad and r.centery<y:
                    dt = min(3,horizon)
                    gap = abs(position(dt)-(r.centerx+vx*dt))
                    state[1] = max(state[1],good/(good+1)/(1+gap/45))
                if bad>good:
                    for dt in range(1,horizon+1):
                        if abs(r.centery+dt*vy-y)<body.h/2:
                            gap = abs(position(dt)-(r.centerx+dt*vx))
                            state[2] = max(state[2],bad/(bad+1)*max(0,1-gap/body.w))
        informative = any(v[1] or v[2] for v in options.values())
        need = (80-self.energy)/20
        cost = 2+self.damage/25
        if self.mode=='clamped':
            need,cost = 1.,2.
        def utility(a):
            step,benefit,risk = options[a]
            return need*benefit-cost*risk-0.001*abs(step)
        return self.select({a:utility(a) for a in ACTIONS}, informative)

    def choose(self, screen):
        self.frame += 1
        self.sense(screen)
        self.action = self.plan(screen.get_width())
        return self.action


def display(agent):
    for event in pg.event.get():
        if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
            return False
    for start,end in agent.paths:
        pg.draw.line(g.screen,(253,180,78),start,end,2)
    if agent.owner:
        pg.draw.rect(g.screen,(97,243,193),agent.owner.rect.inflate(8,8),2)
    lines=[f'Frame {agent.frame}    Gain {agent.gain:+.1f}    Resets {agent.changes}',
           f'Energy {agent.energy:.1f}    Damage {agent.damage:.1f}',
           f'Patterns {len(agent.memory.motion)}    Associations {len(agent.memory.effects)}']
    for j,line in enumerate(lines):
        g.screen.blit(g.small_font.render(line,True,g.WHITE),(10,8+j*22))
    if hasattr(agent,"diagnostic"):
        g.screen.blit(g.small_font.render(agent.diagnostic(),True,(243,200,104)),(10,76))
    pg.display.flip()
    g.clock.tick(60)
    return True


def episode(seed,mode,mem,show=False,limit=1200,agent_factory=Agent):
    random.seed(seed)
    bridge = Input()
    game = g.Game(bridge)
    move = game.player.move
    game.player.move = lambda a:move(-a if game.frame>600 else a)
    agent = agent_factory(mem,seed,mode)
    identified = correct = before = 0
    body_error = 0.
    quit_now = False
    for i in range(1,limit+1):
        bridge.action = agent.choose(render(game))
        # Evaluation only. No simulator state enters the policy.
        if agent.owner and agent.owner.rect.collidepoint(game.player.x,game.player.y):
            identified += 1
            correct += int(agent.gain*(1 if i<=600 else -1)>0)
        body_error += (agent.energy-80)**2+agent.damage**2
        if show:
            quit_now = not display(agent)
        _,done = game.step()
        if i==600:
            before = game.score
        if done or quit_now:
            break
    mem.rest()
    return [mode,seed,i,game.score,game.score-before if i>=600 else 0,3-game.player.lives,
            identified/i,correct/i,(body_error/i)**0.5,agent.changes],quit_now


def benchmark():
    rows=[]
    for mode in ('integrated','fixed','clamped','reactive','random','retained'):
        shared = Memory()
        group=[episode(s,mode,shared if mode=='retained' else Memory())[0] for s in range(920,930)]
        print(mode,[round(mean(r[i] for r in group),3) for i in range(2,10)],flush=True)
        rows.extend(group)
    with open(ROOT/'integrated.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','frames','score','post_switch','hits','body_accuracy',
                                  'body_and_sign','regulation_rms','resets'],*rows])


if __name__=='__main__':
    if watch:
        pg.display.set_caption('NeuroCatch 10 | Integrated agent')
        mem=Memory.load(MEMORY)
        for _ in range(30):
            _,quit_now=episode(1000+mem.games,'integrated',mem,True)
            save(vars(mem),MEMORY)
            if quit_now:
                break
    else:
        benchmark()
    pg.quit()
