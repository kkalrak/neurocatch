"""Experiment 19: turn local observations into goals and revise them after failure."""
import csv
import random
from collections import deque
from dataclasses import dataclass
from statistics import mean
from concepts import BG,MINT,GOLD,INK,MUTED,ROOT,pg,g,watch
from curiosity import Channel

W,H=11,9
START=(5,4)
CAPACITY=42
LIMIT=220
OUTAGE=100
MODES=('fixed','random','survival','no_revision','short_sighted','fixed_reserve','no_curiosity','adaptive')


def adjacent(p):
    x,y=p
    return [(a,b) for a,b in ((x+1,y),(x-1,y),(x,y+1),(x,y-1))
            if 0<=a<W and 0<=b<H]


def routes(origin,cells):
    paths={origin:()}
    queue=deque([origin])
    while queue:
        p=queue.popleft()
        for other in adjacent(p):
            if other in cells and other not in paths:
                paths[other]=paths[p]+(other,)
                queue.append(other)
    return paths


@dataclass(frozen=True)
class Observation:
    position: tuple
    energy: int
    visible: tuple
    symbol: object=None


class Island:
    def __init__(self,seed,outage=True):
        rng=random.Random(seed)
        self.position=START
        self.energy=CAPACITY
        self.time=0
        self.outage=outage
        grid=[(x,y) for x in range(W) for y in range(H)]
        while True:
            self.cells={p for p in grid if rng.random()>.16}|{START}
            if len(self.cells)>=75 and len(routes(START,self.cells))==len(self.cells):
                break
        locations=rng.sample(sorted(self.cells-{START}),11)
        self.sources={START,*locations[:2]}
        self.signals={p:(rng.randrange(3) if i%2==0 else None)
                      for i,p in enumerate([START,*locations])}
        self.noise={p:random.Random(seed*1000+i) for i,p in enumerate(self.signals)}
        self.recharges=0
        self.failures=0
        self.first_recovery=None

    def observe(self,symbol=None):
        seen=tuple((p,p in self.cells,p in self.signals)
                   for p in [self.position,*adjacent(self.position)])
        return Observation(self.position,self.energy,seen,symbol)

    def step(self,action):
        self.time+=1
        self.energy-=1
        symbol=None
        if action=='sample':
            p=self.position
            if p not in self.signals:
                raise ValueError('No visible station here')
            symbol=self.signals[p]
            if symbol is None:
                symbol=self.noise[p].randrange(3)
            if p in self.sources:
                if self.outage and self.time>OUTAGE and p==START:
                    self.failures+=1
                else:
                    self.energy=CAPACITY
                    self.recharges+=1
                    if self.time>OUTAGE and self.first_recovery is None and p!=START:
                        self.first_recovery=self.time-OUTAGE
        else:
            if action not in adjacent(self.position) or action not in self.cells:
                raise ValueError('Invalid move')
            self.position=action
        return self.observe(symbol)


@dataclass(frozen=True)
class Goal:
    kind: str
    target: tuple
    priority: float


class Agent:
    def __init__(self,seed,mode):
        self.mode=mode
        self.rng=random.Random(90000+seed)
        self.cells=set()
        self.seen=set()
        self.visited=set()
        self.signals={}
        self.supplies=set()
        self.failed=set()
        self.goal=None
        self.path=()
        self.previous=None
        self.actions=[]
        self.revisions=0
        self.reserve=0
        self.distances={}

    def update(self,obs):
        p=obs.position
        self.visited.add(p)
        before=len(self.cells)
        for q,walkable,station in obs.visible:
            self.seen.add(q)
            if walkable:
                self.cells.add(q)
            if station:
                self.signals.setdefault(q,Channel(3))
        if before!=len(self.cells):
            self.distances.clear()
        if obs.symbol is not None:
            c=self.signals[p]
            c.observe(obs.symbol)
            if obs.energy>self.previous-1:
                self.supplies.add(p)
            elif p in self.supplies and self.mode not in ('fixed','no_revision'):
                self.supplies.remove(p)
                self.failed.add(p)
                self.revisions+=1
        self.previous=obs.energy

    def paths(self,p):
        if p not in self.distances:
            self.distances[p]=routes(p,self.cells)
        return self.distances[p]

    def propose(self,obs):
        paths=self.paths(obs.position)
        supplies=sorted(self.supplies)
        if self.mode=='fixed':
            return [Goal('anchor',START,1.)]
        costs=sorted((len(paths[q]),q) for q in supplies)
        known=costs[0][0] if costs else 0
        # Estimate the cost of reaching a fallback after a failed sample.
        if costs:
            onward=self.paths(costs[0][1])
            fallback=min((len(onward[q]) for _,q in costs[1:]),default=max(map(len,onward.values())))
            self.reserve=min(CAPACITY//2,4+fallback)
        else:
            self.reserve=0
        if self.mode in ('short_sighted','fixed_reserve'):
            self.reserve=1 if self.mode=='short_sighted' else 15
        low=bool(supplies) and obs.energy<=known+self.reserve
        candidates=[]
        for q in supplies:
            distance=len(paths[q])
            urgency=100 if low or self.mode=='survival' else .02
            candidates.append(Goal('restore',q,urgency-distance*.2))
        for q,c in self.signals.items():
            d=len(paths[q])
            if q in self.failed or (c.n and c.bonus('info')<.02):
                continue
            if self.mode=='no_curiosity' and c.n:
                continue
            novelty=0. if self.mode=='no_curiosity' else c.bonus('info')
            value=(5. if c.n==0 else 0.)+10*novelty
            candidates.append(Goal('investigate',q,value/(1+.22*d)))
        for q in sorted(self.cells-self.visited):
            unknown=sum(r not in self.seen for r in adjacent(q))
            if unknown:
                d=len(paths[q])
                candidates.append(Goal('map',q,(1+unknown)/(1+.32*d)))
        return candidates

    def act(self,obs):
        candidates=self.propose(obs)
        if self.mode=='random':
            current=next((c for c in candidates if self.goal and c.target==self.goal.target
                          and c.kind==self.goal.kind and self.path),None)
            chosen=current or self.rng.choice(candidates)
        else:
            chosen=max(candidates,key=lambda c:(c.priority,-c.target[0],-c.target[1]))
        self.goal=chosen
        self.path=self.paths(obs.position)[chosen.target]
        self.actions.append(chosen.kind)
        return self.path[0] if self.path else 'sample'


def run(seed,mode,outage=True,show=None):
    world=Island(seed,outage)
    agent=Agent(seed,mode)
    obs=world.observe()
    agent.update(obs)
    while obs.energy>0 and world.time<LIMIT:
        action=agent.act(obs)
        if show is not None and not show(world,agent):
            return None
        obs=world.step(action)
        agent.update(obs)
    identified=sum((ch.noise>.5 if world.signals[q] is None else
                    ch.noise<.5 and ch.symbol==world.signals[q]) for q,ch in agent.signals.items())
    return [seed,mode,int(outage),world.time,int(obs.energy>0),len(agent.visited)/len(world.cells),
            identified,world.recharges,world.failures,agent.revisions,world.first_recovery,
            agent.actions.count('restore'),agent.actions.count('investigate'),agent.actions.count('map')]


def benchmark():
    rows=[]
    for outage in (False,True):
        for mode in MODES:
            batch=[run(s,mode,outage) for s in range(200,300)]
            rows+=batch
            print(outage,mode,[round(mean(r[i] for r in batch),3) for i in (3,4,5,6,7,8,9,11,12,13)],flush=True)
    with open(ROOT/'goals.csv','w',newline='') as f:
        csv.writer(f).writerows([['seed','mode','outage','steps','survived','coverage','identified',
           'refills','failed_samples','revisions','first_backup_after_100','restore_steps','investigate_steps','map_steps'],*rows])


def panel(screen,world,agent,mode,seed,paused=False,finished=False):
    screen.fill(BG)
    def text(x,y,msg,color=INK,pt=23):
        screen.blit(pg.font.Font(None,pt).render(msg,True,color),(x,y))
    text(29,22,'19   /   GOAL SELECTION',MINT,31)
    text(630,26,f'MAP {seed}     STEP {world.time} / {LIMIT}',GOLD)
    text(30,68,'Observed map',INK,27)
    text(284,68,'Source online' if world.time<OUTAGE else 'Start station offline',
         MINT if world.time<OUTAGE else GOLD,22)
    def cell(pos):
        return pg.Rect(28+pos[0]*49,112+pos[1]*49,45,45)
    for x in range(W):
        for y in range(H):
            q=(x,y)
            r=cell(q)
            color=(41,65,82) if q in agent.visited else (38,45,64) if q in agent.cells else (23,30,46)
            pg.draw.rect(screen,color,r,border_radius=5)
            if q in agent.seen and q not in agent.cells:
                pg.draw.line(screen,(81,87,106),r.topleft,r.bottomright,3)
                pg.draw.line(screen,(81,87,106),r.topright,r.bottomleft,3)
            if q in agent.signals:
                c=agent.signals[q]
                tint=MINT if q in agent.supplies else (249,119,127) if q in agent.failed else GOLD
                pg.draw.circle(screen,tint,r.center,15,2)
                symbol='+' if q in agent.supplies else 'X' if q in agent.failed else str(c.n or '?')
                msg=pg.font.Font(None,21).render(symbol,True,tint)
                screen.blit(msg,msg.get_rect(center=r.center))
    for q in agent.path[:-1]:
        pg.draw.circle(screen,(98,168,235),cell(q).center,4)
    pg.draw.rect(screen,GOLD,cell(agent.goal.target),3,border_radius=5)
    pg.draw.circle(screen,(130,189,255),cell(world.position).center,9)
    pg.draw.rect(screen,(26,37,54),(593,106,335,445),border_radius=14)
    text(613,126,'POLICY     '+mode.upper(),MUTED,21)
    text(613,172,'Energy',INK,25)
    text(808,172,f'{world.energy} / {CAPACITY}',MINT)
    pg.draw.rect(screen,(57,71,89),(613,204,290,9))
    pg.draw.rect(screen,MINT,(613,204,round(290*world.energy/CAPACITY),9))
    text(613,230,f'Reserve     {agent.reserve} steps',MUTED)
    text(613,279,'Current goal',MUTED)
    text(613,306,agent.goal.kind.upper()+'   '+str(agent.goal.target),GOLD,28)
    text(613,345,f'Route length    {len(agent.path)}',INK)
    text(613,391,f'Stations found       {len(agent.signals)}',INK)
    text(613,425,f'Known supplies      {len(agent.supplies)}',MINT)
    text(613,459,f'Goals retired          {agent.revisions}',INK)
    text(613,500,'FINISHED' if finished else ('PAUSED' if paused else 'RUNNING'),GOLD,22)
    text(29,576,'Blue   agent       Gold   target       +   energy       X   failed       ?   untested',MUTED)
    text(29,622,'SPACE   pause      RIGHT   new map      M   policy      R   replay      ESC   exit',INK,22)


def demo():
    screen=pg.display.set_mode((958,674))
    pg.display.set_caption('NeuroCatch 19 | Goal selection')
    seed,idx=200,len(MODES)-1
    paused=False
    world=None
    while True:
        for e in pg.event.get():
            if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                return
            if e.type==pg.KEYDOWN:
                if e.key==pg.K_SPACE:
                    paused=not paused
                if e.key in (pg.K_RIGHT,pg.K_m,pg.K_r):
                    if e.key==pg.K_RIGHT:
                        seed+=1
                    if e.key==pg.K_m:
                        idx=(idx+1)%len(MODES)
                    world=None
        if world is None:
            world=Island(seed)
            agent=Agent(seed,MODES[idx])
            obs=world.observe()
            agent.update(obs)
            action=agent.act(obs)
            done=False
        panel(screen,world,agent,MODES[idx],seed,paused,done)
        pg.display.flip()
        if not paused and not done:
            obs=world.step(action)
            agent.update(obs)
            done=not obs.energy or world.time==LIMIT
            if not done:
                action=agent.act(obs)
        g.clock.tick(10)


if __name__=='__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
