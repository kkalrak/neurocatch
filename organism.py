"""Experiment 20. A persistent island agent with anonymous body tracks."""
import csv
import json
import random
from dataclasses import dataclass
from statistics import mean
from goals import (Island, Agent, Goal, Observation, adjacent, W, H, START, CAPACITY,
                   ROOT, Channel, BG, INK, MINT, GOLD, MUTED, pg, g, watch)
from spikes import Predictor

SAVE=ROOT/'organism_memory.json'
DIRECTIONS=((1,0),(0,1),(-1,0),(0,-1))
MODES=('integrated','frozen_motor','no_reserve','no_refresh','no_curiosity','stale_signals','erase_all')
HORIZON=640


def move(p,k):
    x,y=DIRECTIONS[k%4]
    return p[0]+x,p[1]+y


@dataclass(frozen=True)
class Sensors:
    tracks: tuple
    local: tuple
    energy: int
    symbol: object


class Habitat(Island):
    def __init__(self,seed):
        super().__init__(seed,False)
        self.seed=seed
        self.rng=random.Random(seed+32100)
        self.owner=self.rng.randrange(3)
        self.offset=self.rng.randrange(4)
        self.order=[START,*sorted(self.sources-{START})]
        self.tracks=self.rng.sample(sorted(self.cells-{START}),3)
        self.tracks[self.owner]=START

    def orientation(self):
        return (self.offset+2*(self.time//137))%4

    def offline(self):
        return None if self.time<110 else self.order[((self.time-110)//105)%3]

    def signal(self,p):
        fixed=self.signals[p]
        if fixed is None:
            return None
        return (fixed+(self.time//91))%3

    def read(self,symbol=None):
        p=self.position
        local=tuple((move(p,i) in self.cells,move(p,i) in self.signals) for i in range(4))
        return Sensors(tuple(self.tracks),local+((True,p in self.signals),),self.energy,symbol)

    def step(self,key):
        if self.energy<=0:
            raise ValueError('Energy exhausted')
        self.energy-=1
        symbol=None
        if key==4:
            p=self.position
            if p in self.signals:
                fixed=self.signal(p)
                key=self.seed*10000+p[0]*H+p[1]
                symbol=random.Random((key<<40)+self.time).randrange(3) if fixed is None else fixed
                if p in self.sources:
                    if p!=self.offline():
                        self.energy=CAPACITY
                        self.recharges+=1
                    else:
                        self.failures+=1
        else:
            candidate=move(self.position,key+self.orientation())
            if candidate in self.cells:
                self.position=candidate
        for i,p in enumerate(self.tracks):
            if i==self.owner:
                self.tracks[i]=self.position
            else:
                q=move(p,self.rng.randrange(4))
                if q in self.cells:
                    self.tracks[i]=q
        self.time+=1
        return self.read(symbol)


class Mind(Agent):
    motor_rate=.12
    reserve_scale=1.
    curiosity=8.
    retry=50
    verification=55

    def inspection_value(self,point):
        return 12.

    def __init__(self,seed,mode):
        super().__init__(seed,'adaptive')
        self.policy=mode
        self.hypotheses={(i,k) for i in range(3) for k in range(4)}
        self.body=None
        self.rotation=None
        self.motor=Predictor(self.motor_rate)
        self.reorientations=0
        self.rotation_pending=False
        self.refreshed=0
        self.verified={}
        self.previous_frame=None
        self.command=None
        self.frame=0
        self.tested={}
        self.recoveries=0
        self.goal=Goal('probe',None,0)
        self.surprise=0
        self.plan_costs=[]

    def calibrate(self,rotation):
        if self.rotation is not None and self.rotation!=rotation:
            self.reorientations+=1
        self.rotation=rotation
        # Replay the inferred rigid rotation as a motor map for two spike outputs.
        self.motor=Predictor(self.motor_rate)
        for k in range(4):
            for axis,d in enumerate(DIRECTIONS[(k+rotation)%4]):
                for _ in range(10):
                    self.motor.learn((k,axis),d)

    def infer(self,obs):
        prev=self.previous_frame
        if prev is None or self.command==4:
            return
        key=self.command
        if self.body is None:
            possible=set()
            for i,k in self.hypotheses:
                direction=(key+k)%4
                p=prev.tracks[i]
                expected=move(p,direction) if prev.local[direction][0] else p
                if expected==obs.tracks[i]:
                    possible.add((i,k))
            self.hypotheses=possible or {(i,k) for i in range(3) for k in range(4)}
            if len(self.hypotheses)==1:
                self.body,k=next(iter(self.hypotheses))
                self.calibrate(k)
            return
        p=prev.tracks[self.body]
        direction=(key+self.rotation)%4
        expected=move(p,direction) if prev.local[direction][0] else p
        current=obs.tracks[self.body]
        if current!=expected:
            self.surprise+=1
            if self.policy!='frozen_motor':
                if current!=p:
                    measured=DIRECTIONS.index((current[0]-p[0],current[1]-p[1]))
                    self.calibrate((measured-key)%4)
                else:
                    # An unexpected blocked move requires an informative motion probe.
                    self.rotation_pending=True

    def perceive(self,obs):
        pending=self.rotation_pending
        prev=self.previous_frame
        if pending and self.body is not None:
            p=prev.tracks[self.body]
            q=obs.tracks[self.body]
            if p!=q:
                measured=DIRECTIONS.index((q[0]-p[0],q[1]-p[1]))
                self.calibrate((measured-self.command)%4)
                self.rotation_pending=False
        else:
            self.infer(obs)
        self.previous_frame=obs
        if self.body is None:
            return
        p=obs.tracks[self.body]
        visible=[(p,*obs.local[4])]
        for i in range(4):
            if move(p,i) in adjacent(p):
                visible.append((move(p,i),*obs.local[i]))
        view=Observation(p,obs.energy,tuple(visible),obs.symbol)
        if self.policy=='erase_all':
            for q,last in list(self.verified.items()):
                if self.frame-last>=65:
                    self.signals[q]=Channel(3)
                    self.refreshed+=1
                    del self.verified[q]
        if obs.symbol is not None and self.policy not in ('stale_signals','erase_all'):
            # Only replace a confident fixed-symbol belief after a contradiction.
            c=self.signals.get(p)
            if c and c.noise<.05 and c.symbol!=obs.symbol:
                self.signals[p]=Channel(3)
                self.refreshed+=1
        known_bad=p in self.failed
        super().update(view)
        self.view=view
        if obs.symbol is not None:
            self.verified.setdefault(p,self.frame)
            self.tested[p]=self.frame
            if p in self.supplies:
                self.failed.discard(p)
                if known_bad:
                    self.recoveries+=1

    def decide(self):
        if self.body is None or self.rotation_pending:
            self.goal=Goal('probe',None,0)
            self.path=()
            self.command=self.rng.randrange(4)
            return self.command
        p=self.view.position
        paths=self.paths(p)
        costs=sorted((len(paths[q]),q) for q in self.supplies)
        # Simulate arriving at each candidate and needing to reach a backup.
        self.plan_costs=[]
        for d,q in costs:
            onward=self.paths(q)
            escape=min((len(onward[r]) for r in self.supplies if r!=q),
                       default=max(map(len,onward.values())))
            self.plan_costs.append((d+1+escape+1,q))
        self.reserve=0
        if costs:
            self.reserve=min(22,round(self.reserve_scale*(self.plan_costs[0][0]-costs[0][0]+4)))
        if self.policy=='no_reserve':
            self.reserve=1
        urgent=costs and self.view.energy<=costs[0][0]+self.reserve
        options=[Goal('restore',q,(100 if urgent else .02)-d*.1) for d,q in costs]
        for q,c in self.signals.items():
            d=len(paths[q])
            age=self.frame-self.tested.get(q,0)
            if q in self.failed:
                if self.policy!='no_refresh' and (age>=self.retry or (not costs and age>=12)):
                    options.append(Goal('recheck',q,8/(1+.18*d)))
                continue
            if not c.n and (q not in self.tested or self.policy!="no_curiosity"):
                options.append(Goal('inspect',q,self.inspection_value(q)/(1+.22*d)))
            elif self.policy not in ('no_curiosity','stale_signals','erase_all') and age>=self.verification:
                options.append(Goal('verify',q,(4 if c.noise<.05 else 1.5)/(1+.22*d)))
            elif self.policy!='no_curiosity' and c.bonus('info')>.02:
                options.append(Goal('learn',q,self.curiosity*c.bonus('info')/(1+.22*d)))
        for q in sorted(self.cells-self.visited):
            unknown=sum(r not in self.seen for r in adjacent(q))
            if unknown:
                options.append(Goal('map',q,(1+unknown)/(1+.32*len(paths[q]))))
        if not options:
            # No viable supply or frontier remains. Continue moving while waiting.
            options=[Goal('wait',q,1) for q in adjacent(p) if q in self.cells]
        self.goal=max(options,key=lambda a:(a.priority,-a.target[0],-a.target[1]))
        self.path=paths[self.goal.target]
        if not self.path:
            self.command=4
        else:
            dx,dy=self.path[0][0]-p[0],self.path[0][1]-p[1]
            def error(k):
                return abs(self.motor.predict((k,0))-dx)+abs(self.motor.predict((k,1))-dy)
            self.command=min(range(4),key=error)
        return self.command


class Session:
    def __init__(self,seed,mode='integrated'):
        self.world=Habitat(seed)
        self.mind=Mind(seed,mode)
        self.mind.perceive(self.world.read())
        self.identified_at=None
        self.correct=0
        self.recognition_sum=0

    def step(self):
        w,m=self.world,self.mind
        key=m.decide()
        if m.body==w.owner and m.rotation==w.orientation():
            self.correct+=1

        obs=w.step(key)
        m.frame+=1
        m.perceive(obs)
        self.recognition_sum+=self.recognized()
        if m.body==w.owner and self.identified_at is None:
            self.identified_at=w.time

    def recognized(self):
        w,m=self.world,self.mind
        return sum((c.noise>.5 if w.signal(p) is None else
                    c.noise<.5 and c.symbol==w.signal(p)) for p,c in m.signals.items())

    def metrics(self):
        w,m=self.world,self.mind
        learned=self.recognized()
        return [w.seed,m.policy,w.time,int(w.energy>0),self.identified_at,self.correct/max(1,w.time),
                len(m.visited)/len(w.cells),learned,w.recharges,w.failures,m.reorientations,m.recoveries,self.recognition_sum/max(1,w.time)]


def benchmark():
    rows=[]
    for mode in MODES:
        batch=[]
        for seed in range(700,750):
            session=Session(seed,mode)
            while session.world.time<HORIZON and session.world.energy>0:
                session.step()
            batch.append(session.metrics())
        rows+=batch
        print(mode,[round(mean(row[i] for row in batch if row[i] is not None),3) for i in range(2,13)],flush=True)
    with open(ROOT/'organism.csv','w',newline='') as f:
        csv.writer(f).writerows([['seed','mode','steps','survived','body_step','joint_accuracy','coverage',
             'identified','charges','failed_visits','motor_changes','recovered_stations','mean_recognized'],*rows])


def tuples(value):
    return tuple(map(tuples,value)) if isinstance(value,list) else value


def checkpoint(session,path=SAVE):
    """Save the state at a decision boundary. Rebuild static terrain from its seed."""
    w,m=session.world,session.mind
    state=dict(version=1,seed=w.seed,policy=m.policy,world={
        k:getattr(w,k) for k in ('position','energy','time','tracks','recharges','failures')},
        totals=[session.identified_at,session.correct,session.recognition_sum],
        rng=w.rng.getstate(),motor_rng=m.rng.getstate(),spikes=m.motor.spikes,
        status={k:getattr(m,k) for k in ('body','rotation','rotation_pending','frame','command',
            'surprise','reorientations','previous','recoveries','revisions','reserve','refreshed')},
        sets={k:sorted(getattr(m,k)) for k in ('cells','seen','visited','supplies','failed','hypotheses')},
        signals=[[q,c.symbol,c.noise,c.n] for q,c in m.signals.items()],
        tested=list(m.tested.items()),verified=list(m.verified.items()),
        symbol=m.previous_frame.symbol,goal=[m.goal.kind,m.goal.target,m.goal.priority],path=m.path)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(state,separators=(',',':')))
    temp.replace(path)


def restore(path=SAVE):
    obj=json.loads(path.read_text())
    if obj['version']!=1:
        raise ValueError('Unsupported checkpoint format')
    s=Session(obj['seed'],obj['policy'])
    w,m=s.world,s.mind
    for k,v in obj['world'].items():
        setattr(w,k,list(tuples(v)) if k=='tracks' else tuples(v))
    s.identified_at,s.correct,s.recognition_sum=obj['totals']
    w.rng.setstate(tuples(obj['rng']))
    m.rng.setstate(tuples(obj['motor_rng']))
    for k,v in obj['status'].items():
        setattr(m,k,v)
    for k,v in obj['sets'].items():
        setattr(m,k,set(tuples(v)))
    for q,symbol,noise,n in obj['signals']:
        c=Channel(3)
        c.symbol,c.noise,c.n=symbol,noise,n
        m.signals[tuple(q)]=c
    m.verified=dict(tuples(obj['verified']))
    m.tested=dict(tuples(obj['tested']))
    m.previous_frame=w.read(obj['symbol'])
    m.goal=Goal(*tuples(obj['goal']))
    m.path=tuples(obj['path'])
    if m.body is not None:
        m.calibrate(m.rotation)
        m.view=Observation(m.previous_frame.tracks[m.body],w.energy,(),obj['symbol'])
    m.motor.spikes=obj['spikes']
    return s


def panel(screen,session,paused):
    w,m=session.world,session.mind
    screen.fill(BG)
    def text(x,y,msg,color=INK,pt=23):
        screen.blit(pg.font.Font(None,pt).render(msg,True,color),(x,y))
    text(28,23,'20   /   LIVING ISLAND',MINT,33)
    text(605,26,f'MAP {w.seed}     AGE {w.time}',GOLD,25)
    text(28,79,'Remembered terrain',INK,26)
    text(317,81,f'Visited {len(m.visited)} cells',MUTED)
    def cell(q):
        return pg.Rect(27+q[0]*50,121+q[1]*50,46,46)
    for x in range(W):
        for y in range(H):
            q=(x,y)
            r=cell(q)
            shade=(36,67,81) if q in m.visited else (39,46,65) if q in m.cells else (23,30,46)
            pg.draw.rect(screen,shade,r,border_radius=6)
            if q in m.seen and q not in m.cells:
                pg.draw.line(screen,(78,92,111),r.topleft,r.bottomright,3)
                pg.draw.line(screen,(78,92,111),r.topright,r.bottomleft,3)
            if q in m.signals:
                color=MINT if q in m.supplies else (247,109,121) if q in m.failed else GOLD
                pg.draw.circle(screen,color,r.center,16,2)
                c=m.signals[q]
                label='+' if q in m.supplies else 'X' if q in m.failed else (
                    '?' if not c.n else '~' if c.noise>.5 else str(c.symbol))
                msg=pg.font.Font(None,23).render(label,True,color)
                screen.blit(msg,msg.get_rect(center=r.center))
    if m.goal.target is not None:
        pg.draw.rect(screen,GOLD,cell(m.goal.target),3,border_radius=5)
    for q in m.path[1:-1]:
        pg.draw.circle(screen,(104,174,248),cell(q).center,4)
    for i,q in enumerate(w.tracks):
        center=cell(q).center
        pg.draw.circle(screen,(122,180,255) if m.body==i else MUTED,center,9)
        text(center[0]-4,center[1]-7,str(i+1),BG,18)
    pg.draw.rect(screen,(25,37,54),(600,111,349,454),border_radius=16)
    text(623,132,'POLICY    '+m.policy.upper(),MUTED)
    text(623,176,f'Energy  {w.energy} / {CAPACITY}',INK,26)
    text(803,178,f'Reserve {m.reserve}',GOLD)
    pg.draw.rect(screen,(44,58,74),(623,211,300,10))
    pg.draw.rect(screen,MINT if w.energy>m.reserve else GOLD,(623,211,round(300*w.energy/CAPACITY),10))
    text(623,252,'Last intent',MUTED)
    text(623,277,m.goal.kind.upper()+'   '+str(m.goal.target or ''),GOLD,27)
    identity='?' if m.body is None else str(m.body+1)
    text(623,329,f'Inferred body     {identity} of 3')
    text(623,362,f'Motor remaps     {m.reorientations}')
    text(623,395,f'Known sources   {len(m.supplies)}')
    text(623,428,f'Rediscoveries    {m.recoveries}')
    text(623,461,f'Belief resets      {m.refreshed}')
    status='ENERGY DEPLETED' if not w.energy else 'PAUSED' if paused else 'LIVE'
    text(623,512,status,MINT if w.energy else GOLD)
    text(28,597,'Blue   inferred body      +   supply      X   failed      ~   variable signal      Gold   destination',MUTED)
    text(28,649,'SPACE   pause     S   save     ESC   exit     RIGHT   new map     M   policy',INK)
    text(28,683,'New maps and policy comparisons run separately. Press S to replace your saved run.',GOLD,21)


def demo():
    screen=pg.display.set_mode((980,728))
    pg.display.set_caption('NeuroCatch 20 | Living island')
    session=restore() if SAVE.exists() else Session(700)
    paused=alternate=False
    while True:
        for e in pg.event.get():
            if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                if not alternate:
                    checkpoint(session,SAVE)
                return
            if e.type==pg.KEYDOWN:
                if e.key==pg.K_SPACE:
                    paused=not paused
                elif e.key==pg.K_s:
                    checkpoint(session,SAVE)
                    alternate=False
                elif e.key in (pg.K_RIGHT,pg.K_m):
                    if not alternate:
                        checkpoint(session,SAVE)
                    idx=MODES.index(session.mind.policy)
                    mode=MODES[(idx+1)%len(MODES)] if e.key==pg.K_m else MODES[idx]
                    session=Session(session.world.seed+int(e.key==pg.K_RIGHT),mode)
                    alternate=True
        if not paused and session.world.energy:
            session.step()
            if not alternate and (session.world.time%50==0 or not session.world.energy):
                checkpoint(session,SAVE)
        panel(screen,session,paused)
        pg.display.flip()
        g.clock.tick(9)


if __name__=='__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
