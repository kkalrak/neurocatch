"""Experiment 12: online precision, robust change detection and context recall."""
import csv
import math
import random
from dataclasses import dataclass
from statistics import mean, median
from curiosity import Curious
from integrated import ROOT, Memory, Input, display, render, g, pg, save, watch
from spikes import Predictor

MEMORY=ROOT/'meta_memory.json'
MODES=('fixed_rate','adaptive','fast','gate_only','recall')


@dataclass
class Estimate:
    mu: float
    variance: float = 1.
    count: int = 1
    last: int = 0

    @property
    def precision(self):
        return 1/max(.25,self.variance)


class Tracker:
    """A scalar prediction per regime. No regime labels or switch times are inputs."""
    def __init__(self,mode):
        self.mode=mode
        self.active=None
        self.archive=[]
        self.pending=[]
        self.t=self.switches=self.reuses=self.expired=0
        self.alpha=0.

    def update(self,x):
        self.t+=1
        for item in self.archive.copy():
            if self.t-item.last>350:
                self.archive.remove(item)
                self.expired+=1
        if self.active is None:
            self.active=Estimate(x,last=self.t)
            self.alpha=1.
            return x
        obj=self.active
        err=x-obj.mu
        if self.mode=='fixed_rate':
            self.alpha=.15
        elif abs(err)*math.sqrt(obj.precision)>3.5:
            if self.pending and (self.pending[-1]-obj.mu)*err<0:
                self.pending.clear()
            self.pending.append(x)
            self.alpha=0.
            if self.mode in ('recall','gate_only') and len(self.pending)>=2:
                choices=[e for e in self.archive if all(
                    abs(v-e.mu)*math.sqrt(e.precision)<2.5 for v in self.pending[-2:])]
                if choices:
                    chosen=min(choices,key=lambda e:abs(e.mu-mean(self.pending[-2:])))
                    self.archive.remove(chosen)
                    if self.mode=='gate_only':
                        return self.activate(Estimate(mean(self.pending[-2:])))
                    self.reuses+=1
                    return self.activate(chosen)
            if len(self.pending)>=(2 if self.mode=='fast' else 3):
                return self.activate(Estimate(median(self.pending)))
            return obj.mu
        else:
            self.pending.clear()
            self.alpha=max(.015,min(.45,1/(obj.count+1)+.035*obj.precision))
        obj.mu+=self.alpha*err
        obj.variance=.92*obj.variance+.08*err*err
        obj.count+=1
        obj.last=self.t
        return obj.mu

    def activate(self,estimate):
        if self.mode in ('recall','gate_only'):
            self.active.last=self.t
            self.archive.append(self.active)
            # Evict the least supported context at capacity.
            if len(self.archive)>4:
                self.archive.remove(min(self.archive,key=lambda e:e.count*e.precision))
                self.expired+=1
        self.switches+=1
        self.pending.clear()
        self.active=estimate
        estimate.last=self.t
        self.alpha=1.
        return estimate.mu


def lab(seed,mode):
    rng=random.Random(seed)
    tracker=Tracker(mode)
    rows=[]
    for label,truth,sd in [('A',6,.4),('noisy_A',6,1.5),('B',-6,.4),('return_A',6,.4)]:
        errors=[]
        rates=[]
        before=tracker.switches
        for t in range(80):
            x=truth+rng.gauss(0,sd)
            if t in (32,62):
                x+=rng.choice((-1,1))*10
            prediction=tracker.active.mu if tracker.active else 0.
            errors.append(abs(prediction-truth))
            tracker.update(x)
            rates.append(tracker.alpha)
        rows.append([seed,mode,label,mean(errors),mean(errors[:10]),mean(rates[10:]),
                     tracker.switches-before,tracker.reuses])
    return rows


class MetaAgent(Curious):
    def __init__(self,mem,seed,mode):
        super().__init__(mem,seed,'info')
        self.tracker=Tracker(mode)
        self.motor_sign=0

    def update_motor(self,old,candidate,tracks):
        sample=None
        if self.owner not in tracks:
            self.owner=None
        if self.owner is not None and self.action:
            r=self.owner.rect
            if r.left>1 and r.right<479:
                sample=(r.centerx-old[self.owner].centerx)*self.action
        elif self.owner is None and candidate is not None:
            _,slope=candidate.effect()
            if abs(slope)>.5:
                self.owner=candidate
                sample=slope
        if sample is None:
            return
        self.gain=self.tracker.update(sample)
        sign=1 if self.gain>0 else -1
        if sign!=self.motor_sign:
            self.changes+=int(self.motor_sign!=0)
            self.motor_sign=sign
            # Encode the fitted signed linear map into the spiking readout.
            self.motor=Predictor()
            for a in (-1,0,1):
                for _ in range(10):
                    self.motor.learn(('motor',a),sign*a)

    def probe(self):
        return bool(self.tracker.pending) or self.rng.random()<.04

    def diagnostic(self):
        t=self.tracker
        prec=t.active.precision if t.active else 0
        return f'Rate {t.alpha:.2f}   Precision {prec:.2f}   Recall {t.reuses}'


def play(seed,mode,mem,show=False):
    random.seed(seed)
    bridge=Input()
    game=g.Game(bridge)
    agent=MetaAgent(mem,seed,mode)
    move=game.player.move
    game.player.move=lambda a:move(-a if 400<game.frame<=800 else a)
    recovered=[None,None]
    sign_hits=0
    stopped=False
    score_at_return=None
    for i in range(1,1201):
        bridge.action=agent.choose(render(game))
        # Evaluate the mapping inferred from the previous transition.
        reverse=401<i<=801
        ok=agent.owner and agent.owner.rect.collidepoint(game.player.x,game.player.y) and (
            agent.gain*(-1 if reverse else 1)>0)
        if ok:
            sign_hits+=1
            for j,start in enumerate((401,801)):
                if start<i<=start+400 and recovered[j] is None:
                    recovered[j]=i-start
        if show and not display(agent):
            stopped=True
            break
        _,done=game.step()
        if i==800:
            score_at_return=game.score
        if done:
            break
    mem.rest()
    return [seed,mode,i,game.score,3-game.player.lives,sign_hits/i,*recovered,
            agent.tracker.reuses,game.score-score_at_return if score_at_return is not None else None],stopped


def benchmark():
    rows=[row for seed in range(100) for mode in MODES for row in lab(seed,mode)]
    with open(ROOT/'meta_lab.csv','w',newline='') as f:
        csv.writer(f).writerows([['seed','mode','phase','mae','first10_mae','mean_rate','switches','recalls_total'],*rows])
    for mode in MODES:
        for label in ('A','noisy_A','B','return_A'):
            subset=[r for r in rows if r[1:3]==[mode,label]]
            print(mode,label,[round(mean(r[i] for r in subset),4) for i in range(3,8)],flush=True)
    games=[]
    for mode in MODES:
        batch=[play(seed,mode,Memory())[0] for seed in range(1400,1410)]
        games.extend(batch)
        print(mode,[round(mean(r[i] for r in batch if r[i] is not None),3) for i in range(2,10)],flush=True)
    with open(ROOT/'meta.csv','w',newline='') as f:
        csv.writer(f).writerows([['seed','mode','frames','score','damage','body_sign','flip_delay','return_delay','recalls','after_return'],*games])


if __name__=='__main__':
    if watch:
        pg.display.set_caption('NeuroCatch 12 | Adaptive memory')
        mem=Memory.load(MEMORY)
        for _ in range(30):
            _,stop=play(15000+mem.games,'recall',mem,True)
            save(vars(mem),MEMORY)
            if stop:
                break
    else:
        benchmark()
    pg.quit()
