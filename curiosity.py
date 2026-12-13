"""Experiment 11: separate reducible uncertainty from unpredictable outcomes."""
import csv
import math
import random
from statistics import mean
from integrated import ACTIONS, Agent, Memory, ROOT, episode, pg, save, watch

MEMORY = ROOT/'curiosity_memory.json'


class Channel:
    """Bayesian mixture of a fixed symbol and independent uniform draws."""

    def __init__(self, size):
        self.size = size
        self.symbol = None
        self.noise = 0.5
        self.n = 0

    def observe(self, outcome):
        if not 0 <= outcome < self.size:
            raise ValueError('symbol outside alphabet')
        if self.n and self.symbol != outcome:
            self.noise = 1.
        elif self.n:
            self.noise /= self.noise + self.size*(1-self.noise)
        self.symbol = outcome
        self.n += 1

    def entropy(self):
        if not self.n:
            return math.log(self.size)
        other = self.noise/self.size
        match = 1-self.noise+other
        return -match*math.log(match)-(self.size-1)*other*math.log(other) if other else 0.

    def bonus(self, mode):
        if mode=='entropy':
            return self.entropy()
        if mode=='info':
            return max(0.,self.entropy()-self.noise*math.log(self.size))
        return 0.


def laboratory(seed,mode,jitter=0.):
    # Sixteen channels are available immediately. Eight more appear halfway.
    env=random.Random(seed)
    rng=random.Random(seed+7100)
    kinds=[]
    for _ in range(3):
        block=[None]*4+[env.randrange(3) for _ in range(4)]
        env.shuffle(block)
        kinds.extend(block)
    streams=[random.Random(seed*100+i) for i in range(24)]
    channels=[Channel(3) for _ in kinds]
    counts=[0]*4
    probes=noisy=0
    for t in range(240):
        active=16 if t<120 else 24
        if mode=='random':
            choice=rng.randrange(active+1)
        else:
            # The final action rests, avoiding the sampling cost.
            scores=[c.bonus(mode)-0.05 for c in channels[:active]]+[0.]
            choice=rng.choice([i for i,v in enumerate(scores) if v==max(scores)])
        if choice==active:
            continue
        probes+=1
        counts[t//60]+=1
        symbol=kinds[choice]
        if symbol is None:
            noisy+=1
            symbol=streams[choice].randrange(3)
        elif jitter and streams[choice].random()<jitter:
            symbol=(symbol+streams[choice].randrange(1,3))%3
        channels[choice].observe(symbol)
    correct=sum((c.noise>0.5 if truth is None else c.noise<0.5 and c.symbol==truth)
                for c,truth in zip(channels,kinds))
    return [mode,seed,probes,noisy,correct/24,*counts]


class Curious(Agent):
    def __init__(self,memory,seed,mode):
        super().__init__(memory,seed,mode)
        self.channels={a:Channel(3) for a in ACTIONS}
        self.overrides=0
        self.choices=0
        self.peak=0.

    def sense(self,screen):
        previous=self.owner
        old_x=previous.rect.centerx if previous else None
        resets=self.changes
        super().sense(screen)
        if resets!=self.changes:
            self.channels={a:Channel(3) for a in ACTIONS}
        elif previous is not None and previous is self.owner:
            dx=self.owner.rect.centerx-old_x
            # Exclude observations clipped by the visible edge.
            if self.owner.rect.left>1 and self.owner.rect.right<screen.get_width()-1:
                self.channels[self.action].observe(1+int(dx>0)-int(dx<0))

    def probe(self):
        return self.mode=='epsilon' and super().probe()

    def select(self,values,informative):
        if self.mode=='epsilon':
            return super().select(values,informative)
        if not informative:
            values=dict.fromkeys(ACTIONS,0.)
        self.choices+=1
        bonuses={a:c.bonus(self.mode) for a,c in self.channels.items()}
        self.peak=max(bonuses.values())
        # Same tie breaking and utility scale in all three non-epsilon policies.
        tie={a:self.rng.random()*1e-10 for a in ACTIONS}
        practical=max(ACTIONS,key=lambda a:values[a]+tie[a])
        selected=max(ACTIONS,key=lambda a:values[a]+0.18*bonuses[a]+tie[a])
        self.overrides+=int(selected!=practical)
        return selected

    def diagnostic(self):
        return f'Info {self.peak:.3f} nats    Exploration choices {self.overrides}'


def lab_benchmark():
    lab=[]
    for mode in ('random','entropy','info'):
        batch=[laboratory(seed,mode) for seed in range(100)]
        lab.extend(batch)
        print(mode,[round(mean(r[i] for r in batch),4) for i in range(2,9)],flush=True)
    with open(ROOT/'curiosity_lab.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','probes','noise_probes','identified_fraction',
                                  'first','late','new_channels','end'],*lab])
    stress=[laboratory(seed,'info',0.05) for seed in range(100)]
    with open(ROOT/'curiosity_stress.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','probes','noise_probes','identified_fraction',
                                  'first','late','new_channels','end'],*stress])
    print('5% jitter',mean(r[4] for r in stress))


def benchmark():
    lab_benchmark()
    rows=[]
    for mode in ('info','greedy','entropy','epsilon'):
        batch=[]
        for seed in range(1100,1110):
            agent=Curious(Memory(),seed,mode)
            row,_=episode(seed,mode,agent.memory,agent_factory=lambda *_:agent)
            batch.append(row+[agent.overrides,agent.choices])
        print(mode,[round(mean(r[i] for r in batch),3) for i in range(2,12)],flush=True)
        rows.extend(batch)
    with open(ROOT/'curiosity.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','frames','score','post_switch','hits','body_accuracy',
                                  'body_and_sign','regulation_rms','resets','overrides','compared'],*rows])


if __name__=='__main__':
    if watch:
        pg.display.set_caption('NeuroCatch 11 | Information seeking')
        memory=Memory.load(MEMORY)
        for _ in range(30):
            _,stopped=episode(12000+memory.games,'info',memory,True,agent_factory=Curious)
            save(vars(memory),MEMORY)
            if stopped:
                break
    else:
        benchmark()
    pg.quit()
