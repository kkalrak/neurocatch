"""Experiment 21: replicated selection trials in isolated copies of a changing island."""
import csv
import random
from dataclasses import dataclass,astuple
from statistics import mean
from organism import Habitat, Mind, Session, START, ROOT, pg, g, watch, BG, INK, MINT, MUTED, GOLD

N=8
GENERATIONS=9
HORIZON=300
LIMITS=((.15,1.65),(.2,18.),(10.,100.),(20.,130.),(.03,.24))
POLICIES=('drift','selection','inherit')
REPLICATES=6


@dataclass(frozen=True)
class Traits:
    reserve: float
    curiosity: float
    retry: float
    verify: float
    rate: float

    @classmethod
    def sample(cls,rng):
        return cls(*(rng.uniform(low,high) for low,high in LIMITS))

    def mutate(self,rng):
        values=[]
        for value,(low,high) in zip(astuple(self),LIMITS):
            if rng.random()<.4:
                value+=rng.gauss(0,(high-low)*.10)
            values.append(min(high,max(low,value)))
        return Traits(*values)


@dataclass(frozen=True)
class Member:
    traits: Traits
    home: int=-1
    hints: frozenset=frozenset()
    parent: int=-1


class Season(Habitat):
    def __init__(self,seed,fast):
        super().__init__(seed)
        self.fast=fast

    def offline(self):
        if not self.fast:
            return super().offline()
        return None if self.time<70 else self.order[((self.time-70)//64)%3]


class Descendant(Mind):
    def __init__(self,seed,member):
        t=member.traits
        self.motor_rate=t.rate
        self.reserve_scale=t.reserve
        self.curiosity=t.curiosity
        self.retry=round(t.retry)
        self.verification=round(t.verify)
        self.hints=member.hints if seed==member.home else frozenset()
        super().__init__(seed,'integrated')

    def inspection_value(self,point):
        # Parent reports are only hints. A child must verify the station itself.
        return 28. if point in self.hints else 12.


class Life(Session):
    def __init__(self,seed,member,fast):
        self.world=Season(seed,fast)
        self.mind=Descendant(seed,member)
        self.mind.perceive(self.world.read())
        self.identified_at=None
        self.correct=self.recognition_sum=0
        self.first_backup=None

    def step(self):
        super().step()
        if self.first_backup is None and self.mind.supplies-{START}:
            self.first_backup=self.world.time

    def result(self):
        w,m=self.world,self.mind
        live=int(w.energy>0 and w.time==HORIZON)
        coverage=len(m.visited)/len(w.cells)
        information=self.recognition_sum/(12*HORIZON)
        fitness=.60*w.time/HORIZON+.20*live+.10*coverage+.10*information
        return [live,w.time,coverage,information,fitness,self.first_backup,len(m.hints)]


def founders(rep):
    rng=random.Random(52000+rep)
    return [Member(Traits.sample(rng)) for _ in range(N)]


def island(rep,generation):
    return 8000+rep*10+generation//3


def cohort(pop,seed,fast):
    return [Life(seed,member,fast) for member in pop]


def tick(group):
    for life in group:
        if life.world.time<HORIZON and life.world.energy:
            life.step()
    return any(l.world.energy and l.world.time<HORIZON for l in group)


def finish(group):
    while tick(group):
        pass
    return group


def reproduce(pop,group,rep,generation,policy):
    scores=[l.result()[4] for l in group]
    offspring=[]
    for i in range(N):
        rng=random.Random(71000+rep*1000+generation*20+i)
        contestants=rng.sample(range(N),3)
        winner=contestants[0] if policy=='drift' else max(contestants,key=scores.__getitem__)
        parent=group[winner]
        hints=frozenset(parent.mind.supplies|parent.mind.failed) if policy=='inherit' else frozenset()
        offspring.append(Member(pop[winner].traits.mutate(rng),parent.world.seed,hints,winner))
    return offspring


def rows(group,pop,rep,policy,generation,phase,fast):
    return [[rep,policy,generation,phase,int(fast),life.world.seed,i,member.parent,
             *astuple(member.traits),*life.result()] for i,(life,member) in enumerate(zip(group,pop))]


HEADER=['rep','policy','generation','phase','fast','map','member','parent','reserve','curiosity',
        'retry','verify','learning_rate','survived','steps','coverage','knowledge','fitness','backup_step','hints']


def benchmark():
    data=[]
    for rep in range(REPLICATES):
        for policy in ('founders',*POLICIES):
            pop=founders(rep)
            if policy!='founders':
                for generation in range(GENERATIONS):
                    fast=generation>=GENERATIONS//2
                    group=finish(cohort(pop,island(rep,generation),fast))
                    data.extend(rows(group,pop,rep,policy,generation,'train',fast))
                    pop=reproduce(pop,group,rep,generation,policy)
            # Matched holdout terrains. No parent hint is valid on a new map.
            for j in range(4):
                seed=20000+rep*10+j
                fast=j>=2
                group=finish(cohort(pop,seed,fast))
                data.extend(rows(group,pop,rep,policy,0 if policy=='founders' else GENERATIONS,'test',fast))
        print('replicate',rep,flush=True)
    with open(ROOT/'evolve.csv','w',newline='') as f:
        csv.writer(f).writerows([HEADER,*data])
    for policy in ('founders',*POLICIES):
        for fast in (0,1):
            batch=[r for r in data if r[1]==policy and r[3]=='test' and r[4]==fast]
            print(policy,fast,[round(mean(r[j] for r in batch),4) for j in range(8,18)],flush=True)



def twin_benchmark():
    # Same traits, map and random events. Only the parent's station hints differ.
    data=[]
    for rep in range(REPLICATES):
        pop=founders(rep)
        for generation in range(GENERATIONS):
            seed=island(rep,generation)
            fast=generation>=GENERATIONS//2
            group=finish(cohort(pop,seed,fast))
            if generation%3:
                for i,(member,life) in enumerate(zip(pop,group)):
                    if life.mind.hints:
                        twin=finish([Life(seed,Member(member.traits),fast)])[0]
                        data.append([rep,generation,i,seed,len(life.mind.hints),
                                     *life.result()[:6],*twin.result()[:6]])
            pop=reproduce(pop,group,rep,generation,'inherit')
    with open(ROOT/'evolve_twins.csv','w',newline='') as f:
        csv.writer(f).writerows([['rep','generation','member','map','hints',
            *('with_'+s for s in HEADER[13:19]),*('without_'+s for s in HEADER[13:19])],*data])
    print('pairs',len(data),[round(mean(row[j] for row in data),4) for j in (5,6,9,11,12,15)])


SIZE=(1000,650)


def panel(screen,group,generation,policy,paused):
    screen.fill(BG)
    def label(x,y,msg,color=INK,size=22):
        screen.blit(pg.font.Font(None,size).render(msg,True,color),(x,y))
    world=group[0].world
    test=generation==GENERATIONS
    label(24,20,'NEUROCATCH   /   21',MINT,28)
    label(282,20,'NEW MAP' if test else f'GENERATION   {generation+1} / {GENERATIONS}',INK,28)
    label(580,20,policy.upper(),GOLD,28)
    label(815,20,'PAUSED' if paused else f'ALIVE   {sum(bool(l.world.energy) for l in group)} / 8',INK,28)
    label(24,56,f'Island {world.seed}     |     {"Fast" if world.fast else "Normal"} outages     |     Step {max(l.world.time for l in group)} / {HORIZON}',MUTED)
    label(562,56,'Blue body      Green supply      Gold parent hint',MUTED)
    for i,life in enumerate(group):
        x,y=24+240*(i%4),94+250*(i//4)
        w,m=life.world,life.mind
        pg.draw.rect(screen,(25,37,54),(x,y,230,238),border_radius=14)
        label(x+17,y+11,f'#{i+1}     Energy {w.energy:02d}',MINT if w.energy else GOLD)
        label(x+165,y+11,f'{life.result()[4]:.2f}',INK)
        for a,b in w.cells:
            q=a,b
            rect=pg.Rect(x+22+a*17,y+41+b*17,15,15)
            pg.draw.rect(screen,(49,88,103) if q in m.visited else (36,49,70),rect, border_radius=3)
            if q in m.hints:
                pg.draw.rect(screen,GOLD,rect,1)
            if q in m.supplies:
                pg.draw.circle(screen,MINT,rect.center,4)
            if q==w.position:
                pg.draw.circle(screen,(102,165,255),rect.center,7)
        label(x+16,y+207,f'Curiosity {m.curiosity:.1f}    Rate {m.motor_rate:.2f}',MUTED,20)
    label(26,610,'SPACE   Pause       RIGHT   Skip generation       M   Change policy       R   Restart       ESC   Close')


def demo():
    screen=pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Generations')
    mode=2
    restart=True
    while True:
        skip=False
        for event in pg.event.get():
            if event.type==pg.QUIT:
                return
            if event.type==pg.KEYDOWN:
                if event.key==pg.K_ESCAPE:
                    return
                if event.key in (pg.K_r,pg.K_m):
                    mode=(mode+(event.key==pg.K_m))%len(POLICIES)
                    restart=True
                if event.key==pg.K_SPACE and not restart:
                    paused=not paused
                if event.key==pg.K_RIGHT:
                    skip=True
        if restart:
            restart=paused=False
            generation=0
            pop=founders(0)
            group=cohort(pop,island(0,0),False)
        if skip:
            finish(group)
        if skip or not paused:
            if not tick(group):
                if generation==GENERATIONS:
                    paused=True
                else:
                    pop=reproduce(pop,group,0,generation,POLICIES[mode])
                    generation+=1
                    seed=20002 if generation==GENERATIONS else island(0,generation)
                    group=cohort(pop,seed,generation>=GENERATIONS//2)
        panel(screen,group,generation,POLICIES[mode],paused)
        pg.display.flip()
        g.clock.tick(30)


if __name__=='__main__':
    if watch:
        demo()
    else:
        benchmark()
        twin_benchmark()
    pg.quit()
