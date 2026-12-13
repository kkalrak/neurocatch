"""Experiment 13: cluster visual objects by the effects of interventions."""
import csv
import math
import random
from collections import Counter
from statistics import mean
from sense import ROOT, components, g, pg, watch

KEYS=tuple(range(8))
DIRECTIONS=((0,-1),(1,0),(0,1),(-1,0))
NAMES=('UP','RIGHT','DOWN','LEFT')
BG=(16,23,36)
MINT=(96,231,193)
GOLD=(255,192,103)
INK=(232,240,251)
MUTED=(158,177,204)


class Object:
    """Only the simulator and evaluator know the complete response map."""
    def __init__(self,appearance,law,shift=False):
        self.appearance=appearance
        self.law=law
        self.shift=shift

    def frame(self,action=None,offset=0):
        screen=pg.Surface((64,64))
        screen.fill((32,23,45) if self.shift else BG)
        dx,dy=(0,0) if action is None else DIRECTIONS[(self.law[action]+offset)%4]
        cx,cy=32+dx*(11 if self.shift else 8),32+dy*(11 if self.shift else 8)
        rng=random.Random(self.appearance)
        color=rng.choice([GOLD,(172,146,255),(249,131,159)]) if self.shift else MINT
        # A connected asymmetric silhouette. Shape generation never reads the law.
        pg.draw.rect(screen,color,(cx-8,cy-7,16,14))
        for i in range(8):
            length=rng.randrange(1,9)
            pg.draw.rect(screen,color,(cx-8+i*2,cy-7-length,2,length))
            length=rng.randrange(1,9)
            pg.draw.rect(screen,color,(cx-8+i*2,cy+7,2,length))
        return screen


def image_features(frame):
    _,rects=components(frame)
    if len(rects)!=1:
        raise ValueError('Expected one visible component')
    r=rects[0]
    return r.center,pg.mask.from_surface(_keyed(frame)).count(),r.w,r.h


def _keyed(frame):
    copy=frame.copy()
    copy.set_colorkey(frame.get_at((0,0)))
    return copy


def response(before,after):
    x,y=before
    u,v=after
    if (x,y)==(u,v):
        raise ValueError('No displacement')
    return max(range(4),key=lambda i:(u-x)*DIRECTIONS[i][0]+(v-y)*DIRECTIONS[i][1])


def disagreement(a,b):
    return sum(x!=y for x,y in zip(a,b))


def mode(seq):
    return Counter(seq).most_common(1)[0][0]


class Concepts:
    def __init__(self):
        self.groups=[]
        self.examples=[]

    @staticmethod
    def center(group):
        return tuple(map(mode,zip(*group)))

    def learn(self,features,effects):
        self.examples.append((features,tuple(effects)))
        best=min(self.groups,key=lambda g:disagreement(self.center(g),effects),default=None)
        if best is not None and disagreement(self.center(best),effects)<=1:
            best.append(tuple(effects))
        else:
            self.groups.append([tuple(effects)])

    def prototypes(self):
        return [self.center(g) for g in self.groups]


def entropy(seq):
    counts=Counter(seq)
    n=sum(counts.values())
    return -sum((c/n)*math.log(c/n) for c in counts.values())


class Inference:
    def __init__(self,concepts,features,policy,seed):
        self.policy=policy
        self.rng=random.Random(seed)
        self.profiles=concepts.prototypes()
        self.observed={}
        self.nearest=min(concepts.examples,key=lambda e:math.dist(features,e[0]))[1]
        self.pooled=tuple(map(mode,zip(*(e[1] for e in concepts.examples))))

    def candidates(self):
        errors=[sum(p[k]!=v for k,v in self.observed.items()) for p in self.profiles]
        lowest=min(errors)
        return [p for p,e in zip(self.profiles,errors) if e==lowest]

    def remaining(self):
        return [k for k in KEYS if k not in self.observed]

    def probe(self):
        keys=self.remaining()
        if self.policy=='random_probe':
            return self.rng.choice(keys)
        pool=self.candidates()
        return max(keys,key=lambda k:entropy(p[k] for p in pool))

    def predict(self):
        pool=self.candidates()
        if self.policy=='appearance':
            pool=[self.nearest]
        elif self.policy=='pooled':
            pool=[self.pooled]
        return {k:mode(p[k] for p in pool) for k in self.remaining()}

    def choose(self,goal):
        votes=self.predict()
        return max(votes,key=lambda k:(votes[k]==goal,self.rng.random()))


def world(seed):
    rng=random.Random(5500+seed)
    laws=[]
    while len(laws)<12:
        row=tuple(rng.randrange(4) for _ in KEYS)
        if row not in laws:
            laws.append(row)
    train=[Object(seed*100+i,laws[i%6]) for i in range(24)]
    rng.shuffle(train)
    test=[Object(seed*100+30+i,laws[i%6],True) for i in range(12)]
    unseen=[Object(seed*100+60+i,laws[6+i%6],True) for i in range(12)]
    return train,test,unseen


def fit(objects):
    model=Concepts()
    for obj in objects:
        origin,*features=image_features(obj.frame())
        effects=[response(origin,image_features(obj.frame(a))[0]) for a in KEYS]
        model.learn(features,effects)
    return model


def distance(a,b):
    return abs(a[0]-b[0])+abs(a[1]-b[1])


def advance(pos,direction):
    return tuple(max(0,min(4,x+d)) for x,d in zip(pos,DIRECTIONS[direction]))


def navigate(pred,law,seed):
    # New task: no feedback updates, same predicted key map for all six moves.
    rng=random.Random(seed)
    goal=(rng.choice([0,4]),rng.choice([0,4]))
    # Start two tiles away on each axis, so the optimal path has length four.
    path=[(2,2)]
    used=[]
    for _ in range(6):
        if path[-1]==goal:
            break
        key=min(pred,key=lambda k:(distance(advance(path[-1],pred[k]),goal),rng.random()))
        path.append(advance(path[-1],law[key]))
        used.append(key)
    return goal,path,used


def measure(seed):
    train,known,novel=world(seed)
    model=fit(train)
    rows=[]
    for condition,objects in [('transfer',known),('noisy',known),('novel',novel)]:
        for j,obj in enumerate(objects):
            origin,*features=image_features(obj.frame())
            rng=random.Random(seed*200+j)
            # The same potential response error for each action across policies.
            offsets=[rng.randrange(1,4) if condition=='noisy' and rng.random()<.10 else 0 for _ in KEYS]
            effects=[response(origin,image_features(obj.frame(k,offsets[k]))[0]) for k in KEYS]
            for policy in ('active','random_probe','appearance','pooled'):
                agent=Inference(model,features,policy,seed*200+j)
                for n in range(3):
                    pred=agent.predict()
                    hit=mean(int(obj.law[k]==v) for k,v in pred.items())
                    # For a target drawn uniformly from all four directions,
                    # evaluate the planner on every possible goal.
                    state=agent.rng.getstate()
                    wins=mean(int(obj.law[agent.choose(goal)]==goal) for goal in range(4))
                    agent.rng.setstate(state)
                    grid_seed=seed*200+j
                    goal,path,_=navigate(pred,obj.law,grid_seed)
                    _,best,_=navigate({k:obj.law[k] for k in pred},obj.law,grid_seed)
                    rows.append([seed,condition,j,policy,n,len(model.groups),len(agent.candidates()),
                                 hit,wins,int(path[-1]==goal),int(best[-1]==goal)])
                    if n<2:
                        k=agent.probe()
                        agent.observed[k]=effects[k]
    return rows


def benchmark():
    rows=[r for s in range(30) for r in measure(s)]
    with open(ROOT/'concepts.csv','w',newline='') as f:
        csv.writer(f).writerows([['seed','condition','object','policy','probes','groups','candidates','accuracy','goal_success','grid_success','reachable'],*rows])
    for condition in ('transfer','noisy','novel'):
        for policy in ('active','random_probe','appearance','pooled'):
            batch=[r for r in rows if r[1]==condition and r[3]==policy]
            print(condition,policy,[round(mean(r[7] for r in batch if r[4]==n),4) for n in range(3)],
                  [round(mean(r[i] for r in batch if r[4]==2),4) for i in (8,9,10)],flush=True)
    print('mean groups',mean(r[5] for r in rows))


def trial(seed,index,novel):
    train,known,unseen=world(seed)
    model=fit(train)
    obj=(unseen if novel else known)[index]
    origin,*features=image_features(obj.frame())
    agent=Inference(model,features,'active',seed*200+index)
    history=[]
    for _ in range(2):
        key=agent.probe()
        obs=response(origin,image_features(obj.frame(key))[0])
        agent.observed[key]=obs
        history.append((key,obs,len(agent.candidates())))
    pred=agent.predict()
    goal,path,keys=navigate(pred,obj.law,seed*200+index)
    return obj,model,history,pred,goal,path,keys


def panel(screen,data,stage,novel):
    obj,model,history,pred,goal,path,keys=data
    screen.fill(BG)
    def text(x,y,msg,color=INK,size=24):
        screen.blit(pg.font.Font(None,size).render(msg,True,color),(x,y))
    text(30,20,'13   /   CONCEPT TRANSFER',MINT,28)
    text(610,20,'NEW RULE' if novel else 'FAMILIAR RULE',GOLD,26)
    text(30,72,'New appearance',INK,32)
    screen.blit(pg.transform.scale(obj.frame(),(128,128)),(30,110))
    text(180,135,'24 training objects',MUTED)
    text(180,165,f'{len(model.groups)} response patterns',MINT)
    for i,(key,obs,left) in enumerate(history):
        msg=f'Probe {i+1}     Key {key+1}     {NAMES[obs]}     {left} candidate(s)' if stage>i else f'Probe {i+1}     ...'
        text(30,250+i*35,msg,GOLD if stage==i+1 else INK)
    text(30,342,'KEY       FORECAST       OBSERVED',MUTED,22)
    for i,k in enumerate(pred):
        y=373+25*i
        text(32,y,str(k+1))
        text(108,y,NAMES[pred[k]] if stage>=2 else '-')
        if stage>=len(path)+1 or k in keys[:max(0,stage-2)]:
            text(244,y,NAMES[obj.law[k]],MINT if obj.law[k]==pred[k] else GOLD)
    text(484,72,'Transfer to a new task',INK,32)
    text(484,108,'Reach the gold tile in six moves.',MUTED)
    def cell(pos):
        return pg.Rect(484+pos[0]*66,155+pos[1]*66,62,62)
    for x in range(5):
        for y in range(5):
            pg.draw.rect(screen,(37,48,69),cell((x,y)),border_radius=6)
    pg.draw.rect(screen,GOLD,cell(goal),3,border_radius=6)
    step=min(len(path)-1,max(0,stage-2))
    for pos in path[:step]:
        pg.draw.circle(screen,MINT,cell(pos).center,5)
    pg.draw.circle(screen,MINT,cell(path[step]).center,14)
    label=f'Moves  {step} / 6'
    if step==len(path)-1:
        label+='     GOAL' if path[-1]==goal else '     MISSED'
    text(484,505,label,MINT,28)
    text(30,562,'SPACE   pause      N   new rule / familiar rule      RIGHT   next object      ESC   exit',MUTED,21)


def demo():
    screen=pg.display.set_mode((870,606))
    pg.display.set_caption('NeuroCatch 13 | Concept transfer')
    novel=paused=False
    pos=tick=0
    data=trial(0,0,False)
    while True:
        for e in pg.event.get():
            if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                return
            if e.type==pg.KEYDOWN:
                if e.key==pg.K_SPACE:
                    paused=not paused
                if e.key in (pg.K_n,pg.K_RIGHT):
                    if e.key==pg.K_n:
                        novel=not novel
                    else:
                        pos+=1
                    tick=0
                    data=trial(pos//12,pos%12,novel)
        panel(screen,data,tick//22,novel)
        pg.display.flip()
        if not paused:
            tick+=1
            if tick>=242:
                pos+=1
                tick=0
                data=trial(pos//12,pos%12,novel)
        g.clock.tick(30)


if __name__=='__main__':
    demo() if watch else benchmark()
    pg.quit()
