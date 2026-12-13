"""Experiment 18: predict extrapolation reliability before buying more observations."""
import csv
import random
import json
from dataclasses import dataclass
from statistics import mean
import numpy as np
from continual import (Library, BUDGETS, CHECK, PROBES, ROOT, environment, schedule, learn,
                       test_points, loss, size, evaluate, g, pg, watch, MINT, GOLD, INK, MUTED, BG)

TARGET=.15
ACCEPT=.80
TRAIN=range(20,28)
TEST=range(40,48)
WEIGHTS=ROOT/'reflect_weights.json'
MEM=ROOT/'reflect_memory.json'
POLICIES=('validation','basic','adaptive','full')


def logistic(z):
    return 1/(1+np.exp(-np.clip(z,-35,35)))


class Judge:
    def fit(self,features,labels):
        x=np.asarray(features)
        self.center=x.mean(axis=0)
        self.scale=x.std(axis=0).clip(min=1e-6)
        X=np.column_stack([np.ones(len(x)),(x-self.center)/self.scale])
        w=np.zeros(X.shape[1])
        reg=np.eye(len(w))*2
        reg[0,0]=0
        for _ in range(30):
            p=logistic(X@w)
            h=(X.T*(p*(1-p)))@X+reg
            step=np.linalg.solve(h,X.T@(p-labels)+reg@w)
            w-=step
            if np.linalg.norm(step)<1e-8:
                break
        self.weights=w
        return self

    def predict(self,features):
        z=(np.asarray(features)[:len(self.center)]-self.center)/self.scale
        return float(logistic(self.weights[0]+z@self.weights[1:]))

    def dump(self):
        return {k:v.tolist() for k,v in vars(self).items()}

    @classmethod
    def load(cls,path):
        obj=cls()
        for key,value in json.loads(path.read_text()).items():
            setattr(obj,key,np.asarray(value))
        return obj


@dataclass
class Candidate:
    model: object
    trees: tuple
    validation: float
    method: str
    features: list
    confidence: float=0.


def candidates(lib,X,y,n,cache):
    # Shared caches are private to one task. Limit both methods to the same prefix.
    if n not in BUDGETS or n>len(y):
        raise ValueError('Invalid observation budget')
    choices=[]
    for method in ('combine','fresh_pair'):
        model,trace=learn(lib,method,X[:n],y[:n],cache,budgets=(n,),commit=False)
        _,early,trees,val,used,_=trace[0]
        points=PROBES*1.25
        A=np.column_stack([evaluate(t,X[:n],{}) for t in model.terms])
        Z=np.column_stack([evaluate(t,points,{}) for t in model.terms])
        leverage=np.linalg.norm(Z@np.linalg.pinv(A))/np.sqrt(len(points))
        drift=np.sqrt(loss(early.predict(points),model.predict(points)))
        stats=[np.log(n),np.log(val+1e-5),np.log(model.score+1e-9),
               np.log(leverage+1e-6),np.log(drift+1e-6),sum(size(t) for t in trees),
               len(trees),max(abs(model.weights)),float(used)]
        choices.append(Candidate(model,trees,val,method,stats))
    diff=np.sqrt(loss(choices[0].model.predict(points),choices[1].model.predict(points)))
    for c in choices:
        c.features.append(np.log(diff+1e-6))
    return choices


def tasks(stream):
    for block in range(5):
        for index,family in enumerate(schedule(stream,block)):
            env,seed=environment(stream,block,index)
            yield env,seed


def error(model,env,points):
    return float(np.sqrt(loss(env(points),model.predict(points))))


def train():
    features=[]
    labels=[]
    for stream in TRAIN:
        lib=Library()
        for env,seed in tasks(stream):
            X,y=env.sample(48,seed)
            outside=test_points(seed)[1]
            cache={}
            for n in BUDGETS:
                for c in candidates(lib,X,y,n,cache):
                    features.append(c.features)
                    labels.append(int(error(c.model,env,outside)<TARGET))
            # Historical memory follows the original validation policy.
            learn(lib,'combine',X,y,cache)
    judge=Judge().fit(features,labels)
    basic=Judge().fit(np.array(features)[:,:2],labels)
    return judge,basic


def decide(lib,X,y,policy,judge,cache=None,forced=None):
    if cache is None:
        cache={}
    trace=[]
    rejected=set()
    for n in BUDGETS:
        pair=candidates(lib,X,y,n,cache)
        for c in pair:
            c.confidence=judge.predict(c.features)
        choice=pair[0] if policy=='validation' else max(pair,key=lambda c:c.confidence)
        trace.append((n,choice,pair))
        if forced is not None:
            ready=n==forced
        elif policy=='validation':
            ready=choice.validation<=CHECK
        elif policy=='full':
            ready=n==BUDGETS[-1]
        else:
            ready=choice.confidence>=ACCEPT
        if ready:
            break
        if choice.method=='combine':
            rejected.update(choice.trees)
    accepted=choice.validation<=CHECK if policy=='validation' else choice.confidence>=ACCEPT
    lib.update(choice.trees,accepted,rejected-set(choice.trees if accepted else ()))
    return trace


def summarize(trace,env,points):
    n,c,pair=trace[-1]
    rmse=error(c.model,env,points)
    ok=int(rmse<TARGET)
    high=int(c.confidence>=ACCEPT)
    return [n,c.method,c.validation,c.confidence,rmse,ok,high,high*(1-ok),
            (c.confidence-ok)**2,error(pair[0].model,env,points),error(pair[1].model,env,points)]


def benchmark():
    judge,basic=train()
    WEIGHTS.write_text(json.dumps(judge.dump(),indent=2)+'\n')
    rows=[]
    shuffled=[]
    decisions=[]
    for stream in TEST:
        episode_data=[]
        libraries={p:Library() for p in POLICIES}
        for env,seed in tasks(stream):
            X,y=env.sample(48,seed)
            points=test_points(seed)[1]
            cache={}
            episode_data.append((env,seed,X,y,points,cache))
            for p in POLICIES:
                trace=decide(libraries[p],X,y,p,basic if p=='basic' else judge,cache)
                rows.append([stream,seed,env.family,p,*summarize(trace,env,points)])
                if p=='adaptive':
                    for n,c,pair in trace:
                        decisions.append([stream,seed,env.family,n,c.method,c.confidence,
                                          error(c.model,env,points),int(n==trace[-1][0])])
        original=[r[4] for r in rows if r[0]==stream and r[3]=='adaptive']
        for repeat in range(10):
            order=original.copy()
            random.Random(8100*stream+repeat).shuffle(order)
            bank=Library()
            for (env,seed,X,y,points,cache),n in zip(episode_data,order):
                trace=decide(bank,X,y,'adaptive',judge,cache,forced=n)
                shuffled.append([stream,seed,env.family,repeat,*summarize(trace,env,points)])
        print(stream,flush=True)
    with open(ROOT/'reflect_trace.csv','w',newline='') as f:
        csv.writer(f).writerows([['stream','seed','family','samples','chosen','confidence','outer_rmse','final'],*decisions])
    with open(ROOT/'reflect_shuffle.csv','w',newline='') as f:
        csv.writer(f).writerows([['stream','seed','family','repeat','samples','chosen','validation','confidence',
            'outer_rmse','success','confident','confident_failure','brier','memory_error','fresh_error'],*shuffled])
    print('shuffle',[round(mean(r[i] for r in shuffled),4) for i in (4,7,8,9,10,11,12)])
    with open(ROOT/'reflect.csv','w',newline='') as f:
        csv.writer(f).writerows([['stream','seed','family','policy','samples','chosen','validation','confidence',
            'outer_rmse','success','confident','confident_failure','brier','memory_error','fresh_error'],*rows])
    for p in POLICIES:
        batch=[r for r in rows if r[3]==p]
        print(p,[round(mean(r[i] for r in batch),4) for i in (4,7,8,9,10,11,12)],
              sum(r[10] for r in batch),sum(r[11] for r in batch),sum(r[5]=='fresh_pair' for r in batch))


def advance(bank,judge):
    stream,j=divmod(bank.age,38)
    block,index=(0,j) if j<6 else (1+(j-6)//8,(j-6)%8)
    env,seed=environment(80+stream,block,index)
    data,obs=env.sample(48,seed)
    trace=decide(bank,data,obs,'adaptive',judge)
    # Reveal evaluation only after all decisions and memory updates are complete.
    outside=test_points(seed)[1]
    return env.family,trace,[error(c.model,env,outside) for _,c,_ in trace]


def panel(surface,data,number,reveal):
    family,trace,errors=data
    surface.fill(BG)
    def label(x,y,msg,color=INK,pt=24):
        surface.blit(pg.font.Font(None,pt).render(msg,True,color),(x,y))
    label(30,24,'18   /   RELIABILITY CHECK',MINT,32)
    label(620,28,f'World {number}    {family.upper()}',GOLD)
    label(30,82,'Will this prediction hold outside the training range?',INK,29)
    label(30,122,'Stop at 80% estimated success or 48 samples. Target error below 0.15.',MUTED)
    for x,msg in [(30,'Samples'),(161,'With memory'),(354,'Fresh fit'),(532,'Decision'),(743,'Test error')]:
        label(x,186,msg,MUTED)
    for i,(n,c,pair) in enumerate(trace):
        y=236+64*i
        label(30,y,str(n),INK,27)
        for x,option in zip((161,354),pair):
            color=MINT if option is c else MUTED
            label(x,y,f'{option.confidence:.1%}',color,25)
            pg.draw.rect(surface,(45,54,70),(x,y+24,130,5))
            pg.draw.rect(surface,color,(x,y+24,round(130*option.confidence),5))
        decision='ACCEPT' if c.confidence>=ACCEPT else ('LIMIT' if n==48 else 'GET MORE')
        label(532,y,decision,MINT if decision=='ACCEPT' else GOLD)
        label(743,y,f'{errors[i]:.4f}' if reveal else 'hidden',INK)
    last=trace[-1][1]
    label(30,451,'Final model',MUTED)
    equation=last.model.formula()
    label(30,487,equation,INK,22 if len(equation)<84 else 17)
    if reveal:
        outcome='TARGET MET' if errors[-1]<TARGET else 'TARGET MISSED'
        if last.confidence>=ACCEPT and errors[-1]>=TARGET:
            outcome+='    /    High-confidence error'
        label(30,540,outcome,MINT if errors[-1]<TARGET else GOLD,26)
    else:
        label(30,540,'Press SPACE to reveal the independent evaluation.',GOLD)
    label(30,604,'SPACE   show / hide results      RIGHT   next world      ESC   exit',MUTED,22)


def demo():
    surface=pg.display.set_mode((910,655))
    pg.display.set_caption('NeuroCatch 18 | Reliability check')
    judge=Judge.load(WEIGHTS)
    bank=Library.load(MEM)
    data=None
    while True:
        for event in pg.event.get():
            if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
                return
            if event.type==pg.KEYDOWN:
                if event.key==pg.K_RIGHT:
                    data=None
                if event.key==pg.K_SPACE and data is not None:
                    reveal=not reveal
        if data is None:
            data=advance(bank,judge)
            bank.save(MEM)
            reveal=False
        panel(surface,data,bank.age,reveal)
        pg.display.flip()
        g.clock.tick(30)


if __name__=='__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
