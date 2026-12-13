"""Experiment 17: retrieve, compose, validate and retire symbolic memories online."""
import csv
import json
import random
from dataclasses import dataclass
from itertools import combinations
from statistics import mean,median
import numpy as np
from expand import (World,FAMILIES,VARIABLES,Model,search,evaluate,loss,name,size,
                    test_points,ROOT,pg,g,watch,BG,MINT,GOLD,INK,MUTED)

MEMORY=ROOT/'continual_memory.json'
BUDGETS=(12,24,48)
METHODS=('scratch','fresh_pair','recent','single','combine')
LIMIT=6
CHECK=.065


class Mixed(World):
    def __call__(self,points):
        x,v,u=points.T
        one=np.sin(x+v) if self.family=='blend' else x*np.sin(x+v)
        return self.force*u-self.drag*v-self.strength*one+.7*np.tanh(x*u)


def schedule(stream,block):
    kinds=list(FAMILIES)
    if block:
        kinds+=['blend','blend_nested']
    random.Random(4100+stream*91+block).shuffle(kinds)
    return kinds


def environment(stream,block,index):
    family=schedule(stream,block)[index]
    seed=50000+stream*1000+block*10+index
    env=(World if family in FAMILIES else Mixed)(family,seed)
    return env,seed


def canonical(tree):
    if isinstance(tree,str):
        if tree not in VARIABLES:
            raise ValueError('Unknown variable')
        return tree
    op,*children=tree
    if op not in ('+','*','sin','tanh') or len(children)!=(2 if op in ('+','*') else 1):
        raise ValueError('Invalid expression')
    items=[canonical(c) for c in children]
    if len(items)==2:
        items.sort(key=name)
    return (op,*items)


# A fixed unlabeled probe set catches duplicate terms up to scale or sign.
PROBES=np.random.default_rng(73).uniform(-2,2,(64,3))


def signature(tree):
    v=evaluate(tree,PROBES,{})
    return v/max(np.linalg.norm(v),1e-12)


@dataclass
class Entry:
    tree: tuple
    trust: float
    last: int
    uses: int


class Library:
    def __init__(self):
        self.entries=[]
        self.age=0
        self.retired=0
        self.merged=0

    def add(self,tree):
        tree=canonical(tree)
        vector=signature(tree)
        for item in self.entries:
            if abs(signature(item.tree)@vector)>1-1e-9:
                if size(tree)<size(item.tree):
                    item.tree=tree
                item.trust=min(5,item.trust+1)
                item.last=self.age
                item.uses+=1
                self.merged+=1
                return
        self.entries.append(Entry(tree,1.,self.age,1))

    def update(self,terms,accepted,failed):
        self.age+=1
        for item in self.entries:
            item.trust*=.94
            if item.tree in failed:
                item.trust*=.4
        if accepted:
            for t in terms:
                self.add(t)
        ordered=sorted(self.entries,key=lambda e:(e.trust,e.last),reverse=True)
        keep=[e for e in ordered if e.trust>=.16 and self.age-e.last<=16][:LIMIT]
        self.retired+=len(self.entries)-len(keep)
        self.entries=keep

    def save(self,path):
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps({**vars(self),'entries':[vars(e) for e in self.entries]}))
        tmp.replace(path)

    @classmethod
    def load(cls,path):
        obj=cls()
        if path.exists():
            state=json.loads(path.read_text())
            for e in state['entries']:
                e['tree']=canonical(e['tree'])
            obj.__dict__.update(state)
            obj.entries=[Entry(**e) for e in obj.entries]
        return obj


def options(lib,method):
    if not lib.entries or method in ('scratch','fresh_pair'):
        return []
    if method=='recent':
        return [(max(lib.entries,key=lambda e:e.last).tree,)]
    trees=[e.tree for e in lib.entries]
    return [(t,) for t in trees]+(list(combinations(trees,2)) if method=='combine' else [])


def fit_terms(x,y,trees,cache):
    # Fit all coefficients on this task. Reject numerically redundant columns.
    terms=VARIABLES+trees
    A=np.column_stack([evaluate(t,x,cache) for t in terms])
    w,_,rank,_=np.linalg.lstsq(A,y,rcond=None)
    if rank<len(terms):
        return None
    residual=y-A@w
    q=np.linalg.qr(A,mode='reduced')[0]
    leverage=(q*q).sum(axis=1)
    loo=np.mean((residual/np.maximum(1-leverage,1e-8))**2)
    return Model(terms,w,float(loo))


def learn(lib,method,X,y,cold_cache=None,*,budgets=BUDGETS,commit=True):
    # A fresh final quarter checks each decision before memory is modified.
    if cold_cache is None:
        cold_cache={}
    attempts=[]
    rejected=set()
    for n in budgets:
        split=n*3//4
        x,z=X[:split],y[:split]
        cache={}
        if n not in cold_cache:
            discovered,_=search(x,z)
            trees=() if discovered.tree is None else (canonical(discovered.tree),)
            cold_cache[n]=trees
        cold=cold_cache[n]
        stored=options(lib,method)
        fresh=[]
        if method in ('fresh_pair','combine'):
            # Both comparison arms may discover a second term without any memory.
            if ('pair',n) not in cold_cache:
                if cold:
                    base=fit_terms(x,z,cold,cache)
                    if base is not None:
                        extra,_=search(x,z-base.predict(x))
                        if extra.tree is not None:
                            tree=canonical(extra.tree)
                            if tree not in cold:
                                fresh=[(tree,),cold+(tree,)]
                cold_cache['pair',n]=fresh
            fresh=cold_cache['pair',n]
        candidates=list(dict.fromkeys([(),cold,*fresh,*stored]))
        ranked=[]
        for trees in candidates:
            model=fit_terms(x,z,trees,cache)
            if model is None:
                continue
            cost=model.score+.00012*len(trees)
            ranked.append((cost,trees,model))
        _,trees,model=min(ranked,key=lambda item:item[0])
        error=np.sqrt(loss(y[split:n],model.predict(X[split:n])))
        accepted=bool(error<=CHECK)
        # Track availability separately from a choice uniquely enabled by memory.
        attempts.append((n,model,trees,float(error),trees in stored and all(set(trees)!=set(t) for t in [cold,*fresh]),len(ranked)))
        if accepted:
            break
        if trees in stored:
            rejected.update(trees)
    if commit and method not in ('scratch','fresh_pair'):
        lib.update(trees,accepted,rejected-set(trees if accepted else ()))
    # Refit the selected structure on all paid observations.
    fitted=fit_terms(X[:n],y[:n],trees,{})
    return fitted,attempts


def assess(env,seed,lib,method,cache=None):
    X,y=env.sample(max(BUDGETS),seed)
    model,attempts=learn(lib,method,X,y,cache)
    n,_,trees,validation,used,count=attempts[-1]
    inside,outside=test_points(seed)
    errors=[float(np.sqrt(loss(env(z),model.predict(z)))) for z in (inside,outside)]
    row=[n,int(validation<=CHECK),validation,*errors,int(errors[1]<.15),int(used),
         int(len(trees)==2),len(lib.entries),lib.merged,lib.retired,model.formula()]
    return row,attempts,model


def benchmark():
    rows=[]
    for stream in range(10):
        libs={m:Library() for m in METHODS}
        for block in range(5):
            for index,family in enumerate(schedule(stream,block)):
                env,seed=environment(stream,block,index)
                cache={}
                for m in METHODS:
                    data,_,_=assess(env,seed,libs[m],m,cache)
                    rows.append([stream,block,index,seed,family,m,*data])
    with open(ROOT/'continual.csv','w',newline='') as f:
        csv.writer(f).writerows([['stream','block','index','seed','family','method','samples','accepted',
          'validation','inner_rmse','outer_rmse','below_target','used_prior','paired','bank_size',
          'cumulative_merges','cumulative_retirements','equation'],*rows])
    for group in ('all','base','mixed'):
        for m in METHODS:
            rs=[r for r in rows if r[5]==m and (group=='all' or (r[4] in FAMILIES)==(group=='base'))]
            print(group,m,len(rs),[round(mean(r[i] for r in rs),4) for i in (6,7,10,11,12,13)],round(median(r[10] for r in rs),4))


def advance(lib):
    # Demo and benchmark use separate memory. Each step consumes one new task.
    pos=lib.age
    stream,j=divmod(pos,38)
    block,index=(0,j) if j<6 else (1+(j-6)//8,(j-6)%8)
    world,seed=environment(stream,block,index)
    cold=assess(world,seed,Library(),'fresh_pair')[0]
    warm,trace,model=assess(world,seed,lib,'combine')
    return world.family,cold,warm,trace,model


def panel(surface,lib,data,paused):
    family,cold,warm,trace,model=data
    surface.fill(BG)
    def text(x,y,msg,color=INK,pt=24,width=840):
        font=pg.font.Font(None,pt)
        while font.size(msg)[0]>width and pt>14:
            pt-=1
            font=pg.font.Font(None,pt)
        surface.blit(font.render(msg,True,color),(x,y))
    text(30,24,'17   /   CONTINUAL LEARNING',MINT,32)
    text(590,28,f'World {lib.age}   /   {family.upper()}',GOLD)
    text(30,85,'Same observations, two searches',INK,29)
    for i,v in enumerate(('Strategy','Samples','Outer RMSE')):
        text((30,228,340)[i],134,v,MUTED,21)
    for i,(label,row,color) in enumerate([('Start fresh',cold,INK),('Use memory',warm,MINT)]):
        y=171+i*48
        text(30,y,label,color)
        text(228,y,str(row[0]),color)
        text(340,y,f'{row[4]:.4f}',color)
        pg.draw.rect(surface,(40,54,74),(30,y+24,414,5))
        pg.draw.rect(surface,color,(30,y+24,round(414*row[0]/48),5))
    text(30,293,'Validation before storage',INK,27)
    for i,(n,_,terms,err,used,count) in enumerate(trace):
        status='PASS' if err<=CHECK else 'FAIL'
        text(30,339+34*i,f'{n} samples     {count} fits     {err:.4f}     {status}',
             MINT if err<=CHECK else GOLD,22)
    text(498,85,f'Reusable terms   {len(lib.entries)} / {LIMIT}',INK,29)
    text(498,134,'Weight      Expression',MUTED,21)
    for i,item in enumerate(lib.entries):
        color=MINT if item.tree in trace[-1][2] else INK
        text(498,170+36*i,f'{item.trust:.2f}',color,23)
        text(590,170+36*i,name(item.tree),color,23,290)
    text(498,419,f'Merged {lib.merged}     Retired {lib.retired}',MUTED)
    text(30,481,'Selected model   /   '+('retrieved structure' if warm[6] else 'available from scratch'),MINT)
    text(30,522,'a = '+model.formula(),GOLD,25)
    text(30,595,'RIGHT   next world      SPACE   '+('auto' if paused else 'pause')+
         '      ESC   exit      /      Memory saved after each world',MUTED,21)


def demo():
    screen=pg.display.set_mode((920,640))
    pg.display.set_caption('NeuroCatch 17 | Continual learning')
    lib=Library.load(MEMORY)
    paused=True
    data=None
    tick=0
    while True:
        for e in pg.event.get():
            if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                return
            if e.type==pg.KEYDOWN:
                if e.key==pg.K_RIGHT:
                    data=None
                if e.key==pg.K_SPACE:
                    paused=not paused
        if data is None or (not paused and tick>=90):
            data=advance(lib)
            lib.save(MEMORY)
            tick=0
        panel(screen,lib,data,paused)
        if not paused:
            tick+=1
        pg.display.flip()
        g.clock.tick(30)


if __name__=='__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
