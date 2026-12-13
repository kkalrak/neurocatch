"""Experiment 16: residual-guided symbolic search and transfer of expression trees."""
import csv
import math
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from discover import grammar, features
from concepts import BG, MINT, GOLD, INK, MUTED, ROOT, g, pg, watch

VARIABLES=('x','v','u')
FAMILIES=('linear','cubic','wave','saturating','nested','kink')
SIGMA=.04
WIDTH=12


class World:
    """Evaluation fixture. The search code receives arrays, not a World instance."""
    def __init__(self,family,seed):
        self.family=family
        self.drag,self.force,self.strength=np.random.default_rng(seed+18000).uniform(.45,1.4,3)

    def __call__(self,points):
        x,v,u=points.T
        extra={'linear':lambda:0.,'cubic':lambda:x**3,
               'wave':lambda:np.sin(x+v),'saturating':lambda:np.tanh(x*u),
               'nested':lambda:x*np.sin(x+v),'kink':lambda:np.abs(x-.37)}
        return self.force*u-self.drag*v-self.strength*extra[self.family]()

    def sample(self,n,seed):
        rng=np.random.default_rng(seed+19000)
        data=rng.uniform(-1.5,1.5,(n,3))
        return data,self(data)+np.random.default_rng(seed+29000).normal(0,SIGMA,n)


@lru_cache(maxsize=4096)
def name(tree):
    if isinstance(tree,str):
        return tree
    op,*args=tree
    if len(args)==1:
        return op+'('+name(args[0])+')'
    return '('+name(args[0])+op+name(args[1])+')'


@lru_cache(maxsize=4096)
def size(tree):
    return 1 if isinstance(tree,str) else 1+sum(size(child) for child in tree[1:])


def evaluate(tree,points,cache):
    if tree not in cache:
        if isinstance(tree,str):
            cache[tree]=points[:,VARIABLES.index(tree)]
        else:
            op,*args=tree
            fn={'+':np.add,'*':np.multiply,'sin':np.sin,'tanh':np.tanh}[op]
            cache[tree]=fn(*(evaluate(t,points,cache) for t in args))
    return cache[tree]


def grow(parents):
    # Binary expressions can reuse a variable or a retained subtree.
    generated=set()
    for a in parents:
        for op in ('sin','tanh'):
            generated.add((op,a))
        for b in VARIABLES:
            for op in ('+','*'):
                left,right=sorted((a,b),key=name)
                generated.add((op,left,right))
    return sorted(generated,key=name)


@dataclass
class Model:
    terms: tuple
    weights: np.ndarray
    score: float
    tree: object=None
    label: str=''

    def predict(self,points):
        if self.label=='polynomial':
            return features(points,self.terms)@self.weights
        cache={}
        return np.column_stack([evaluate(t,points,cache) for t in self.terms])@self.weights

    def formula(self):
        labels=([''.join(VARIABLES[i] for i in p) or '1' for p in self.terms]
                if self.label=='polynomial' else [name(t) for t in self.terms])
        return ' '.join(f'{w:+.3f} {t}' for w,t in zip(self.weights,labels)).lstrip('+')


def loss(y,yhat):
    return float(np.mean((y-yhat)**2))


def polynomial(X,y,n):
    # Same 377 supports as experiment 15. Give both methods the same split.
    powers,models,mask,unused=grammar(True)
    design=features(X,powers)
    basis=design.T[None,:,:]*mask[:,:,None]
    coefs=np.linalg.pinv(basis[:,:,:n].transpose(0,2,1))@y[:n]
    predictions=np.einsum('ij,ijk->ik',coefs,basis[:,:,n:])
    scores=np.mean((predictions-y[n:])**2,axis=1)+SIGMA**2*mask.sum(axis=1)/n
    best=int(scores.argmin())
    idx=list(models[best])
    return Model(tuple(powers[i] for i in idx),coefs[best,idx],float(scores[best]),label='polynomial')


def search(X,y,prior=None,depth=3,penalty=True,lookahead=True):
    """Rank generated terms by reduction of training residual, then validate survivors."""
    n=2*len(y)//3
    if n<5:
        raise ValueError('At least eight measurements required')
    cache={}
    def fit(terms,tree):
        matrix=np.column_stack([evaluate(t,X,cache) for t in terms])
        weights=np.linalg.lstsq(matrix[:n],y[:n],rcond=None)[0]
        mse=loss(y[n:],matrix[n:]@weights)
        complexity=sum(1 if t==prior else size(t) for t in terms)
        return Model(terms,weights,mse+penalty*SIGMA**2*complexity/n,tree)
    def trim(m):
        # Backward elimination only if the validation objective improves.
        while len(m.terms)>1:
            choices=[]
            for j in range(len(m.terms)):
                subset=m.terms[:j]+m.terms[j+1:]
                choices.append(fit(subset,m.tree if m.tree in subset else None))
            winner=min(choices,key=lambda c:c.score)
            if winner.score>=m.score:
                break
            m=winner
        return m
    best=trim(fit(VARIABLES,None))
    parents=list(VARIABLES)
    seen=set(parents)
    trace=[(0,0,best)]
    if prior is not None:
        candidate=trim(fit(VARIABLES+(prior,),prior))
        if candidate.score<best.score:
            best=candidate
        seen.add(prior)
        trace.append(('reuse',1,best))
    # Remove the linear contribution from both the signal and each proposed term.
    base=X[:n]
    projection=base@np.linalg.pinv(base)
    residual=y[:n]-projection@y[:n]
    for level in range(1,depth+1):
        if best.score<=2*SIGMA**2 and (not lookahead or level==1 or level==3 and best.tree is not None):
            break
        proposed=[t for t in grow(parents) if t not in seen]
        seen.update(proposed)
        if not proposed:
            break
        matrix=np.column_stack([evaluate(t,X,cache)[:n] for t in proposed])
        z=matrix-projection@matrix
        norm=np.sum(z*z,axis=0)
        gains=(residual@z)**2/np.maximum(norm,1e-12)
        order=np.argsort(-np.round(gains,12),kind='stable')
        parents=[proposed[i] for i in order if norm[i]>1e-9][:WIDTH]
        if not parents:
            break
        # Retain potential building blocks that explain little on their own.
        survivors=parents.copy()
        if lookahead and level<depth:
            if level==1:
                parents=proposed
            else:
                future=np.zeros(len(proposed))
                for factor in base.T:
                    m=matrix*factor[:,None]
                    m=m-projection@m
                    future=np.maximum(future,(residual@m)**2/np.maximum((m*m).sum(axis=0),1e-12))
                bonus=np.argsort(-np.round(future,12),kind='stable')[:WIDTH]
                parents=list(dict.fromkeys(parents+[proposed[i] for i in bonus]))
        candidates=[fit(VARIABLES+(t,),t) for t in survivors]
        better=trim(min(candidates,key=lambda c:c.score))
        if better.score<best.score:
            best=better
        trace.append((level,len(proposed),best))
    return best,trace


def test_points(seed):
    rng=np.random.default_rng(37000+seed)
    inside=rng.uniform(-1.5,1.5,(512,3))
    outside=rng.uniform(-2.5,2.5,(1024,3))
    return inside,outside[np.max(abs(outside),axis=1)>1.5]


def prior_for(family,seed):
    source=World(family,seed+4000)
    model,_=search(*source.sample(60,seed+4000))
    return model.tree


def benchmark():
    rows=[]
    for family in FAMILIES:
        for seed in range(100,130):
            target=World(family,seed)
            inside,outside=test_points(seed)
            prior=prior_for(family,seed)
            distractor=prior_for(FAMILIES[(FAMILIES.index(family)+1)%len(FAMILIES)],seed)
            for count in (12,48):
                X,y=target.sample(count,seed)
                for method in ('polynomial','cold','reuse','mismatch','unpenalized','narrow'):
                    if method=='polynomial':
                        model=polynomial(X,y,2*count//3)
                        trace=[]
                    else:
                        source={'reuse':prior,'mismatch':distractor}.get(method)
                        model,trace=search(X,y,source,penalty=method!='unpenalized',lookahead=method!='narrow')
                    errors=[math.sqrt(loss(target(z),model.predict(z))) for z in (inside,outside)]
                    rows.append([family,seed,count,method,*errors,len(model.terms),
                        sum(t[1] for t in trace) if trace else None,
                        name(model.tree) if model.tree else '',model.formula()])
        for n in (12,48):
            print(family,n,[round(float(np.median([r[5] for r in rows if r[0]==family and r[2]==n and r[3]==m])),4)
                         for m in ('polynomial','cold','reuse','mismatch','unpenalized','narrow')],flush=True)
    with open(ROOT/'expand.csv','w',newline='') as f:
        csv.writer(f).writerows([['family','seed','measurements','method','inner_rmse','outer_rmse',
                                  'terms','proposals','retained_tree','equation'],*rows])


def demo_data(family,seed,count,reuse):
    world=World(family,seed)
    prior=prior_for(family,seed) if reuse else None
    _,trace=search(*world.sample(count,seed),prior)
    # A one-dimensional slice for the graph; reported errors use all three inputs.
    x=np.linspace(-2.5,2.5,241)
    points=np.column_stack([x,np.full_like(x,.6),np.full_like(x,-.7)])
    outside=test_points(seed)[1]
    steps=[]
    for d,n,m in trace:
        err=math.sqrt(loss(world(outside),m.predict(outside)))
        steps.append((str(d),n,m.formula(),m.predict(points),err))
    return world(points),steps,prior


def panel(screen,data,family,seed,count,reuse,index):
    actual,steps,prior=data
    selected=min(index,len(steps)-1)
    level,n,equation,forecast,err=steps[selected]
    screen.fill(BG)
    def text(x,y,msg,color=INK,size=24):
        screen.blit(pg.font.Font(None,size).render(msg,True,color),(x,y))
    text(28,24,'16   /   EXPRESSION SEARCH',MINT,32)
    text(564,27,f'{family.upper()}    SEED {seed}    N = {count}',GOLD)
    text(28,85,'Model history',INK,30)
    text(28,126,'Level      Proposed      Outer RMSE',MUTED,22)
    for j,(d,k,_,_,error) in enumerate(steps[:selected+1]):
        color=MINT if j==selected else INK
        for left,label in [(32,d),(137,str(k)),(245,f'{error:.4f}')]:
            text(left,165+40*j,label,color,24)
    text(28,384,'Memory   '+('on' if reuse else 'off'),GOLD)
    text(28,416,name(prior) if prior else 'No transferred term',MUTED)
    text(402,86,'Acceleration at v = 0.6, u = -0.7',INK,28)
    text(402,121,'Simulator',MINT)
    text(523,121,'Model',GOLD)
    box=pg.Rect(400,158,480,240)
    pg.draw.rect(screen,(42,41,62),box)
    pg.draw.rect(screen,(30,55,69),(496,158,288,240))
    low=min(actual.min(),forecast.min())-.12
    high=max(actual.max(),forecast.max())+.12
    for ys,color,width in ((actual,MINT,5),(forecast,GOLD,2)):
        path=[(400+2*j,387-round(218*(val-low)/(high-low))) for j,val in enumerate(ys)]
        pg.draw.lines(screen,color,False,path,width)
    text(396,410,'-2.5',MUTED,20)
    text(522,410,'Training range   [-1.5, 1.5]',MUTED,20)
    text(851,410,'2.5',MUTED,20)
    text(28,476,'Selected equation',MINT,26)
    text(28,518,'a = '+equation,GOLD,26)
    text(28,590,'N   law     RIGHT   seed     M   memory     S   12 / 48 samples     R   replay     ESC   exit',MUTED,22)


def demo():
    screen=pg.display.set_mode((915,638))
    pg.display.set_caption('NeuroCatch 16 | Expression search')
    seed=100
    idx=FAMILIES.index('nested')
    count=48
    reuse=False
    data=None
    while True:
        for event in pg.event.get():
            if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
                return
            if event.type==pg.KEYDOWN:
                if event.key==pg.K_n:
                    idx=(idx+1)%len(FAMILIES)
                elif event.key==pg.K_RIGHT:
                    seed+=1
                elif event.key==pg.K_m:
                    reuse=not reuse
                elif event.key==pg.K_s:
                    count=60-count
                data=None
        if data is None:
            tick=0
            data=demo_data(FAMILIES[idx],seed,count,reuse)
        panel(screen,data,FAMILIES[idx],seed,count,reuse,tick//40)
        tick+=1
        pg.display.flip()
        g.clock.tick(30)


if __name__=='__main__':
    if watch:
        demo()
    else:
        benchmark()
    pg.quit()
