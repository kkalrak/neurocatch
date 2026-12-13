"""Experiment 15: infer a sparse acceleration law through interventions."""
import csv
import math
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
import numpy as np
from concepts import BG, MINT, GOLD, INK, MUTED, ROOT, g, pg, watch

GRID=np.array(list(product((-1.,-.5,0.,.5,1.),repeat=3)))
BUDGET=10
POLICIES=('active','random','passive')
CASES=('clean','noisy','cubic','expanded')


def features(points,powers):
    return np.stack([points[:,p].prod(axis=1) for p in powers],axis=1)


@lru_cache(maxsize=2)
def grammar(expanded):
    powers=[()]+[p for n in (1,2) for p in combinations_with_replacement(range(3),n)]
    if expanded:
        powers.extend([(i,i,i) for i in range(3)])
    models=[s for n in (1,2,3) for s in combinations(range(len(powers)),n)]
    mask=np.zeros((len(models),len(powers)))
    for j,s in enumerate(models):
        mask[j,list(s)]=1.
    return powers,models,mask,features(GRID,powers)


def formula(powers,weights):
    terms=[]
    for p,w in zip(powers,weights):
        if abs(w)<0.0005:
            continue
        text=''.join('xvu'[i]+(f'^{p.count(i)}' if p.count(i)>1 else '') for i in sorted(set(p)))
        terms.append(f'{w:+.3f}{text}')
    return ' '.join(terms).lstrip('+') or '0'


class Simulator:
    """Each trial resets position, velocity and control. Only observe() returns data."""
    def __init__(self,seed,case):
        rng=np.random.default_rng(41000+seed)
        self.drag,self.spring,self.input=rng.uniform(.3,1.5,3)
        self.extra=rng.uniform(.25,.85)
        self.cubic=case in ('cubic','expanded')
        self.family=seed%4
        self.sd=.08 if case=='noisy' else 0.
        self.noise=rng.normal(0,self.sd,len(GRID))

    def acceleration(self,points):
        x,v,u=points.T
        if self.cubic:
            return -self.spring*x**3-self.drag*v+self.input*u
        base=self.input*u-self.drag*v
        return (base-self.spring*x,base,base+self.extra*x*u,base-self.extra*x*v)[self.family]

    def equation(self):
        powers=grammar(True)[0]
        coeff={ (1,):-self.drag,(2,):self.input }
        if self.cubic:
            coeff[(0,0,0)]=-self.spring
        elif self.family==0:
            coeff[(0,)]=-self.spring
        elif self.family==2:
            coeff[(0,2)]=self.extra
        elif self.family==3:
            coeff[(0,1)]=-self.extra
        return powers,np.array([coeff.get(p,0.) for p in powers])

    def observe(self,i):
        return self.acceleration(GRID[i:i+1])[0]+self.noise[i]


class Scientist:
    """Independent Gaussian linear posteriors and evidence for generated formulas."""
    def __init__(self,policy,seed,expanded=False,penalty=1.):
        self.powers,self.models,mask,self.X=grammar(expanded)
        self.rng=np.random.default_rng(94000+seed)
        self.policy=policy
        self.available=np.ones(len(GRID),dtype=bool)
        if policy=='passive':
            self.available=GRID[:,2]==0
        self.logw=-penalty*mask.sum(axis=1)
        self.mu=np.zeros_like(mask)
        self.cov=mask[:,:,None]*np.eye(len(self.powers))[None,:,:]
        self.noise=.08**2
        self.history=[]

    def probabilities(self):
        w=np.exp(self.logw-self.logw.max())
        return w/w.sum()

    def next_trial(self):
        choices=np.flatnonzero(self.available)
        if not len(choices):
            raise ValueError('No experiments left')
        if self.policy!='active':
            return int(self.rng.choice(choices))
        # Total posterior variance integrates uncertainty within and between formulas.
        w=self.probabilities()
        center=np.sum(w[:,None]*self.mu,axis=0)
        diff=self.mu-center
        cov=np.sum(w[:,None,None]*self.cov,axis=0)+(diff*w[:,None]).T@diff
        X=self.X[choices]
        variance=np.sum((X@cov)*X,axis=1)
        ties=choices[np.isclose(variance,variance.max(),rtol=1e-9,atol=1e-12)]
        return int(self.rng.choice(ties))

    def update(self,i,y):
        if not self.available[i]:
            raise ValueError('Unavailable intervention')
        x=self.X[i]
        projection=self.cov@x
        var=self.noise+projection@x
        residual=y-self.mu@x
        self.logw-=.5*(np.log(var)+residual**2/var)
        self.mu+=(residual/var)[:,None]*projection
        self.cov-=projection[:,:,None]*projection[:,None,:]/var[:,None,None]
        self.available[i]=False
        self.history.append((i,float(y)))

    def best(self):
        i=int(np.argmax(self.logw))
        return self.mu[i],self.models[i],float(self.probabilities()[i])


def trajectory(accel):
    # Independent verification: one rollout without resetting or correcting the state.
    x,v=.62,-.25
    path=[x]
    for k in range(40):
        u=.7*math.sin(.4*k)
        a=float(accel(np.array([[x,v,u]]))[0])
        v+=.05*a
        x+=.05*v
        if not math.isfinite(x) or abs(x)>100:
            return None
        path.append(x)
    return np.array(path)


def trial(seed,case,policy,penalty=1.,snapshots=False):
    env=Simulator(seed,case)
    agent=Scientist(policy,seed,case=='expanded',penalty)
    test=np.random.default_rng(60000+seed).uniform(-1.5,1.5,(512,3))
    outer=np.max(abs(test),axis=1)>1
    X=features(test,agent.powers)
    true=env.acceleration(test)
    true_powers,true_w=env.equation()
    support={p for p,w in zip(true_powers,true_w) if w}
    trace=[]
    for n in range(1,BUDGET+1):
        i=agent.next_trial()
        agent.update(i,env.observe(i))
        w,terms,conf=agent.best()
        if snapshots or n in (4,7,BUDGET):
            errors=(X@w-true)**2
            rms=lambda mask:float(np.sqrt(errors[mask].mean()))
            pred=lambda pts:features(pts,agent.powers)@w
            path=trajectory(pred)
            actual=trajectory(env.acceleration)
            path_err=float(np.sqrt(np.mean((actual-path)**2))) if path is not None else None
            row=[seed,case,policy,penalty,n,len(terms),int({agent.powers[j] for j in terms}==support),
                 conf,rms(~outer),rms(outer),path_err]
            if snapshots:
                trace.append((row,formula(agent.powers,w),path,agent.history.copy()))
            else:
                trace.append(row)
    if snapshots:
        return trace,formula(true_powers,true_w),actual,len(agent.models)
    return trace


def benchmark():
    rows=[]
    for case in CASES:
        for policy,penalty in [('active',1.),('random',1.),('passive',1.),('active',0.)]:
            batch=[r for seed in range(60) for r in trial(seed,case,policy,penalty)]
            rows.extend(batch)
            last=[r for r in batch if r[4]==BUDGET]
            print(case,policy,penalty,[round(float(np.mean([r[i] for r in last if r[i] is not None])),4)
                                       for i in range(5,11)],flush=True)
    with open(ROOT/'discover.csv','w',newline='') as f:
        csv.writer(f).writerows([['seed','case','policy','penalty','trials','terms','exact_terms',
                                  'posterior','inner_rmse','outer_rmse','rollout_rmse'],*rows])

# Extra probes vary one feature at a time at levels excluded from the original grid.
CHECKS=np.vstack([.625*np.eye(3),-.625*np.eye(3)])


def audit(seed,case,details=False):
    env=Simulator(seed,case)
    initial=Scientist('active',seed)
    for _ in range(BUDGET):
        i=initial.next_trial()
        initial.update(i,env.observe(i))
    validation=env.acceleration(CHECKS)+np.random.default_rng(85000+seed).normal(0,env.sd,len(CHECKS))
    w,_,confidence=initial.best()
    residual=validation-features(CHECKS,initial.powers)@w
    discrepancy=float(residual@residual/initial.noise)
    triggered=discrepancy>18
    points=np.random.default_rng(60000+seed).uniform(-1.5,1.5,(512,3))
    points=points[np.max(abs(points),axis=1)>1]
    truth=env.acceleration(points)
    true_powers,true_w=env.equation()
    support={p for p,a in zip(true_powers,true_w) if a}
    results=[]
    curves={}
    for method in ('keep','auto','always'):
        wide=method=='always' or (method=='auto' and triggered)
        learner=Scientist('active',seed,wide)
        for i,y in initial.history:
            learner.update(i,y)
        learner.X=np.vstack([learner.X,features(CHECKS,learner.powers)])
        learner.available=np.append(learner.available,np.ones(len(CHECKS),dtype=bool))
        for j,y in enumerate(validation):
            learner.update(len(GRID)+j,y)
        weights,indices,post=learner.best()
        if details:
            curves[method]=trajectory(lambda pts:features(pts,learner.powers)@weights)
        err=features(points,learner.powers)@weights-truth
        exact={learner.powers[j] for j in indices}==support
        results.append([seed,case,method,confidence,discrepancy,int(triggered),len(learner.models),
                        int(exact),post,float(np.sqrt(np.mean(err**2))),formula(learner.powers,weights)])
    return (results,curves) if details else results


def audit_benchmark():
    rows=[]
    for case in ('clean','noisy','cubic'):
        batch=[r for seed in range(100,200) for r in audit(seed,case)]
        for method in ('keep','auto','always'):
            group=[r for r in batch if r[2]==method]
            print(case,method,[round(float(np.mean([r[i] for r in group])),5) for i in (5,6,7,9)])
        rows.extend(batch)
    with open(ROOT/'discover_audit.csv','w',newline='') as f:
        csv.writer(f).writerows([['seed','case','method','initial_confidence','discrepancy','trigger','models',
                                  'exact_terms','posterior','outer_rmse','formula'],*rows])


def demonstrator(seed,case):
    trace,law,actual,n=trial(seed,case,'active',snapshots=True)
    audit_rows,curves=audit(seed,case,True)
    return trace,law,actual,n,audit_rows,curves


def panel(screen,data,seed,case,stage):
    trace,law,actual,n,audits,curves=data
    screen.fill(BG)
    def text(x,y,msg,color=INK,size=24):
        screen.blit(pg.font.Font(None,size).render(msg,True,color),(x,y))
    text(32,24,'15   /   LAW DISCOVERY',MINT,32)
    text(650,28,f'{case.upper()}     SEED {seed}',GOLD)
    row,guess,path,history=trace[min(stage,9)]
    done=stage>=10
    check=audits[1]
    if done:
        guess=check[-1]
        path=curves['auto']
        n=check[6]
    text(32,86,'Interventions',INK,30)
    text(32,124,'#         x           v           u           a',MUTED)
    for j,(idx,obs) in enumerate(history):
        x,v,u=GRID[idx]
        for left,val in zip((32,85,149,215,280),(str(j+1),f'{x:+.1f}',f'{v:+.1f}',f'{u:+.1f}',f'{obs:+.3f}')):
            text(left,159+29*j,val,MINT if j==len(history)-1 else INK,22)
    text(400,86,'Predicted position over 40 steps',INK,30)
    text(400,122,'Actual',MINT)
    text(490,122,'Model',GOLD)
    box=pg.Rect(400,160,465,210)
    pg.draw.rect(screen,(32,44,63),box,border_radius=8)
    paths=[actual] if path is None else [actual,path]
    low=min(min(a) for a in paths)-.05
    high=max(max(a) for a in paths)+.05
    for i,values in enumerate(paths):
        pts=[(box.left+10+round(t*445/40),box.bottom-10-round(190*(z-low)/(high-low)))
             for t,z in enumerate(values)]
        pg.draw.lines(screen,(MINT,GOLD)[i],False,pts,5 if i==0 else 2)
    text(400,393,f'{n} candidates    Top weight {(check[8] if done else row[7]):.3f}',MUTED)
    text(400,426,'a = '+guess,GOLD,27)
    text(32,485,'Six extra checks' if done else 'Collecting evidence',MINT,28)
    if done:
        status='Expanded' if check[5] else 'Kept original terms'
        text(32,521,f'{status}    Discrepancy {check[4]:.1f}    Threshold 18',INK)
        text(32,555,'Simulator    a = '+law,MINT,26)
    else:
        text(32,521,'After ten trials, test the model at six new settings.',MUTED)
    text(32,615,'N   case      RIGHT   next seed      R   replay      SPACE   pause      ESC   exit',MUTED,22)


def demo():
    screen=pg.display.set_mode((910,665))
    pg.display.set_caption('NeuroCatch 15 | Law discovery')
    seed=101
    cases=('cubic','clean','noisy')
    index=tick=0
    paused=False
    data=None
    while True:
        for e in pg.event.get():
            if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                return
            if e.type==pg.KEYDOWN:
                if e.key==pg.K_SPACE:
                    paused=not paused
                elif e.key in (pg.K_n,pg.K_RIGHT,pg.K_r):
                    if e.key==pg.K_n:
                        index=(index+1)%len(cases)
                    if e.key==pg.K_RIGHT:
                        seed+=1
                    tick=0
                    data=None
        if data is None:
            data=demonstrator(seed,cases[index])
        panel(screen,data,seed,cases[index],tick//23)
        pg.display.flip()
        if not paused:
            tick=min(tick+1,230)
        g.clock.tick(30)


if __name__=='__main__':
    if watch:
        demo()
    else:
        benchmark()
        audit_benchmark()
    pg.quit()
