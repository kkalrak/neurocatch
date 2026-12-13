"""Identify controllable visual tracks using randomized motor probes."""
import csv, random
from collections import deque
from statistics import mean
from sense import components, pg, g, ROOT, watch

LENGTH=60
PHASES=('normal','reverse','transfer','disconnect')
WINDOW=16


class Track:
    def __init__(self,rect):
        self.rect=rect
        self.samples=deque(maxlen=WINDOW)

    def effect(self):
        # Fraction of movement variance explained by a signed linear response.
        if len(self.samples)<10:
            return 0.,0.
        a,d=zip(*self.samples)
        n=len(a)
        va=sum(x*x for x in a)-sum(a)**2/n
        vd=sum(x*x for x in d)-sum(d)**2/n
        if va<=0 or vd<=0:
            return 0.,0.
        cov=sum(x*y for x,y in self.samples)-sum(a)*sum(d)/n
        return cov*cov/(va*vd),cov/va


class Observer:
    def __init__(self):
        self.tracks=[]

    def update(self,rects,command):
        remaining=self.tracks.copy()
        self.tracks=[]
        for rect in rects:
            def cost(t):
                r=t.rect
                return abs(rect.centerx-r.centerx)+abs(rect.centery-r.centery)+abs(r.w-rect.w)+abs(r.h-rect.h)
            best=min(remaining,key=cost,default=None)
            if best and cost(best)<=16:
                remaining.remove(best)
                best.samples.append((command,rect.centerx-best.rect.centerx))
                best.rect=rect
            else:
                best=Track(rect)
            self.tracks.append(best)
        ranked=sorted(((t.effect(),t) for t in self.tracks),key=lambda pair:pair[0][0],reverse=True)
        if not ranked:
            return None,0
        (score,gain),winner=ranked[0]
        if score<0.80 or (len(ranked)>1 and score-ranked[1][0][0]<0.15):
            return None,0
        return winner,1 if gain>0 else -1


class Lab:
    def __init__(self,seed):
        self.rng=random.Random(seed)
        self.actors=[g.Player() for _ in range(3)]
        heights=[145,310,475]
        self.rng.shuffle(heights)
        for actor,y in zip(self.actors,heights):
            actor.y=y
            actor.x=self.rng.randrange(155,325)

    def step(self,phase,a):
        idx=[0,0,1,None][phase]
        sign=[1,-1,1,0][phase]
        for i,actor in enumerate(self.actors):
            independent=self.rng.choice((-1,0,1))
            actor.move(sign*a if i==idx else independent)
        return self.actors[idx] if idx is not None else None,sign

    def frame(self):
        g.screen.fill(g.DARK_BG)
        for actor in self.actors:
            actor.draw()
        return g.screen.copy()


def display(observer,winner,sign,label,command,t):
    for event in pg.event.get():
        if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
            return False
    for track in observer.tracks:
        score,gain=track.effect()
        color=(111,240,189) if track is winner else (140,155,185)
        pg.draw.rect(g.screen,color,track.rect.inflate(12,12),2)
        msg=f'R2 {score:.2f}    gain {gain:+.1f}'
        pos=max(4,min(305,track.rect.centerx-80))
        g.screen.blit(g.small_font.render(msg,True,color),(pos,track.rect.bottom+13))
    text=[f'{label.upper()}    {t}/{LENGTH}    Probe {command:+d}',
          f'Inferred control: { {1:"normal",-1:"reversed",0:"undetermined"}[sign]}']
    for j,msg in enumerate(text):
        g.screen.blit(g.small_font.render(msg,True,g.WHITE),(16,15+j*28))
    pg.display.flip()
    g.clock.tick(15)
    return True


def experiment(seed,show=False):
    env=Lab(seed)
    probe=random.Random(19000+seed)
    foil=random.Random(27000+seed)
    observers=[Observer(),Observer()]
    initial=components(env.frame())[1]
    for ob in observers:
        ob.update(initial,0)
    rows=[]
    for phase,label in enumerate(PHASES):
        results=[[],[]]
        for t in range(1,LENGTH+1):
            a=probe.choice((-1,0,1))
            target,direction=env.step(phase,a)
            rects=components(env.frame())[1]
            for j,command in enumerate((a,foil.choice((-1,0,1)))):
                ob=observers[j]
                winner,sign=ob.update(rects,command)
                # Only the evaluator sees the true target and mapping.
                ok=(winner is None if target is None else
                    winner is not None and winner.rect.collidepoint(target.x,target.y) and sign==direction)
                results[j].append(int(ok))
                if show and j==0 and not display(ob,winner,sign,label,a,t):
                    return None
        for mode,hits in zip(('aligned','independent'),results):
            stable=next((i+1 for i in range(LENGTH-4) if all(hits[i:i+5])),None)
            rows.append([seed,mode,label,mean(hits),mean(hits[WINDOW:]),stable])
    return rows


def benchmark():
    rows=[]
    for seed in range(20):
        rows.extend(experiment(seed))
    with open(ROOT/'agency.csv','w',newline='') as f:
        csv.writer(f).writerows([['seed','mode','phase','accuracy','after_window','first_five_start'],*rows])
    for phase in PHASES:
        for mode in ('aligned','independent'):
            batch=[r for r in rows if r[1:3]==[mode,phase]]
            delays=[r[5] for r in batch if r[5]]
            print(phase,mode,mean(r[3] for r in batch),mean(r[4] for r in batch),len(delays),mean(delays) if delays else None)


if __name__=='__main__':
    if watch:
        pg.display.set_caption('NeuroCatch 09 | Agency')
        for seed in range(20):
            if experiment(seed,True) is None:
                break
    else:
        benchmark()
    pg.quit()
