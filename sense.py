"""Learn action-conditioned motion from unlabeled RGB frames."""
import csv, json, random
from collections import Counter
from pathlib import Path
from statistics import mean
import numpy as np
from pilot import g, watch

pg=g.pygame
ROOT=Path(__file__).resolve().parent
MEM=ROOT/'sense_memory.json'


class Input:
    action=0
    def state(self,*_): pass
    def choose(self,_): return self.action
    def update(self,*_): pass


def render(game):
    g.screen.fill(g.DARK_BG)
    for obj in [game.player,*game.enemies,*game.bullets,*game.ebullets]:
        obj.draw()
    return g.screen.copy()


def components(image):
    # Estimate the dominant background from a sparse spatial sample.
    pixels=pg.surfarray.pixels2d(image)
    colors,counts=np.unique(pixels[::24,::24],return_counts=True)
    bg=image.unmap_rgb(int(colors[counts.argmax()]))
    del pixels
    image.set_colorkey(bg)
    mask=pg.mask.from_surface(image)
    image.set_colorkey(None)
    rects=[
        r for r in mask.get_bounding_rects() if r.width*r.height>=12]
    return bg,rects


def shape(r):
    return f'{round(r.w/4)},{round(r.h/4)}'


def difference(a,b):
    return pg.surfarray.pixels2d(a)!=pg.surfarray.pixels2d(b)


class Sense:
    def __init__(self):
        self.hist={}
        self.steps=0
        self.reset()

    def reset(self):
        self.prev=[]
        self.pred=None
        self.last=None
        self.action=0
        self.focus=None
        self.delta=None
        self.err=self.still=0

    def save(self,path):
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(steps=self.steps,hist=self.hist)))
        tmp.replace(path)

    @classmethod
    def load(cls,path):
        obj=cls()
        data=json.loads(path.read_text())
        obj.hist={k:Counter(v) for k,v in data['hist'].items()}
        obj.steps=data['steps']
        return obj

    def key(self,r,vel,a):
        return f'{shape(r)}|{vel}|{a}'

    def forecast(self,r,vel,a):
        for v,act in [(vel,a),(vel,'*'),('*',a),('*','*')]:
            h=self.hist.get(self.key(r,v,act))
            if h and h.total()>=3:
                return tuple(map(int,h.most_common(1)[0][0].split(',')))
        return (0,0)

    def observe(self,image,learn=True):
        self.bg,rects=components(image)
        if self.pred is not None:
            self.delta=difference(image,self.pred)
            self.err=int(self.delta.sum())
            self.still=int(difference(image,self.last).sum())
            heat=self.delta.reshape(15,32,20,32).sum(axis=(1,3))
            ix,iy=np.unravel_index(heat.argmax(),heat.shape)
            self.focus=pg.Rect(int(ix)*32,int(iy)*32,32,32) if self.err else None
            if learn:
                self.steps+=1
        # Match the most surprising region first, then the remaining foreground.
        if self.focus:
            rects.sort(key=lambda r:not r.colliderect(self.focus))
        old=self.prev.copy()
        self.current=[]
        for r in rects:
            candidates=[i for i,(p,v,dx,dy) in enumerate(old)
                        if abs(p.w-r.w)<=3 and abs(p.h-r.h)<=3 and
                        abs(p.x-r.x)<=14 and abs(p.y-r.y)<=14]
            vel='new'
            if candidates:
                def cost(i):
                    p,_,dx,dy=old[i]
                    return abs(p.x+dx-r.x)+abs(p.y+dy-r.y)
                p,pv,_,_=old.pop(min(candidates,key=cost))
                vel=f'{r.centerx-p.centerx},{r.centery-p.centery}'
                if learn:
                    for v in (pv,'*'):
                        for act in (self.action,'*'):
                            key=self.key(p,v,act)
                            self.hist.setdefault(key,Counter())[vel]+=1
            self.current.append((r,vel))
        self.last=image

    def explore(self,rng):
        # Favor commands with fewer observations in the attended context.
        region=[item for item in self.current if self.focus and item[0].colliderect(self.focus)]
        context=region or self.current
        def visits(a):
            return sum(sum(self.hist.get(self.key(r,v,a),{}).values()) for r,v in context)
        return min((-1,0,1),key=lambda a:visits(a)+rng.random())

    def predict(self,action):
        self.action=action
        pred=self.last.copy()
        self.prev=[]
        for r,v in self.current:
            pred.fill(self.bg,r)
            dx,dy=self.forecast(r,v,action)
            self.prev.append((r,v,dx,dy))
        self.last.set_colorkey(self.bg)
        for r,v,dx,dy in self.prev:
            pred.blit(self.last,(r.x+dx,r.y+dy),r)
        self.last.set_colorkey(None)
        self.pred=pred


def episode(model,seed,frames,learn,display=None):
    random.seed(seed)
    rng=random.Random(9000+seed)
    bridge=Input()
    game=g.Game(bridge)
    model.reset()
    model.observe(render(game),learn)
    total=static=0
    for t in range(1,frames+1):
        bridge.action=model.explore(rng) if display else rng.randint(-1,1)
        model.predict(bridge.action)
        _,done=game.step()
        model.observe(render(game),learn)
        total+=model.err
        static+=model.still
        if display:
            for event in pg.event.get():
                if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
                    return None
            draw(display,model,t)
            g.clock.tick(30)
        if done:
            break
    return seed,t,total,static,1-total/max(1,static)


def draw(display,m,t):
    display.fill((12,18,29))
    for x,title,img in [(12,'OBSERVED',m.last),(508,'PREDICTED',m.pred)]:
        display.blit(g.small_font.render(title,True,(122,232,203)),(x,10))
        display.blit(img,(x,38))
    if m.focus:
        pg.draw.rect(display,(255,173,68),m.focus.move(12,38),2)
    overlay=pg.Surface((480,640))
    pg.surfarray.pixels2d(overlay)[m.delta]=overlay.map_rgb((255,101,180))
    overlay.set_colorkey((0,0,0))
    display.blit(overlay,(508,38))
    msg=f'Step {m.steps}     Patterns {sum(k.endswith("|*|*") for k in m.hist)}     Error {m.err} px     Copy baseline {m.still} px'
    display.blit(g.small_font.render(msg,True,g.WHITE),(12,689))
    pg.display.flip()


def benchmark():
    model=Sense()
    episode(model,80,1000,True)
    model.save(ROOT/'sense_start.json')
    rows=[]
    keys=['DARK_BG','RED','BLUE','WHITE','YELLOW']
    original=[getattr(g,k) for k in keys]
    try:
        for palette,colors in [('original',original),('changed',[(210,215,205),(80,40,154),(190,65,13),(5,9,25),(10,140,99)])]:
            for k,c in zip(keys,colors):
                setattr(g,k,c)
            batch=[episode(model,seed,300,False) for seed in range(820,826)]
            rows.extend([[palette,*row] for row in batch])
            print(palette,model.steps,[mean(r[i]/r[1] for r in batch) for i in (2,3)],mean(r[4] for r in batch),flush=True)
        blind=Sense()
        blind.hist={k:v for k,v in model.hist.items() if k.endswith('|*')}
        batch=[episode(blind,seed,300,False) for seed in range(820,826)]
        rows.extend([['changed_no_action',*row] for row in batch])
        print('no_action',mean(r[2]/r[1] for r in batch))
    finally:
        for k,c in zip(keys,original):
            setattr(g,k,c)
    with open(ROOT/'sense.csv','w',newline='') as f:
        csv.writer(f).writerows([['palette','seed','frames','wrong_pixels','copy_wrong_pixels','reduction'],*rows])


if __name__=='__main__':
    if watch:
        display=pg.display.set_mode((1000,720))
        g.screen=pg.Surface((480,640))
        pg.display.set_caption('NeuroCatch 08 | Sensory prediction')
        model=Sense.load(MEM) if MEM.exists() else Sense()
        for i in range(30):
            result=episode(model,10000+model.steps,1200,True,display)
            model.save(MEM)
            if result is None:
                break
    else:
        benchmark()
    pg.quit()
