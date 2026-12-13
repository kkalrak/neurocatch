"""Visible RGB surface -> visual observations -> NeuroCatch 06 controller."""
from types import SimpleNamespace as Obj
import csv, random, math, json
from statistics import mean
from dream import BASE, Dreamer, load_pair, ROOT, run, g, watch

pg=g.pygame
MODEL=ROOT/'vision_shapes.json'


def glyph(d):
    box=pg.Surface((16,22))
    box.fill(g.DARK_BG)
    box.blit(g.small_font.render(str(d),True,g.WHITE),(1,2))
    return box


DIGITS=[glyph(i) for i in range(10)]


def signature(s):
    return pg.image.tobytes(s,'RGB')


TEMPLATES={signature(s):i for i,s in enumerate(DIGITS)}


def render(game):
    screen=g.screen
    screen.fill(g.DARK_BG)
    for obj in [game.player,*game.enemies,*game.bullets,*game.ebullets]:
        obj.draw()
    pg.draw.rect(screen,g.DARK_BG,(0,616,480,24))
    for x,label in [(8,'Score'),(176,'Lives')]:
        screen.blit(g.small_font.render(label,True,g.WHITE),(x,619))
    for x,d in zip([72,88,104,120,236],f'{game.score:04d}{max(0,game.player.lives)}'):
        screen.blit(DIGITS[int(d)],(x,617))
    return screen


def numbers(screen):
    values=[TEMPLATES[signature(screen.subsurface((x,617,16,22)))] for x in (72,88,104,120,236)]
    return sum(v*10**(3-i) for i,v in enumerate(values[:4])),values[4]


def boxes(surface,color):
    return pg.mask.from_threshold(surface,color,(1,1,1,255)).get_bounding_rects()


def red(screen):
    return [r for r in boxes(screen.subsurface((0,0,480,616)),g.RED) if r.w>=3 and r.h>=6]


def cluster(rects):
    # Unsupervised two-means on width and height. Assign the smaller class to shots.
    samples=[(r.w,r.h) for r in rects]
    centers=[min(samples),max(samples)]
    for _ in range(15):
        groups=[[],[]]
        for pt in samples:
            groups[int(math.dist(pt,centers[1])<math.dist(pt,centers[0]))].append(pt)
        centers=[tuple(map(mean,zip(*group))) if group else c for group,c in zip(groups,centers)]
    return sorted(centers)


class Eye:
    def __init__(self,centers):
        self.centers=centers
        self.last=[[],[]]
        self.x=240
        self.y=590

    def scan(self,screen):
        parts=boxes(screen.subsurface((0,540,480,76)),g.BLUE)
        if parts:
            r=max(parts,key=lambda a:a.w*a.h)
            if r.w>=35:
                self.x=r.centerx-1
                self.y=540+r.centery-1
        return self.x,self.y

    def detect(self,screen):
        current=[[],[]]
        for r in red(screen):
            typ=min(range(2),key=lambda i:math.dist(r.size,self.centers[i]))
            if typ and r.w<14:
                continue
            if not typ and r.w>12:
                continue
            current[typ].append(Obj(x=r.centerx-typ,y=r.centery,rect=r,age=1,vx=0,vy=0))
        for kind,group in enumerate(current):
            remaining=self.last[kind].copy()
            for o in group:
                def cost(p):
                    return math.hypot(o.x-p.x-p.vx,o.y-p.y-p.vy)
                prev=min(remaining,key=cost,default=None)
                if prev and cost(prev)<33:
                    remaining.remove(prev)
                    o.vx,o.vy=o.x-prev.x,o.y-prev.y
                    o.age=prev.age+1
        self.last=current
        return current


class PixelPolicy:
    def __init__(self,seed,centers):
        b,w=load_pair(BASE)
        self.ai=Dreamer(b,w,seed,'rollout')
        self.eye=Eye(centers)
        self.frame=0
        self.prev=None
        self.score,self.lives=0,3

    def choose(self,screen):
        # No game objects or action labels cross the observation boundary.
        self.frame+=1
        x,y=self.eye.scan(screen)
        speed=round(self.ai.world.velocity('player')[0])
        if self.prev:
            self.ai.motor(self.prev[0],x,self.prev[1],speed)
        score,lives=numbers(screen)
        if self.frame>1:
            self.ai.energy=max(0,min(100,self.ai.energy-0.11+8*((score-self.score)//10)))
            self.ai.damage=max(0,min(100,self.ai.damage-0.025+25*(self.lives-lives)))
        self.score,self.lives=score,lives
        if self.frame%4==0:
            self.eye.detect(screen)
        incoming,enemies=self.eye.last
        scene=Obj(player=Obj(x=x,y=y,speed=speed),frame=self.frame,enemies=enemies,ebullets=incoming)
        a=self.ai.act(scene)
        self.prev=x,a
        return a


class Bridge:
    def __init__(self):
        self.action=0
    def state(self,*args):
        pass
    def choose(self,_):
        return self.action
    def update(self,*args):
        pass


def train():
    random.seed(73)
    rng=random.Random(74)
    bridge=Bridge()
    game=g.Game(bridge)
    samples=[]
    for i in range(1200):
        bridge.action=rng.randint(-1,1)
        _,done=game.step()
        if i%4==0:
            samples.extend(red(render(game)))
        if done:
            game.reset()
    centers=cluster(samples)
    MODEL.write_text(json.dumps(centers))
    print('centers',centers,flush=True)
    return centers


def grade(stats,detected,actual):
    targets=[o for o in actual if 15<=o.y<=600]
    predictions=[o for o in detected if 15<=o.y<=600]
    stats[0]+=len(targets)
    stats[1]+=len(predictions)
    for obj in predictions:
        delta=lambda t:math.hypot(t.x-obj.x,t.y-obj.y)
        closest=min(targets,key=delta,default=None)
        if closest and delta(closest)<=8:
            stats[2]+=1
            stats[3]+=delta(closest)
            targets.remove(closest)


def overlay(policy):
    for group,color in zip(policy.eye.last,[(255,192,85),(100,240,205)]):
        for o in group:
            pg.draw.rect(g.screen,color,o.rect.inflate(4,4),1)
            if o.age>1:
                pg.draw.line(g.screen,color,(o.x,o.y),(o.x+o.vx,o.y+o.vy),2)
    pg.draw.circle(g.screen,(100,240,205),(policy.eye.x,policy.eye.y),28,1)
    g.screen.blit(g.small_font.render(f'PIXEL   Frame {policy.frame}   Relearns {policy.ai.errors}',True,g.WHITE),(10,8))


def play(seed,centers,show=False,limit=2400):
    random.seed(seed)
    policy=PixelPolicy(seed,centers)
    bridge=Bridge()
    game=g.Game(bridge)
    move=game.player.move
    game.player.move=lambda a:move(-a if game.frame>900 else a)
    stats=[[0,0,0,0] for _ in range(2)]
    err=0
    for frame in range(1,limit+1):
        bridge.action=policy.choose(render(game))
        if frame%4==0:
            grade(stats[0],policy.eye.last[0],game.ebullets)
            grade(stats[1],policy.eye.last[1],game.enemies)
        err+=abs(policy.eye.x-game.player.x)
        if show:
            for e in pg.event.get():
                if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                    return None
            overlay(policy)
            pg.display.flip()
            g.clock.tick(60)
        _,done=game.step()
        if done:
            break
    return ['pixel',seed,game.score,frame,3-game.player.lives,err/frame,*stats[0],*stats[1]]


def benchmark():
    centers=train()
    rows=[]
    for seed in range(700,720):
        b,w=load_pair(BASE)
        ai=Dreamer(b,w,seed,'rollout')
        ref=run(ai.data,seed,controller=ai)
        rows.extend([['coords',seed,*ref[2:5],*['']*9],play(seed,centers)])
    with open(ROOT/'vision.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','score','frames','damage','player_mae',
            'shot_n','shot_pred','shot_tp','shot_distance','enemy_n','enemy_pred','enemy_tp','enemy_distance'],*rows])
    for subset in [rows[::2],rows[1::2]]:
        print(subset[0][0],[mean(r[i] for r in subset) for i in range(2,5)])
    print('player',mean(r[5] for r in rows[1::2]))
    for i in (6,10):
        n,p,t,d=[sum(r[j] for r in rows[1::2]) for j in range(i,i+4)]
        print(n,p,t,t/n,t/p,d/t)


if __name__=='__main__':
    if watch:
        pg.display.set_caption('NeuroCatch 07 | Pixel vision')
        centers=json.loads(MODEL.read_text()) if MODEL.exists() else train()
        for seed in range(700,730):
            if play(seed,centers,True) is None:
                break
    else:
        benchmark()
    pg.quit()
