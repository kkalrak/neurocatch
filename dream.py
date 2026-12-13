"""A learned local motion model and an offline three-action risk table."""
import csv, json, math
from collections import deque
from statistics import mean
from adaptive import ROOT, bucket, run, save, g, watch
from plastic import Cortex, PlasticBody

BASE=ROOT/'dream_start.json'
MEM=ROOT/'dream_memory.json'
H=16
ACTIONS=(-1,0,1)


class World:
    def __init__(self):
        self.motion={c:[0,0,0] for c in ('enemy','incoming','player')}
        self.table={}
        self.dreams=0

    def add(self,c,x,y):
        row=self.motion[c]
        row[0]+=x
        row[1]+=y
        row[2]+=1

    def velocity(self,c):
        x,y,n=self.motion[c]
        return x/max(1,n),y/max(1,n)

    def risks(self,brain,dx,dy):
        # Relative incoming position. Assume free movement for this short horizon.
        vx,vy=self.velocity('incoming')
        speed=self.velocity('player')[0]
        scores=[0.,0.,0.]
        for t in range(1,H+1):
            if abs(dy+t*vy)<15:
                for i,a in enumerate(ACTIONS):
                    gap=dx+t*(vx-a*speed)
                    scores[i]=max(scores[i],brain.predict('danger',bucket(gap)))
        return scores

    def rest(self,brain):
        # Distill model rollouts into a compact table by bootstrapping
        # from the previous night's predictions, never updating real observations.
        for ix in range(-23,24):
            for iy in range(-18,3):
                key=f'{ix},{iy}'
                scores=self.risks(brain,6*ix,6*iy)
                old=self.table.get(key,scores)
                self.table[key]=[0.25*p+0.75*q for p,q in zip(old,scores)]
                self.dreams+=3

    def recall(self,dx,dy):
        return self.table.get(f'{round(dx/6)},{round(dy/6)}',(0.,0.,0.))


class Dreamer(PlasticBody):
    def __init__(self,brain,world,seed,mode,learning=False,verify=False):
        super().__init__(brain,seed,mode)
        self.world=world
        self.learning=learning
        self.verify=verify
        self.history=deque(maxlen=H)
        self.trajectory_errors={c:[0.,0.,0] for c in ('enemy','incoming')}
        self.paths=[]
        self.changed=0

    def tick(self,game,previous_score,lives,old):
        super().tick(game,previous_score,lives,old)
        if not (self.learning or self.verify):
            return
        now={o:(kind,o.x,o.y) for kind,objects in
             [('enemy',game.enemies),('incoming',game.ebullets)] for o in objects}
        if self.learning:
            if old!=game.player.x and 25<game.player.x<455:
                self.world.add('player',abs(old-game.player.x),0)
            if self.history:
                for obj,(kind,x,y) in now.items():
                    prior=self.history[-1].get(obj)
                    if prior:
                        self.world.add(kind,x-prior[1],y-prior[2])
        if self.verify and len(self.history)==H:
            for obj,(kind,x,y) in now.items():
                prior=self.history[0].get(obj)
                if prior:
                    vx,vy=self.world.velocity(kind)
                    dx,dy=x-prior[1],y-prior[2]
                    row=self.trajectory_errors[kind]
                    row[0]+=math.hypot(dx-H*vx,dy-H*vy)
                    row[1]+=math.hypot(dx,dy)
                    row[2]+=1
        self.history.append(now)

    def plan(self,game):
        goal=super().plan(game)
        p=game.player
        if self.mode=='base':
            return goal
        self.paths=[]
        danger=[0.,0.,0.]
        for b in game.ebullets:
            dx,dy=b.x-p.x,b.y-p.y
            if abs(dx)>138 or not -108<=dy<=12:
                continue
            risk=(self.world.recall(dx,dy) if self.mode=='dream'
                  else self.world.risks(self.brain,dx,dy))
            danger=[max(i,j) for i,j in zip(danger,risk)]
            self.paths.append((b.x,b.y))
        if max(danger)-min(danger)<0.02:
            return goal
        speed=self.world.velocity('player')[0]
        options=[]
        for i,a in enumerate(ACTIONS):
            dest=p.x+a*speed*H
            if 25<=dest<=455:
                options.append((danger[i]+0.001*abs(dest-goal),dest))
        chosen=min(options)[1]
        self.changed+=int(chosen!=goal)
        return chosen

    def draw(self,screen):
        super().draw(screen)
        text=f'Horizon {H}    Imagined {self.world.dreams}    Overrides {self.changed}'
        screen.blit(g.small_font.render(text,True,(250,205,116)),(10,156))
        vx,vy=self.world.velocity('incoming')
        for x,y in self.paths:
            for t in range(2,H+1,2):
                g.pygame.draw.circle(screen,(255,172,91),(round(x+vx*t),round(y+vy*t)),2)


def store_pair(b,w,path):
    save(dict(brain=vars(b),world=vars(w)),path)


def load_pair(path):
    data=json.loads(path.read_text())
    b,w=Cortex(),World()
    b.__dict__.update(data['brain'])
    w.__dict__.update(data['world'])
    return b,w


def train():
    brain=Cortex.load(ROOT/'plastic_start.json')
    w=World()
    for seed in range(12):
        agent=Dreamer(brain,w,seed,'random',True)
        run(agent.data,seed,'random',False,controller=agent)
        w.rest(brain)
    store_pair(brain,w,BASE)
    return brain,w


def benchmark():
    b,w=train()
    rows=[]
    for mode in ('base','rollout','dream'):
        for seed in range(500,520):
            agent=Dreamer(b,w,seed,mode,verify=True)
            r=run(agent.data,seed,controller=agent)
            metrics=[]
            for err,still,n in agent.trajectory_errors.values():
                metrics.extend([err/n,still/n,n])
            rows.append([mode,seed,*r[2:5],agent.changed,*metrics])
        print(mode,[round(mean(r[i] for r in rows[-20:]),4) for i in range(2,12)])
    with open(ROOT/'dream.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','score','frames','damage','overrides',
          'enemy_error','enemy_static','enemy_n','incoming_error','incoming_static','incoming_n'],*rows])


if __name__=='__main__':
    if watch:
        g.pygame.display.set_caption('NeuroCatch 06 | World model')
        b,w=load_pair(MEM if MEM.exists() else BASE) if MEM.exists() or BASE.exists() else train()
        for _ in range(30):
            seed=6000+b.games
            agent=Dreamer(b,w,seed,'dream',True)
            r=run(agent.data,seed,learn=True,show=True,controller=agent)
            b.rest()
            w.rest(b)
            store_pair(b,w,MEM)
            if r[-1]:
                break
    else:
        benchmark()
    g.pygame.quit()
