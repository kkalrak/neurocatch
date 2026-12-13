"""Online motor adaptation and Beta-Bernoulli outcome learning."""
import csv, json, math, random
from pathlib import Path
from statistics import mean
from functools import lru_cache
from pilot import g, watch
from spikes import Predictor, drive

ROOT = Path(__file__).resolve().parent
MEMORY = ROOT/'experience.json'
H = [0.0]


@lru_cache(maxsize=8192)
def value(yes,no,preference,explore):
    # Negative expected free energy up to a policy-independent constant:
    # expected log preference + mutual information about Bernoulli parameter.
    n=yes+no
    while len(H)<=n:
        H.append(H[-1]+1/len(H))
    p=yes/n
    info=-p*math.log(p)-(1-p)*math.log(1-p)-H[n]+p*H[yes]+(1-p)*H[no]
    return preference*p+explore*info


def fresh():
    return dict(shots=[[1,1] for _ in range(11)],danger=[[1,1] for _ in range(11)],games=0)


def save(data,path=MEMORY):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)


def bucket(dx):
    return min(10,int(abs(dx)//12))


def aim(x,enemies):
    return min((abs(e.x-x) for e in enemies),default=480)


class Learner:
    def __init__(self,data,seed,mode):
        self.data=data
        self.mode=mode
        self.rng=random.Random(seed+930)
        self.net=Predictor()
        self.pending={}
        self.goal=240
        self.moves=0
        self.errors=0

    def plan(self,game):
        p=game.player
        threat=[b.x for b in game.ebullets if -10<=p.y-b.y<=90]
        enemies=[e for e in game.enemies if e.y<p.y-15]
        if not enemies and not threat:
            return p.x
        explore=int(self.mode!='no_info')
        best=-math.inf
        goal=p.x
        for x in range(30,451,12):
            v=-0.0009*abs(x-p.x)
            if enemies:
                v+=value(*self.data['shots'][bucket(aim(x,enemies))],1,explore)
            if threat and self.mode!='no_risk':
                v+=value(*self.data['danger'][bucket(min(abs(x-b) for b in threat))],-6,explore)
            if v>best:
                best,goal=v,x
        return goal

    def act(self,game):
        if self.mode=='random' or self.moves<40:
            return self.rng.randint(-1,1)
        if game.frame%4==0:
            self.goal=self.plan(game)
        return drive(self.net,(self.goal-game.player.x)/game.player.speed,self.rng)

    def motor(self,x,new,a,speed):
        if not 25+speed<=x<=455-speed:
            return
        if self.mode=='fixed' and self.moves>=40:
            return
        key=('motor',a)
        d=(new-x)//speed
        if self.moves>=40 and self.net.predict(key)!=d:
            # Forget contradicted motor association, then sample all actions again.
            self.net=Predictor()
            self.moves=0
            self.errors+=1
        self.net.learn(key,d)
        self.moves+=1

    def record(self,channel,k,outcome):
        self.data[channel][k][int(not outcome)]+=1

    def observe(self,game,lives):
        p=game.player
        for b in game.bullets:
            if b not in self.pending and game.enemies:
                self.pending[b]=bucket(aim(b.x,game.enemies))
        for b,k in list(self.pending.items()):
            if b not in game.bullets:
                self.record('shots',k,b.active)
                del self.pending[b]
        if self.danger:
            k=bucket(min(abs(p.x-x) for x in self.danger))
            self.record('danger',k,lives!=p.lives)


def run(data,seed,mode='online',switch=True,learn=False,show=False,limit=2400,controller=None):
    random.seed(seed)
    agent=controller or Learner(data,seed,mode)
    game=g.Game(agent)
    agent.state=lambda *args: None
    agent.choose=lambda _:agent.act(game)
    move=game.player.move
    game.player.move=lambda a:move(-a if switch and game.frame>900 else a)
    before=0
    quit_now=False
    for i in range(1,limit+1):
        p=game.player
        old,lives=p.x,p.lives
        if learn:
            agent.danger=[b.x for b in game.ebullets if abs(b.y+6-p.y)<15]
        previous_score=game.score
        _,done=game.step()
        if controller is not None:
            controller.tick(game,previous_score,lives,old)
        agent.motor(old,p.x,game.prev_a,p.speed)
        if learn:
            agent.observe(game,lives)
        if i<=900:
            before=game.score
        if show:
            for event in g.pygame.event.get():
                if event.type==g.pygame.QUIT or (event.type==g.pygame.KEYDOWN and event.key==g.pygame.K_ESCAPE):
                    quit_now=True
            g.screen.fill(g.DARK_BG)
            for obj in [p,*game.enemies,*game.bullets,*game.ebullets]:
                obj.draw()
            lines=[f'Run {data["games"]+1}    Score {game.score}    Lives {p.lives}',
                   f'Controls: {"reversed" if i>900 and switch else "normal"}    Relearns {agent.errors}',
                   f'Motor {min(40,agent.moves)}/40    Observations {sum(map(sum,data["shots"]))-22}']
            if controller is not None:
                controller.draw(g.screen)
            for j,line in enumerate(lines):
                g.screen.blit(g.small_font.render(line,True,g.WHITE),(10,10+j*22))
            g.pygame.display.flip()
            g.clock.tick(60)
        if done or quit_now:
            break
    if learn:
        data['games']+=1
    return [mode,seed,game.score,i,3-p.lives,game.score-before,agent.errors,quit_now]


def pretrain():
    data=fresh()
    for seed in range(12):
        run(data,seed,'random',False,True)
    return data


def load_memory(path=MEMORY):
    if path.exists():
        return json.loads(path.read_text())
    initial=ROOT/'training.json'
    return json.loads(initial.read_text()) if initial.exists() else pretrain()


def benchmark():
    data=pretrain()
    save(data,ROOT/'training.json')
    rows=[]
    for mode in ['random','fixed','no_risk','online','no_info','untrained']:
        batch=[run(fresh() if mode=='untrained' else data,s,mode) for s in range(100,120)]
        rows.extend(batch)
        print(mode,[round(mean(r[i] for r in batch),2) for i in range(2,7)],flush=True)
    with open(ROOT/'adaptive.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','score','frames','damage','after_switch','resets','quit'],*rows])


if __name__=='__main__':
    if watch:
        g.pygame.display.set_caption('NeuroCatch 03 | Online learning')
        data=load_memory()
        for _ in range(30):
            row=run(data,1000+data['games'],learn=True,show=True)
            save(data)
            if row[-1]:
                break
    else:
        benchmark()
    g.pygame.quit()
