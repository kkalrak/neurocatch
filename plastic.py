"""Sparse distance-tuned hidden neurons with online and offline plasticity."""
import csv, json, math, random
from statistics import mean
from adaptive import ROOT, fresh, run, save, g, watch
from homeostasis import Body

MEMORY=ROOT/'plastic_memory.json'
CHANNELS=('shots','danger')


class Cortex:
    def __init__(self,mode='grow_protect_replay'):
        self.mode=mode
        self.games=0
        self.births=self.pruned=self.replayed=0
        self.buffer=[]
        self.bias={c:-2.5 for c in CHANNELS}
        self.units={c:{str(i):[0.,0] for i in range(11) if mode.startswith('full')} for c in CHANNELS}
        self.residual={c:[0.]*11 for c in CHANNELS}
        self.clock={c:0 for c in CHANNELS}

    @property
    def size(self):
        return sum(map(len,self.units.values()))

    def predict(self,c,k):
        # Each unit fires iff |distance_bin - center| < 0.5.
        unit=self.units[c].get(str(k))
        z=self.bias[c]+(unit[0] if unit else 0)
        return 1/(1+math.exp(-z))

    def learn(self,c,k,y,offline=False):
        err=y-self.predict(c,k)
        units=self.units[c]
        key=str(k)
        if not offline:
            self.clock[c]+=1
            self.buffer.append((c,k,y))
            if len(self.buffer)>192:
                self.buffer.pop(0)
            if self.mode.startswith('grow'):
                if key not in units:
                    self.residual[c][k]=0.94*self.residual[c][k]+err
                    if abs(self.residual[c][k])>1.8:
                        units[key]=[0.,self.clock[c]]
                        self.residual[c][k]=0.
                        self.births+=1
                else:
                    units[key][1]=self.clock[c]
                for center,(weight,last) in list(units.items()):
                    protected='keep' in self.mode or ('protect' in self.mode and abs(weight)>=0.85)
                    if self.clock[c]-last>240 and not protected:
                        del units[center]
                        self.pruned+=1
        if key in units:
            units[key][0]+=0.23*err
        self.bias[c]+=0.025*err

    def rest(self):
        if self.mode.endswith('replay'):
            samples=self.buffer.copy()
            random.Random(800+self.games).shuffle(samples)
            for sample in samples:
                self.learn(*sample,offline=True)
            self.replayed+=len(samples)
        self.games+=1
        self.buffer.clear()

    @classmethod
    def load(cls,path):
        obj=cls()
        obj.__dict__.update(json.loads(path.read_text()))
        return obj


class PlasticBody(Body):
    def __init__(self,brain,seed,mode='body'):
        data=fresh()
        data['games']=brain.games
        super().__init__(data,seed,mode)
        self.brain=brain
        self.events=[]

    def record(self,c,k,y):
        self.events.append((c,k,int(y)))
        super().record(c,k,y)
        if self.mode!='random':
            self.brain.learn(c,k,int(y))

    def plan(self,game):
        # Build a read-only probability snapshot for the existing planner.
        original=self.data
        self.data={c:[[p,1-p] for p in (self.brain.predict(c,k) for k in range(11))] for c in CHANNELS}
        try:
            return super().plan(game)
        finally:
            self.data=original

    def draw(self,screen):
        super().draw(screen)
        b=self.brain
        text=f'Units {b.size}/22    Born {b.births}    Pruned {b.pruned}    Replay {b.replayed}'
        screen.blit(g.small_font.render(text,True,(163,220,255)),(10,134))


def collect(seed):
    obj=PlasticBody(Cortex(),seed,'random')
    run(obj.data,seed,'random',switch=False,learn=True,controller=obj)
    return obj.events


def fit(brain,batches):
    for batch in batches:
        for event in batch:
            brain.learn(*event)
        brain.rest()
    return brain


def benchmark():
    training=[collect(i) for i in range(12)]
    testing=[collect(i) for i in range(330,360)]
    rows=[]
    play_rows=[]
    for mode in ('bias','full','full_replay','grow','grow_replay','grow_protect','grow_keep_replay','grow_protect_replay'):
        b=fit(Cortex(mode),training)
        if mode=='grow_protect_replay':
            save(vars(b),ROOT/'plastic_start.json')
        if mode.endswith('replay'):
            for seed in range(400,420):
                obj=PlasticBody(b,seed)
                result=run(obj.data,seed,controller=obj)
                play_rows.append([mode,seed,*result[2:5],(obj.loss/result[3])**0.5])
            print('play',mode,[round(mean(r[i] for r in play_rows[-20:]),3) for i in range(2,6)],flush=True)
        for seed,events in enumerate(testing,330):
            def loss(channel):
                return mean((b.predict(c,k)-y)**2 for c,k,y in events if c==channel)
            rows.append([mode,seed,b.size,b.births,b.pruned,b.replayed,loss('shots'),loss('danger')])
        print(mode,rows[-1][2:6],[round(mean(r[i] for r in rows[-30:]),6) for i in (6,7)])
    with open(ROOT/'plastic_play.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','score','frames','damage','rms'],*play_rows])
    with open(ROOT/'plastic.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','units','births','pruned','replayed','shots_brier','danger_brier'],*rows])


if __name__=='__main__':
    if watch:
        g.pygame.display.set_caption('NeuroCatch 05 | Structural plasticity')
        base=ROOT/'plastic_start.json'
        b=Cortex.load(MEMORY if MEMORY.exists() else base) if MEMORY.exists() or base.exists() else Cortex()
        for _ in range(30):
            seed=3000+b.games
            agent=PlasticBody(b,seed)
            row=run(agent.data,seed,controller=agent,show=True,learn=True)
            b.rest()
            save(vars(b),MEMORY)
            if row[-1]:
                break
    else:
        benchmark()
    g.pygame.quit()
