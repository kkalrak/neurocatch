"""Body regulation experiment. The simulator translates events into body changes."""
import csv
from statistics import mean
from math import sqrt
from adaptive import Learner, ROOT, aim, bucket, g, load_memory, run, save, watch

MEMORY=ROOT/'body_memory.json'
TARGET=80
LIMIT=2400


def probability(row):
    return row[0]/sum(row)


class Body(Learner):
    def __init__(self,data,seed,mode='body'):
        super().__init__(data,seed,mode)
        self.energy=TARGET
        self.damage=0
        self.loss=0
        self.low=0

        self.travel=0

    def tick(self,game,previous_score,lives,old):
        # One removal is worth ten points in the existing simulator.
        recovered=(game.score-previous_score)//10
        hurt=lives-game.player.lives
        self.energy=max(0,min(100,self.energy-0.11+8*recovered))
        self.damage=max(0,min(100,self.damage-0.025+25*hurt))
        self.loss+=(self.energy-TARGET)**2+self.damage**2
        self.low+=int(self.energy<30)
        self.travel+=abs(game.player.x-old)


    def plan(self,game):
        if self.mode=='stage3':
            return super().plan(game)
        p=game.player
        enemies=[e for e in game.enemies if e.y<p.y-15]
        threats=[b.x for b in game.ebullets if -10<=p.y-b.y<=90]
        if not enemies and not threats:
            return p.x
        energy,damage=self.energy,self.damage
        if self.mode.startswith('fixed'):
            energy,damage=int(self.mode[5:]),0
        elif self.mode=='energy_only':
            damage=0
        # Expected change in squared deviation for a single predicted event.
        e=max(0,energy-1.1)
        d=max(0,damage-0.25)
        gain=(e-TARGET)**2-(min(100,e+8)-TARGET)**2
        harm=min(100,d+25)**2-d*d
        best=-float('inf')
        goal=p.x
        for x in range(30,451,12):
            v=-0.07*abs(x-p.x)
            if enemies:
                v+=gain*probability(self.data['shots'][bucket(aim(x,enemies))])
            if threats:
                gap=min(abs(x-b) for b in threats)
                v-=harm*probability(self.data['danger'][bucket(gap)])
            if v>best:
                goal,best=x,v
        return goal

    def draw(self,screen):
        for j,(name,v,color) in enumerate([('Energy',self.energy,(86,220,186)),('Damage',self.damage,(255,125,99))]):
            y=80+25*j
            screen.blit(g.small_font.render(f'{name} {v:4.1f}',True,color),(10,y))
            g.pygame.draw.rect(screen,(45,50,70),(145,y+3,310,10))
            g.pygame.draw.rect(screen,color,(145,y+3,round(3.1*v),10))
            if j==0:
                g.pygame.draw.line(screen,g.WHITE,(393,y),(393,y+16),2)


def trial(data,seed,mode,show=False):
    body=Body(data,seed,mode)
    row=run(data,seed,mode,learn=show,show=show,controller=body)
    # Record both observed error and a fixed-horizon loss with death penalty.
    t=row[3]
    return row[:5]+[sqrt(body.loss/t),sqrt((body.loss+(LIMIT-t)*10000)/LIMIT),
                    body.low,body.travel,row[-1]]


def benchmark():
    data=load_memory(ROOT/'training.json')
    rows=[]
    for mode in ['stage3','fixed60','fixed72','fixed80','energy_only','body']:
        group=[trial(data,s,mode) for s in range(200,230)]
        rows.extend(group)
        print(mode,[round(mean(r[i] for r in group),2) for i in range(2,9)])
    with open(ROOT/'body.csv','w',newline='') as f:
        csv.writer(f).writerows([['mode','seed','score','frames','hits_taken','rms','penalized_rms','low_frames','travel','quit'],*rows])


if __name__=='__main__':
    if watch:
        g.pygame.display.set_caption('NeuroCatch 04 | Homeostasis')
        data=load_memory(MEMORY)
        for _ in range(30):
            result=trial(data,2000+data['games'],'body',True)
            save(data,MEMORY)
            if result[-1]:
                break
    else:
        benchmark()
    g.pygame.quit()
