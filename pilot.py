import os,sys,random,csv
from statistics import mean
from spikes import Predictor,drive
watch='--watch' in sys.argv
if not watch:
    os.environ['SDL_VIDEODRIVER']='dummy'
    os.environ['SDL_AUDIODRIVER']='dummy'
import arena as g


class Pilot:
    def __init__(self,mode,seed):
        self.mode=mode
        self.net=Predictor()
        self.rng=random.Random(700+seed)
        self.last=None
        self.samples=0

    def state(self,p,enemies,ebullets):
        return p.x,p.speed,max(enemies,key=lambda e:e.y).x if enemies else None

    def choose(self,s):
        x,speed,target=s
        if self.mode=='still':
            return 0
        if self.mode=='random':
            return self.rng.randint(-1,1)
        if self.mode=='known' and self.samples>=90:
            return 0 if target is None else round(max(-1,min(1,(target-x)/speed)))
        if self.last is not None and self.samples<90:
            old,a=self.last
            if 25+speed<=old<=g.WIDTH-25-speed:
                if self.mode=='spiking':
                    self.net.learn(('motor',a),(x-old)//speed)
                self.samples+=1
        a=self.rng.randint(-1,1) if self.samples<90 else (
            0 if target is None else drive(self.net,(target-x)/speed,self.rng))
        self.last=x,a
        return a

    def update(self,*args):
        pass


def play(mode,seed,limit=3600,reverse=False):
    random.seed(seed)
    pilot=Pilot(mode,seed)
    game=g.Game(pilot)
    if reverse:
        move=game.player.move
        game.player.move=lambda action: move(-action)
    if watch:
        g.pygame.display.set_caption('NeuroCatch 02 | Spiking pilot')
    for frame in range(1,limit+1):
        _,done=game.step()
        if watch:
            for event in g.pygame.event.get():
                if event.type==g.pygame.QUIT or (event.type==g.pygame.KEYDOWN and event.key==g.pygame.K_ESCAPE):
                    g.pygame.quit()
                    raise SystemExit
            g.screen.fill(g.DARK_BG)
            for obj in [game.player,*game.enemies,*game.bullets,*game.ebullets]:
                obj.draw()
            for i,msg in enumerate([f'Score {game.score}    Lives {game.player.lives}    Run {seed+1}',
                f'Motor samples {pilot.samples}/90    Spikes {pilot.net.spikes}']):
                g.screen.blit(g.small_font.render(msg,True,g.WHITE),(10,10+i*24))
            g.pygame.display.flip()
            g.clock.tick(60)
        if done:
            break
    return mode,seed,game.score,frame,pilot.samples,reverse


if __name__=='__main__':
    rows=[]
    for reverse in ([False] if watch else [False,True]):
        for mode in (['spiking'] if watch else ['still','random','frozen','spiking','known']):
            group=[play(mode,s,reverse=reverse) for s in range(30)]
            print(reverse,mode,mean(r[2] for r in group),mean(r[3] for r in group))
            rows.extend(group)
    if not watch:
        with open('pilot.csv','w',newline='') as f:
            csv.writer(f).writerows([('mode','seed','score','frames','samples','reverse'),*rows])
    g.pygame.quit()
