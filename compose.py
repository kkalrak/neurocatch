"""Experiment 14: infer a hidden composition, then plan with it."""
import csv
import random
from collections import deque
from itertools import product
from statistics import mean
from concepts import BG, MINT, GOLD, INK, MUTED, entropy, image_features, ROOT, g, pg, watch

STATES=tuple(range(16))
POLICIES=('active','random','lookup','depth4')
CASES=('pair','triple','four','unrelated')


def picture(state):
    image=pg.Surface((64,64))
    image.fill(BG)
    pg.draw.circle(image,MINT,(8+16*(state%4),8+16*(state//4)),4)
    return image


def read(image):
    (x,y),*_=image_features(image)
    return (y//16)*4+x//16


def learn(machine):
    # The learner observes one image pair per input, without the permutation.
    table=[None]*len(STATES)
    for before,after in machine:
        table[read(before)]=read(after)
    return tuple(table)


def execute(tables,program,start):
    path=[start]
    for key in program:
        path.append(tables[key][path[-1]])
    return path


def compose(tables,program):
    return tuple(execute(tables,program,s)[-1] for s in STATES)


def programs(tables,depth):
    # Deduplicate by behavior. Keep a shortest explanation for each map.
    rules={}
    for length in range(1,depth+1):
        for keys in product(range(len(tables)),repeat=length):
            rules.setdefault(compose(tables,keys),keys)
    return rules


def plan(tables,start,goal,limit=4):
    queue=deque([(start,())])
    seen={start}
    while queue:
        state,path=queue.popleft()
        if state==goal:
            return path
        if len(path)>=limit:
            continue
        for i,table in enumerate(tables):
            nxt=table[state]
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt,path+(i,)))
    return None


class Inference:
    def __init__(self,rules,policy,seed):
        self.rules=rules
        self.pool=list(rules)
        self.policy=policy
        self.rng=random.Random(seed)
        self.history=[]

    def remaining(self):
        return [s for s in STATES if all(s!=r[0] for r in self.history)]

    def probe(self):
        options=self.remaining()
        if self.policy=='random':
            return self.rng.choice(options)
        return max(options,key=lambda s:entropy([row[s] for row in self.pool]))

    def observe(self,s,result):
        if s not in self.remaining():
            raise ValueError('Repeated intervention')
        matches=[row for row in self.pool if row[s]==result]
        self.history.append((s,result,len(matches)))
        self.pool=matches

    def infer(self):
        if self.pool:
            return self.pool[0]
        # A forced prediction remains possible after rejecting the hypothesis family.
        return min(self.rules,key=lambda row:sum(row[s]!=v for s,v,_ in self.history))


def library(seed):
    rng=random.Random(seed+34000)
    env=[tuple(rng.sample(STATES,len(STATES))) for _ in range(5)]
    tables=[learn((picture(i),picture(row[i])) for i in STATES) for row in env]
    return env,tables,programs(tables,3),programs(tables,1),programs(tables,4)


def task(env,rules,seed,case):
    rng=random.Random(seed+51000)
    while True:
        if case=='unrelated':
            hidden=tuple(rng.sample(STATES,len(STATES)))
            program=()
        else:
            length={'pair':2,'triple':3,'four':4}[case]
            program=tuple(rng.randrange(5) for _ in range(length))
            hidden=compose(env,program)
        if case in ('pair','triple'):
            if len(rules[hidden])==len(program):
                break
        elif hidden not in rules:
            break
    start,goal=rng.sample(STATES,2)
    return hidden,program,start,goal


def experiment(lib,seed,case,policy):
    env,tables,rules,singles,deep=lib
    hidden,program,start,goal=task(env,rules,seed,case)
    candidates={'lookup':singles,'depth4':deep}.get(policy,rules)
    agent=Inference(candidates,policy,seed)
    # The goal is hidden from the probe selector.
    for _ in range(3):
        s=agent.probe()
        agent.observe(s,read(picture(hidden[s])))
    inferred=agent.infer()
    accuracy=mean(int(inferred[s]==hidden[s]) for s in agent.remaining())
    actual=[env[0],env[1],hidden]
    predicted=[tables[0],tables[1],inferred]
    route=plan(predicted,start,goal)
    path=execute(actual,route or (),start)
    oracle=plan(actual,start,goal)
    essential=oracle is not None and plan(actual[:2],start,goal) is None
    success=path[-1]==goal
    record=[seed,case,policy,*[n for _,_,n in agent.history],accuracy,int(inferred==hidden),
            int(not agent.pool),int(oracle is not None),int(essential),int(success)]
    return record,agent,program,start,goal,route,path,hidden


def benchmark():
    rows=[]
    for world in range(30):
        lib=library(world)
        for i in range(10):
            for case in CASES:
                for policy in POLICIES:
                    rows.append(experiment(lib,world*10+i,case,policy)[0])
    with open(ROOT/'compose.csv','w',newline='') as f:
        csv.writer(f).writerows([['task','case','policy','after1','after2','after3','heldout_accuracy',
                                  'exact','rejected','reachable','requires_x','success'],*rows])
    for case in CASES:
        for policy in POLICIES:
            batch=[r for r in rows if r[1:3]==[case,policy]]
            essential=[r for r in batch if r[-2]]
            print(case,policy,[round(mean(r[j] for r in batch),4) for j in range(6,12)],
                  sum(r[-1] for r in essential),len(essential))


def letters(program,alphabet='ABCDE'):
    return '  >  '.join(alphabet[i] for i in program) if program else '---'


def panel(screen,data,stage,case,policy):
    row,agent,program,start,goal,route,path,hidden=data
    screen.fill(BG)
    def text(x,y,msg,color=INK,size=23):
        screen.blit(pg.font.Font(None,size).render(msg,True,color),(x,y))
    text(30,22,'14   /   RULE COMPOSITION',MINT,30)
    text(527,25,f'TASK {row[0]}    {case.upper()}    {policy.upper()}',GOLD)
    text(30,84,'Which rules make X?',INK,34)
    text(30,126,f'Basic rules A to E     |     {len(agent.rules)} hypotheses',MUTED)
    for i,(s,v,n) in enumerate(agent.history):
        y=178+44*i
        text(30,y,f'Probe {i+1}',MUTED)
        if stage>i:
            text(137,y,f'{s:02}  >  {v:02}',INK,26)
            text(264,y,f'{n} remaining',MINT if n else GOLD)
    ready=stage>=3
    if ready:
        text(30,334,'Predicted X' if agent.pool else 'No match / fallback',GOLD)
        text(30,366,letters(agent.rules[agent.infer()]),INK,32)
        text(30,429,'Plan using A, B and X',MUTED)
        text(30,460,letters(route,'ABX') if route else 'No plan within four moves',INK,26)
    text(493,84,'Reach the gold tile',INK,34)
    def tile(s):
        return pg.Rect(495+82*(s%4),145+82*(s//4),77,77)
    for s in STATES:
        rect=tile(s)
        pg.draw.rect(screen,(37,48,69),rect,border_radius=7)
        text(rect.x+6,rect.y+4,f'{s:02}',MUTED,19)
    pg.draw.rect(screen,GOLD,tile(goal),3,border_radius=7)
    step=min(max(0,stage-3),len(path)-1)
    for s in path[:step]:
        pg.draw.circle(screen,MINT,tile(s).center,5)
    pg.draw.circle(screen,MINT,tile(path[step]).center,14)
    if ready and step==len(path)-1:
        text(495,485,'GOAL' if path[-1]==goal else 'MISSED',MINT if path[-1]==goal else GOLD)
        text(30,526,'Actual X    '+(letters(program) if program else 'Unrelated')+
             f'       Held-out accuracy   {row[6]:.1%}',GOLD)
    text(30,586,'N   task type       D   depth 3 / 4       RIGHT   next       SPACE   pause       ESC   exit',MUTED,22)


def demo():
    screen=pg.display.set_mode((880,630))
    pg.display.set_caption('NeuroCatch 14 | Composition')
    task_id=3
    case_index=1
    policy='active'
    tick=0
    paused=False
    data=None
    while True:
        for e in pg.event.get():
            if e.type==pg.QUIT or (e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE):
                return
            if e.type==pg.KEYDOWN:
                if e.key==pg.K_SPACE:
                    paused=not paused
                if e.key in (pg.K_n,pg.K_d,pg.K_RIGHT):
                    if e.key==pg.K_n:
                        case_index=(case_index+1)%len(CASES)
                    elif e.key==pg.K_d:
                        policy='depth4' if policy=='active' else 'active'
                    else:
                        task_id+=1
                    data=None
        case=CASES[case_index]
        if data is None:
            tick=0
            data=experiment(library(task_id//10),task_id,case,policy)
        panel(screen,data,tick//25,case,policy)
        pg.display.flip()
        if not paused:
            tick+=1
            if tick>=275:
                task_id+=1
                data=None
        g.clock.tick(30)


if __name__=='__main__':
    demo() if watch else benchmark()
    pg.quit()
