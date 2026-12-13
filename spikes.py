"""Local spike-based sensorimotor prediction. No score or hit input."""
import random
import csv
from statistics import mean


class Predictor:
    def __init__(self,rate=0.12):
        self.rate = rate
        self.weights = {}
        self.spikes = 0

    def fire(self, key):
        # One context neuron emits a burst. Three leaky integrate-and-fire
        # neurons encode negative, zero and positive displacement.
        weights = self.weights.get(key, [0.18]*3)
        counts = []
        for w in weights:
            v = n = 0
            for _ in range(12):
                v = 0.75*v + w
                if v >= 1:
                    n += 1
                    v = 0
            counts.append(n)
        self.spikes += sum(counts)
        return counts

    def predict(self, key):
        n = self.fire(key)
        return (n[2]-n[0])/max(1,sum(n))

    def learn(self, key, displacement):
        n = self.fire(key)
        row = self.weights.setdefault(key, [0.18]*3)
        for i in range(3):
            sensory = int(i-1 == displacement)
            row[i] = min(1, max(0, row[i]+self.rate*(sensory-n[i]/12)))


def drive(net, gap, rng):
    errors = {a:abs(gap-net.predict(('motor',a))) for a in (-1,0,1)}
    return rng.choice([a for a in errors if errors[a]==min(errors.values())])


def advance(x,d,width):
    if not 0 <= x+d < width:
        d = -d
    return x+d,d


def context(x,d,width):
    return ('vision',d,x==0,x==width-1)


def episode(net,width,x,d,rng,train=False):
    paddle = width//2
    for _ in range(width//2):
        key = context(x,d,width)
        estimate = x+net.predict(key)
        a = rng.choice([-1,0,1]) if train else drive(net,estimate-paddle,rng)
        new = max(0,min(width-1,paddle+a))
        nx,d = advance(x,d,width)
        if train:
            net.learn(key,nx-x)
            if 0 < paddle < width-1:
                net.learn(('motor',a),new-paddle)
        paddle,x = new,nx
    return int(paddle==x)


def evaluate(net,width,starts,seed):
    rng = random.Random(seed)
    return mean(episode(net,width,x,d,rng) for x in starts for d in (-1,1))


if __name__=='__main__':
    rows=[]
    for seed in range(30):
        net=Predictor()
        rng=random.Random(seed)
        for t in range(101):
            if t in (0,1,5,10,25,100):
                for w,starts in [(9,range(1,9,2)),(15,range(15))]:
                    rows.append((seed,t,w,evaluate(net,w,starts,seed+500)))
            if t<100:
                episode(net,9,rng.randrange(0,9,2),rng.choice([-1,1]),rng,True)
    with open('spikes.csv','w',newline='') as f:
        csv.writer(f).writerows([('seed','episodes','width','accuracy'),*rows])
    for t in (0,1,5,10,25,100):
        print(t,[round(mean(r[3] for r in rows if r[1:3]==(t,w)),4) for w in (9,15)])
