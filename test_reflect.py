import unittest
from unittest.mock import Mock,patch
from tempfile import TemporaryDirectory
from pathlib import Path
import csv
from collections import Counter
import numpy as np
import reflect as r


class ReliabilityTests(unittest.TestCase):
    def test_split(self):
        a={s for stream in r.TRAIN for _,s in r.tasks(stream)}
        b={s for stream in r.TEST for _,s in r.tasks(stream)}
        self.assertEqual((len(a),len(b)),(304,304))
        self.assertFalse(a&b)

    def test_fit(self):
        m=r.Judge().fit([[0],[1],[2],[3]],np.array([0,0,1,1]))
        self.assertLess(m.predict([0]),m.predict([3]))

    def test_no_future_samples(self):
        world,seed=next(r.tasks(80))
        x,y=world.sample(48,seed)
        bank=r.Library()
        a=r.candidates(bank,x,y,12,{})
        y[12:]=999
        x[12:]=0
        b=r.candidates(bank,x,y,12,{})
        self.assertEqual(bank.age,0)
        self.assertEqual(a[0].features,b[0].features)
        np.testing.assert_array_equal(a[1].model.weights,b[1].model.weights)

    def test_limit_and_early_stop(self):
        world,seed=next(r.tasks(80))
        x,y=world.sample(48,seed)
        for value,expected in [(.79,48),(.80,12)]:
            judge=Mock()
            judge.predict.return_value=value
            bank=r.Library()
            trace=r.decide(bank,x,y,'adaptive',judge)
            self.assertEqual(trace[-1][0],expected)
            self.assertEqual(bank.age,1)

    def test_matching(self):
        with open(r.ROOT/'reflect.csv') as f:
            base=Counter((v['stream'],v['samples']) for v in csv.DictReader(f) if v['policy']=='adaptive')
        with open(r.ROOT/'reflect_shuffle.csv') as f:
            trials=list(csv.DictReader(f))
        for i in range(10):
            self.assertEqual(base,Counter((v['stream'],v['samples']) for v in trials if int(v['repeat'])==i))

    def test_demo(self):
        old=r.pg.display.get_surface().get_size()
        try:
            with TemporaryDirectory() as tmp,patch.object(r,'MEM',Path(tmp)/'demo.json'),patch.object(
                r.pg.event,'get',side_effect=[[],[r.pg.event.Event(r.pg.KEYDOWN,key=r.pg.K_SPACE)],
                                             [r.pg.event.Event(r.pg.QUIT)]]),patch.object(r.g,'clock',Mock()):
                r.demo()
                self.assertEqual(r.Library.load(r.MEM).age,1)
        finally:
            r.g.screen=r.pg.display.set_mode(old)
