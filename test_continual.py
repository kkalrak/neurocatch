import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,Mock
import numpy as np
import continual as c


class ContinualTests(unittest.TestCase):
    def test_combine_without_labels(self):
        lib=c.Library()
        lib.update([('sin','x'),('tanh','u')],True,set())
        X=np.random.default_rng(77).uniform(-1.5,1.5,(48,3))
        y=.8*np.sin(X[:,0])-.4*np.tanh(X[:,2])+.6*X[:,1]
        model,trace=c.learn(lib,'combine',X,y)
        self.assertEqual(len(trace[-1][2]),2)
        np.testing.assert_allclose(model.predict(X),y,atol=1e-8)

    def test_prefix_no_leakage(self):
        X=np.random.default_rng(3).normal(size=(48,3))
        y=X[:,0]+X[:,2]
        a,trace=c.learn(c.Library(),'combine',X,y)
        self.assertEqual(trace[-1][0],12)
        X[12:]*=3
        y[12:]+=400
        b,_=c.learn(c.Library(),'combine',X,y)
        np.testing.assert_allclose(a.weights,b.weights)

    def test_merge_by_behavior(self):
        b=c.Library()
        b.add(('*','x','u'))
        b.add(('*','u','x'))
        b.add(('+',('*','u','x'),('*','u','x')))
        self.assertEqual(len(b.entries),1)
        self.assertEqual(b.merged,2)

    def test_failure_and_expiration(self):
        b=c.Library()
        tree=('sin','v')
        b.update([tree],False,set())
        self.assertFalse(b.entries)
        b.update([tree],True,set())
        b.update([],False,{tree})
        self.assertLess(b.entries[0].trust,.5)
        for _ in range(17):
            b.update([],False,set())
        self.assertEqual(b.retired,1)

    def test_capacity(self):
        b=c.Library()
        b.update([(op,v) for op in ('sin','tanh') for v in c.VARIABLES]+[('*','x','v')],True,set())
        self.assertEqual(len(b.entries),c.LIMIT)
        self.assertEqual(b.retired,1)

    def test_session_resume(self):
        b=c.Library()
        for _ in range(5):
            c.advance(b)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.json'
            b.save(path)
            other=c.Library.load(path)
            self.assertEqual(vars(b),vars(other))
            self.assertEqual(c.advance(b)[:3],c.advance(other)[:3])

    def test_demo(self):
        old=c.pg.display.get_surface().get_size()
        try:
            with tempfile.TemporaryDirectory() as d,patch.object(c,'MEMORY',Path(d)/'m.json'),patch.object(
                c.pg.event,'get',side_effect=[[],[c.pg.event.Event(c.pg.KEYDOWN,key=c.pg.K_RIGHT)],
                                            [c.pg.event.Event(c.pg.QUIT)]]),patch.object(c.g,'clock',Mock()):
                c.demo()
                self.assertEqual(c.Library.load(c.MEMORY).age,2)
        finally:
            c.g.screen=c.pg.display.set_mode(old)
