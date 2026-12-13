import unittest
from unittest.mock import patch,Mock
import numpy as np
import expand as e


class SearchTests(unittest.TestCase):
    def test_expression(self):
        X=np.array([[.1,.2,-.7],[-1.,.3,.4]])
        tree=('*',('sin',('+','v','x')),'x')
        np.testing.assert_allclose(e.evaluate(tree,X,{}),X[:,0]*np.sin(X[:,0]+X[:,1]))
        self.assertEqual(e.size(tree),6)
        self.assertEqual(len(e.grow(e.VARIABLES)),18)

    def test_nested_search(self):
        w=e.World('nested',100)
        X,y=w.sample(48,100)
        best,trace=e.search(X,y)
        self.assertEqual(len(trace),4)
        self.assertTrue(all(a[2].score>=b[2].score for a,b in zip(trace,trace[1:])))
        self.assertIn('sin',e.name(best.tree))
        points=e.test_points(100)[1]
        self.assertLess(e.loss(best.predict(points),w(points)),.01)

    def test_same_prefix(self):
        w=e.World('wave',119)
        for small,large in zip(w.sample(12,119),w.sample(48,119)):
            np.testing.assert_allclose(small,large[:12])

    def test_refit_prior(self):
        term=('*','u','x')
        X=np.random.default_rng(73).uniform(-1,1,(48,3))
        y=2.3*X[:,0]*X[:,2]-.4*X[:,1]
        best,trace=e.search(X,y,term)
        self.assertEqual(best.tree,term)
        self.assertEqual(trace[1][0],'reuse')
        np.testing.assert_allclose(best.predict(X),y,atol=1e-9)

    def test_linear_stop_and_trim(self):
        X=np.random.default_rng(31).normal(size=(48,3))
        best,trace=e.search(X,X[:,1])
        self.assertEqual(best.terms,('v',))
        self.assertEqual(len(trace),1)
        self.assertFalse(best.tree)

    def test_holdout(self):
        inside,outside=e.test_points(100)
        self.assertLessEqual(abs(inside).max(),1.5)
        self.assertTrue((np.max(abs(outside),axis=1)>1.5).all())

    def test_demo(self):
        old=e.pg.display.get_surface().get_size()
        try:
            events=[[],[e.pg.event.Event(e.pg.KEYDOWN,key=k) for k in (e.pg.K_m,e.pg.K_s)],
                    [e.pg.event.Event(e.pg.QUIT)]]
            with patch.object(e.pg.event,'get',side_effect=events),patch.object(e.g,'clock',Mock()) as clock:
                e.demo()
                self.assertEqual(clock.tick.call_count,2)
        finally:
            e.g.screen=e.pg.display.set_mode(old)
