import unittest
from unittest.mock import Mock,patch
import numpy as np
import discover as d


class DiscoveryTests(unittest.TestCase):
    def test_grammar(self):
        self.assertEqual(len(d.grammar(False)[1]),175)
        self.assertEqual(len(d.grammar(True)[1]),377)
        for case in d.CASES:
            for i in range(4):
                sim=d.Simulator(i,case)
                powers,coef=sim.equation()
                np.testing.assert_allclose(d.features(d.GRID,powers)@coef,sim.acceleration(d.GRID),atol=1e-12)

    def test_posterior_against_batch(self):
        agent=d.Scientist('active',3)
        sim=d.Simulator(3,'noisy')
        for _ in range(10):
            i=agent.next_trial()
            agent.update(i,sim.observe(i))
        x=agent.X[[i for i,_ in agent.history]]
        y=np.array([v for _,v in agent.history])
        for j,terms in enumerate(agent.models):
            a=x[:,terms]
            weights=np.linalg.solve(a.T@a+np.eye(len(terms))*agent.noise,a.T@y)
            np.testing.assert_allclose(agent.mu[j,list(terms)],weights,atol=1e-9)
        self.assertAlmostEqual(agent.probabilities().sum(),1.)
        with self.assertRaises(ValueError):
            agent.update(i,0.)

    def test_no_control(self):
        s=d.Scientist('passive',2)
        for _ in range(10):
            i=s.next_trial()
            self.assertEqual(d.GRID[i,2],0)
            s.update(i,0.)

    def test_audit(self):
        for row in d.CHECKS:
            self.assertFalse(np.any(np.all(d.GRID==row,axis=1)))
        keep,auto,always=d.audit(101,'cubic')
        self.assertEqual((keep[7],auto[7],always[7]),(0,1,1))
        self.assertAlmostEqual(auto[9],always[9])
        self.assertEqual(d.audit(101,'clean')[1][5],0)

    def test_preview(self):
        s=d.pg.Surface((910,665))
        for case in ('clean','noisy','cubic'):
            data=d.demonstrator(101,case)
            for i in (0,9,10):
                d.panel(s,data,101,case,i)
        original=d.pg.display.get_surface().get_size()
        try:
            with patch.object(d.pg.event,'get',side_effect=[[],[d.pg.event.Event(d.pg.QUIT)]]),patch.object(d.g,'clock',Mock()) as clock:
                d.demo()
                clock.tick.assert_called_once_with(30)
        finally:
            d.g.screen=d.pg.display.set_mode(original)
