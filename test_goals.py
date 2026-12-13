import unittest
from unittest.mock import patch,Mock
import goals as m


class GoalTests(unittest.TestCase):
    def test_connected_levels(self):
        for i in range(25):
            world=m.Island(i)
            self.assertEqual(set(m.routes(m.START,world.cells)),world.cells)
            self.assertEqual(len(world.sources),3)
            self.assertEqual(len(world.signals),12)

    def test_hidden_failure(self):
        a,b=m.Island(11),m.Island(11,False)
        for _ in range(m.OUTAGE):
            self.assertEqual(a.step('sample'),b.step('sample'))
        self.assertEqual(a.observe(),b.observe())
        self.assertLess(a.step('sample').energy,b.step('sample').energy)

    def test_change_goal_after_disappointment(self):
        world=m.Island(8)
        agent=m.Agent(8,'adaptive')
        agent.update(world.observe())
        self.assertFalse(agent.supplies)
        agent.update(world.step('sample'))
        self.assertIn(m.START,agent.supplies)
        world.time=m.OUTAGE
        obs=world.step('sample')
        agent.update(obs)
        self.assertNotIn(m.START,agent.supplies)
        self.assertIn(m.START,agent.failed)
        self.assertTrue(all(c.target!=m.START for c in agent.propose(obs)))

    def test_drive_switch_same_map(self):
        w=m.Island(5)
        a=m.Agent(5,'adaptive')
        a.update(w.observe())
        obs=w.step('sample')
        a.update(obs)
        a.act(obs)
        self.assertNotEqual(a.goal.kind,'restore')
        low=m.Observation(obs.position,2,obs.visible)
        self.assertEqual(a.act(low),'sample')
        self.assertEqual(a.goal.kind,'restore')

    def test_no_outage_control(self):
        a=m.run(201,'adaptive',False)
        b=m.run(201,'no_revision',False)
        self.assertEqual(a[2:],b[2:])

    def test_survival_and_reproducibility(self):
        row=m.run(200,'adaptive')
        self.assertEqual(row,m.run(200,'adaptive'))
        self.assertEqual(sum(row[11:]),row[3])
        self.assertEqual(row[9],1)
        self.assertEqual(row[4],1)
        self.assertEqual(m.run(200,'fixed')[4],0)

    def test_demo(self):
        old=m.pg.display.get_surface().get_size()
        try:
            with patch.object(m.pg.event,'get',side_effect=[[],[m.pg.event.Event(m.pg.KEYDOWN,key=m.pg.K_m)],
                              [m.pg.event.Event(m.pg.QUIT)]]),patch.object(m.g,'clock',Mock()) as clock:
                m.demo()
                self.assertEqual(clock.tick.call_count,2)
        finally:
            m.g.screen=m.pg.display.set_mode(old)
