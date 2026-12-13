import unittest
from unittest.mock import patch,Mock
import concepts
import compose as c


class CompositionTests(unittest.TestCase):
    def test_pixels(self):
        self.assertEqual(tuple(c.read(c.picture(s)) for s in c.STATES),c.STATES)

    def test_order(self):
        rotate=tuple((s+1)%16 for s in c.STATES)
        mirror=tuple(15-s for s in c.STATES)
        self.assertEqual(c.compose([rotate,mirror],(0,1))[0],14)
        self.assertEqual(c.compose([rotate,mirror],(1,0))[0],0)

    def test_deduplicate(self):
        self.assertEqual(c.programs([c.STATES,c.STATES],4),{c.STATES:(0,)})

    def test_rejection(self):
        agent=c.Inference({c.STATES:(0,)},'active',0)
        agent.observe(0,1)
        self.assertFalse(agent.pool)
        self.assertEqual(agent.infer(),c.STATES)
        with self.assertRaises(ValueError):
            agent.observe(0,2)

    def test_plan_limit(self):
        shift=tuple((s+1)%16 for s in c.STATES)
        self.assertEqual(c.plan([shift],0,4),(0,)*4)
        self.assertIsNone(c.plan([shift],0,5))
        self.assertEqual(c.plan([shift],3,3),())

    def test_depth_control(self):
        lib=c.library(22)
        shallow=c.experiment(lib,220,'four','active')
        deep=c.experiment(lib,220,'four','depth4')
        self.assertEqual(shallow[-1],deep[-1])
        self.assertNotIn(shallow[-1],shallow[1].rules)
        self.assertIn(deep[-1],deep[1].rules)
        self.assertEqual(len(deep[1].remaining()),13)

    def test_live_loops(self):
        for demo in (concepts.demo,c.demo):
            old=c.pg.display.get_surface().get_size()
            try:
                with patch.object(c.pg.event,'get',side_effect=[[],[c.pg.event.Event(c.pg.QUIT)]]),patch.object(c.g,'clock',Mock()) as clock:
                    demo()
                    clock.tick.assert_called_once_with(30)
            finally:
                c.g.screen=c.pg.display.set_mode(old)
