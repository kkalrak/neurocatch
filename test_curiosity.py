import math
import unittest
from unittest.mock import Mock, patch
from curiosity import Channel, Curious, Memory, episode, laboratory
from integrated import g


class CuriosityTests(unittest.TestCase):
    def test_noise_is_uncertain_but_uninformative(self):
        c=Channel(3)
        self.assertAlmostEqual(c.bonus('info'),math.log(3)/2)
        c.observe(0)
        c.observe(1)
        self.assertEqual(c.noise,1)
        self.assertAlmostEqual(c.bonus('info'),0)
        self.assertAlmostEqual(c.bonus('entropy'),math.log(3))

    def test_repetition(self):
        c=Channel(3)
        for _ in range(5):
            c.observe(2)
        self.assertAlmostEqual(c.noise,1/82)
        self.assertLess(c.bonus('info'),0.05)
        with self.assertRaises(ValueError):
            c.observe(3)

    def test_rest_and_reopen(self):
        r=laboratory(44,'info')
        self.assertGreater(r[7],0)
        self.assertEqual(r[8],0)
        self.assertEqual(r,laboratory(44,'info'))

    def test_bonus_can_be_outweighed(self):
        a=Curious(Memory(),3,'info')
        a.channels[0].observe(0)
        a.channels[0].observe(1)
        self.assertEqual(a.select({-1:-2.,0:0.,1:-2.},True),0)
        self.assertNotEqual(a.select({-1:-0.01,0:0.,1:-0.01},True),0)

    def test_epsilon_preserves_original(self):
        expected,_=episode(123,'integrated',Memory(),limit=150)
        actual,_=episode(123,'epsilon',Memory(),limit=150,agent_factory=Curious)
        self.assertEqual(expected[1:],actual[1:])

    def test_live_loop(self):
        with patch.object(g,'clock',Mock()):
            row,stopped=episode(1100,'info',Memory(),True,700,Curious)
        self.assertFalse(stopped)
        self.assertEqual(row[9],1)
