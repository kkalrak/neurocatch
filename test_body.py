import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock
from homeostasis import *


class Regulation(unittest.TestCase):
    def setUp(self):
        self.data=load_memory(ROOT/'training.json')
        self.scene=Obj(player=Obj(x=240,y=590,lives=3),enemies=[Obj(x=330,y=300)],ebullets=[])
        self.agent=Body(self.data,5)

    def test_energy(self):
        self.agent.energy=35
        hungry=self.agent.plan(self.scene)
        self.agent.energy=95
        full=self.agent.plan(self.scene)
        self.assertLess(abs(hungry-330),abs(full-330))

    def test_fixed(self):
        self.agent.mode='fixed60'
        goal=self.agent.plan(self.scene)
        self.agent.energy=15
        self.agent.damage=65
        self.assertEqual(goal,self.agent.plan(self.scene))

    def test_bounds(self):
        self.scene.score=100
        self.agent.tick(self.scene,0,3,240)
        self.assertEqual((self.agent.energy,self.agent.damage),(100,0))

    def test_display(self):
        g.clock=Mock()
        result=trial(self.data,200,'body',True)
        self.assertFalse(result[-1])
        self.assertEqual(self.data['games'],13)

    def test_damage(self):
        self.scene.ebullets=[Obj(x=234,y=550)]
        self.agent.energy=35
        first=self.agent.plan(self.scene)
        self.agent.damage=65
        second=self.agent.plan(self.scene)
        self.assertGreater(abs(second-234),abs(first-234))
