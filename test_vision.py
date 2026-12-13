import unittest
from unittest.mock import Mock
from vision import (g,pg,render,numbers,PixelPolicy,Eye,Bridge,MODEL,json,play)


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.centers=json.loads(MODEL.read_text())
        self.game=g.Game(Bridge())

    def test_visible_hud_and_extremes(self):
        for x in (25,240,455):
            self.game.player.x=x
            self.game.score=1230
            self.game.player.lives=2
            s=render(self.game)
            self.assertEqual(numbers(s),(1230,2))
            self.assertEqual(Eye(self.centers).scan(s)[0],x)

    def test_tracks(self):
        e=g.Enemy()
        e.x,e.y=150,80
        self.game.enemies=[e]
        self.game.ebullets=[g.Bullet(280,230,0,6)]
        eye=Eye(self.centers)
        eye.detect(render(self.game))
        self.game.ebullets[0].y+=24
        e.y+=8
        a,b=eye.detect(render(self.game))
        self.assertEqual((a[0].age,a[0].vy,b[0].vy),(2,24,8))

    def test_detached_surface(self):
        policy=PixelPolicy(550,self.centers)
        s=render(self.game).copy()
        self.game.player.x=40
        self.game.score=100
        self.game.player.lives=1
        self.game.enemies=[g.Enemy()]
        render(self.game)
        for _ in range(4):
            policy.choose(s)
        self.assertEqual((policy.eye.x,policy.score,policy.lives),(240,0,3))
        self.assertEqual(policy.eye.last,[[],[]])

    def test_render_loop(self):
        g.clock=Mock()
        result=play(700,self.centers,True,1000)
        self.assertEqual(result[3],1000)
        self.assertLess(result[5],1)
        self.assertGreater(result[8],0)
