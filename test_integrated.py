"""Checks for pixel-only observations, adaptation and session boundaries."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock, patch
from integrated import Agent, Memory, episode, render, g, save, Input


class IntegrationTests(unittest.TestCase):
    def test_body_found_from_interventions(self):
        game = g.Game(Input())
        game.player.y = 350
        agent = Agent(Memory(), 51)
        for sign in [1,-1]:
            for _ in range(65):
                action = agent.choose(render(game).copy())
                game.player.move(sign*action)
            self.assertIsNotNone(agent.owner)
            self.assertLessEqual(abs(agent.owner.rect.centery-350),1)
            self.assertGreater(sign*agent.gain,0)
        self.assertGreaterEqual(agent.changes,1)

    def test_frozen_surface(self):
        game = g.Game(Input())
        pixels = render(game).copy()
        game.score = 240
        game.player.lives = 1
        game.player.x = 40
        render(game)
        agent = Agent(Memory(),2)
        for _ in range(25):
            agent.choose(pixels)
        self.assertEqual(agent.hud,(0,3))
        self.assertIsNone(agent.owner)

    def test_motion_direction(self):
        game = g.Game(Input())
        agent = Agent(Memory(),42)
        game.bullets=[g.Bullet(70,360,0,-10)]
        game.ebullets=[g.Bullet(200,160,0,6)]
        for _ in range(4):
            agent.choose(render(game))
            for obj in game.bullets+game.ebullets:
                obj.move()
        estimates={round(row[1]) for row in agent.memory.motion.values()}
        self.assertTrue({6,-10}.issubset(estimates))

    def test_memory(self):
        m=Memory()
        m.associate('a',1,0)
        m.associate('b',0,0.05)
        m.observe('a',0,2)
        m.rest()
        self.assertAlmostEqual(m.effects['a'][0],0.95)
        self.assertNotIn('b',m.effects)
        with TemporaryDirectory() as d:
            path=Path(d)/'session.json'
            save(vars(m),path)
            self.assertEqual(vars(m),vars(Memory.load(path)))

    def test_live_loop(self):
        m=Memory()
        with patch.object(g,'clock',Mock()):
            row,quit_now=episode(1005,'integrated',m,True,800)
        self.assertFalse(quit_now)
        self.assertGreater(row[7],0.80)
        self.assertEqual(m.games,1)
        self.assertTrue(m.motion)
