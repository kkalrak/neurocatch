import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
import organism as o


class OrganismTests(unittest.TestCase):
    def test_only_anonymous_sensors(self):
        world=o.Habitat(700)
        self.assertEqual(set(vars(world.read())),{'tracks','energy','local','symbol'})
        self.assertEqual(len(world.read().tracks),3)
        self.assertEqual(len(world.read().local),5)

    def test_controller_and_spikes(self):
        s=o.Session(700)
        for _ in range(190):
            s.step()
        self.assertEqual(s.mind.body,s.world.owner)
        self.assertEqual(s.mind.rotation,s.world.orientation())
        self.assertGreater(s.mind.motor.spikes,0)
        self.assertGreaterEqual(s.mind.reorientations,1)

    def test_outage_restores(self):
        world=o.Habitat(700)
        world.time=110
        self.assertEqual(world.offline(),o.START)
        self.assertEqual(world.step(4).energy,o.CAPACITY-1)
        world.time=215
        self.assertNotEqual(world.offline(),o.START)
        self.assertEqual(world.step(4).energy,o.CAPACITY)

    def test_recheck(self):
        s=o.Session(700)
        for _ in range(259):
            s.step()
        self.assertGreater(s.mind.recoveries,0)
        self.assertGreater(s.mind.refreshed,0)
        self.assertTrue(s.mind.failed.isdisjoint(s.mind.supplies))

    def test_checkpoint_replays_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'session.json'
            for age in (0,1,110,138,259):
                s=o.Session(700)
                for _ in range(age):
                    s.step()
                o.checkpoint(s,p)
                other=o.restore(p)
                self.assertEqual(other.metrics(),s.metrics())
                for _ in range(180):
                    s.step()
                    other.step()
                    self.assertEqual(s.mind.command,other.mind.command)
                    self.assertEqual(s.world.read(),other.world.read())
                self.assertEqual(s.metrics(),other.metrics())

    def test_energy_exhaustion(self):
        s=o.Session(700,'frozen_motor')
        while s.world.energy and s.world.time<640:
            s.step()
        self.assertEqual(s.world.energy,0)
        with self.assertRaises(ValueError):
            s.world.step(0)

    def test_alternate_map_preserves_checkpoint(self):
        old=o.pg.display.get_surface().get_size()
        try:
            with tempfile.TemporaryDirectory() as tmp,patch.object(o,'SAVE',Path(tmp)/'world.json'),patch.object(
                o.pg.event,'get',side_effect=[[],[o.pg.event.Event(o.pg.KEYDOWN,key=o.pg.K_RIGHT)],
                    [o.pg.event.Event(o.pg.QUIT)]]),patch.object(o.g,'clock',Mock()):
                o.demo()
                saved=o.restore(o.SAVE)
                self.assertEqual((saved.world.seed,saved.world.time),(700,1))
        finally:
            o.g.screen=o.pg.display.set_mode(old)
