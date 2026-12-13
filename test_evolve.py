import unittest
from unittest.mock import patch
import evolve as e


class EvolutionTests(unittest.TestCase):
    def test_default_traits_match_original(self):
        original=e.Session(8000)
        child=e.Life(8000,e.Member(e.Traits(1,8,50,55,.12)),False)
        for _ in range(300):
            if not original.world.energy:
                break
            original.step()
            child.step()
            self.assertEqual(original.world.read(),child.world.read())

    def test_hints_are_local_and_unverified(self):
        member=e.Member(e.founders(0)[0].traits,8000,frozenset({(0,0)}))
        local=e.Descendant(8000,member)
        self.assertNotIn((0,0),local.supplies)
        self.assertGreater(local.inspection_value((0,0)),12)
        self.assertFalse(e.Descendant(8001,member).hints)

    def test_matched_selection(self):
        pop=e.founders(0)
        group=e.finish(e.cohort(pop,8000,False))
        drift,selected,inherited=[e.reproduce(pop,group,0,0,p) for p in e.POLICIES]
        for a,b,c in zip(drift,selected,inherited):
            self.assertGreaterEqual(group[b.parent].result()[4],group[a.parent].result()[4])
            self.assertEqual((b.parent,b.traits),(c.parent,c.traits))
            self.assertFalse(b.hints)
            for value,(lo,hi) in zip(e.astuple(c.traits),e.LIMITS):
                self.assertTrue(lo<=value<=hi)

    def test_viewer(self):
        old=e.pg.display.get_surface().get_size()
        events=[[],[e.pg.event.Event(e.pg.KEYDOWN,key=e.pg.K_RIGHT)],[e.pg.event.Event(e.pg.QUIT)]]
        try:
            with patch.object(e.pg.event,'get',side_effect=events):
                e.demo()
        finally:
            e.pg.display.set_mode(old)
