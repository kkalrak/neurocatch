import csv
import unittest
from unittest.mock import patch

import reciprocity as r


class ReciprocityTests(unittest.TestCase):
    def world(self, mode='selected', policy=r.Policy(0, 0, 1, 1)):
        return r.Encounter(60000, [policy] * r.N, mode)

    def test_trust_changes_only_on_local_verification(self):
        a = self.world().agents[0]
        a.hear(1, (1, 1), True)
        a.hear(1, (2, 2), True)
        self.assertEqual(a.checked, 0)
        a.observe((1, 1), False, 10)
        self.assertEqual(a.belief((2, 2), False), 0)
        a.hear(1, (1, 1), False)
        a.observe((1, 1), False, 20)
        self.assertEqual((a.checked, a.breaks, a.repairs), (1, 1, 0))
        a.observe((2, 2), True, 30)
        self.assertEqual((a.trust[1], a.repairs), (0, 1))
        self.assertEqual(a.verified, {1})

    def test_already_known_reports_can_affect_trust_but_are_not_new(self):
        a = self.world().agents[0]
        for i in range(4):
            a.observe((i, 2), True, 5)
            a.hear(1, (i, 2), True)
        self.assertEqual((a.trust[1], a.checked), (2, 4))
        self.assertFalse(a.verified)

    def test_permanent_distrust_and_bounds(self):
        a = self.world('permanent').agents[0]
        for _ in range(4):
            a.check(1, False)
        self.assertEqual(a.trust[1], -2)
        for _ in range(5):
            a.check(1, True)
        self.assertEqual((a.trust[1], a.breaks, a.repairs), (-1, 1, 0))

    def test_only_private_trust_carries_across_islands(self):
        prev = self.world()
        a = prev.agents[2]
        a.hear(0, (2, 3), True)
        a.observe((2, 3), True, 15)
        for mode, expected in [('selected', 1), ('reset', 0)]:
            new = r.Encounter(60001, r.founders(0), mode, prev)
            b = new.agents[2]
            self.assertEqual(b.trust[0], expected)
            self.assertIsNot(a.trust, b.trust)
            self.assertFalse(b.known or b.claims or b.retry or b.verified or b.checked)
            self.assertEqual(new.agents[0].trust[2], 0)

    def test_directed_delivery_is_delayed_and_unique(self):
        w = self.world()
        a, b, c = w.agents[:3]
        a.trust[b.index] = 1
        a.trust[c.index] = -1
        point = w.sources[0]
        w.broadcast(a, point, True)
        w.broadcast(a, point, True)
        self.assertFalse(b.claims)
        self.assertEqual(len(w.pending), 1)
        self.assertEqual(w.opportunities, 2*(r.N-1)-1)
        w.step()
        self.assertTrue(b.claims[point][a.index])
        self.assertFalse(c.claims)
        self.assertFalse(w.pending)

    def test_untargeted_preserves_expected_volume(self):
        for mode, count in [('selected', 1), ('untargeted', 2)]:
            w = self.world(mode)
            a, b, c = w.agents[:3]
            a.trust[b.index] = 1
            for other in w.agents[3:]:
                other.energy = 0
            with patch.object(r.random.Random, 'random', return_value=.49):
                w.broadcast(a, w.sources[0], True)
            self.assertEqual((w.opportunities, len(w.pending)), (2, count))

    def test_mutual_exchange_spans_maps_and_counts_each_pair_once(self):
        s = r.Series(60000, r.founders(0), 'silent')
        for episode, expected in enumerate([0, 1, 1, 1]):
            w = s.world
            a, b = w.agents[:2]
            (a if episode == 0 else b).verified.add(1 if episode == 0 else 0)
            w.time = r.LIMIT - 1
            s.step()
            self.assertEqual(s.row(0, 0, 'test')['mutual_pairs'], expected)
            s.advance()
        totals = s.totals.copy()
        s.step()
        self.assertEqual(s.totals, totals)
        self.assertTrue(s.done())

    def test_fitness_is_cumulative_and_has_no_message_bonus(self):
        s = r.Series(60000, r.founders(0), 'selected')
        rows = list(s.play(0, 0, 'train'))
        self.assertEqual(sum(t[0] for t in s.totals), sum(row['steps'] for row in rows))
        self.assertEqual(sum(t[1] for t in s.totals), sum(row['energy'] for row in rows))
        children = r.breed(s, 0, 0)
        for a in s.world.agents:
            a.true = 100 * a.index
            a.trust = [2] * r.N
        self.assertEqual(children, r.breed(s, 0, 0))

    def test_paired_maps_and_exact_replay(self):
        with open(r.ROOT / 'reciprocity.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        train = {row['map'] for row in rows if row['phase'] == 'train'}
        self.assertEqual(len(train), r.RUNS*r.GENERATIONS*r.ROUNDS)
        tests = [row for row in rows if row['phase'] == 'test']
        maps = {row['map'] for row in tests}
        self.assertTrue(train.isdisjoint(maps))
        self.assertEqual(len(maps), r.RUNS*r.ROUNDS)
        for mode in r.MODES:
            self.assertEqual({row['map'] for row in tests if row['mode'] == mode}, maps)
        for rep in (0, r.PILOT):
            actual = [{k: str(v) for k, v in row.items()} for row in r.run(rep)]
            self.assertEqual(actual, [row for row in rows if row['rep'] == str(rep)])

    def test_viewer(self):
        old = r.pg.display.get_surface().get_size()
        keys = [r.pg.K_SPACE, r.pg.K_n, r.pg.K_RIGHT, r.pg.K_m,
                r.pg.K_g, r.pg.K_r, r.pg.K_ESCAPE]
        events = [[r.pg.event.Event(r.pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(r.pg.event, 'get', side_effect=events), patch.object(r.g, 'clock'):
                r.demo()
        finally:
            r.pg.display.set_mode(old)
