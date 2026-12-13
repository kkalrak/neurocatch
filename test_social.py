import csv
import unittest
from unittest.mock import patch

import social as s


class SocialTests(unittest.TestCase):
    def world(self, mode='selected'):
        return s.Commons(40000, s.founders(0), mode)

    def test_one_refill_even_on_last_step_of_energy(self):
        winners = []
        for reverse in (False, True):
            w = self.world()
            point = w.sources[1]
            for a in w.agents:
                a.pos, a.energy = point, 1
            if reverse:
                w.agents.reverse()
            w.step()
            self.assertEqual(w.contests, 1)
            self.assertEqual(sum(a.misses for a in w.agents), s.N - 1)
            self.assertEqual(sum(a.energy for a in w.agents), 28)
            self.assertEqual(w.ready[point], s.DELAY)
            winners.append([a.index for a in w.agents if a.charges])
        self.assertEqual(winners[0], winners[1])

    def test_station_cooldown_and_outage(self):
        w = self.world()
        a = w.agents[0]
        point = w.sources[1]
        w.resolve(w.offline(), [a], [])
        w.resolve(point, [a], [])
        w.time = s.DELAY - 1
        w.resolve(point, [a], [])
        self.assertEqual((a.charges, a.misses), (1, 2))
        w.time += 1
        w.resolve(point, [a], [])
        self.assertEqual(a.charges, 2)

    def test_local_observation_is_distinct_from_radio(self):
        for mode in ('silent', 'alone'):
            w = self.world(mode)
            point = w.sources[1]
            user, near, far = w.agents[:3]
            near.pos = next(p for p, route in w.paths[point].items() if len(route) == 2)
            far.pos = next(p for p, route in w.paths[point].items() if len(route) == 3)
            for event in w.resolve(point, [user], w.agents):
                w.broadcast(*event)
            self.assertEqual(point in near.known, mode == 'silent')
            self.assertNotIn(point, far.known)
            self.assertEqual(w.log, [])

    def test_reputation_requires_verification_once(self):
        a = self.world().agents[0]
        a.hear(1, (2, 3), True)
        a.hear(1, (3, 3), True)
        self.assertEqual(a.checked, 0)
        a.observe((2, 3), False, 5)
        a.hear(1, (2, 3), False)
        a.observe((2, 3), False, 10)
        self.assertEqual((a.checked, a.trust[1]), (1, -1))
        self.assertEqual(a.belief((3, 3), False), 0)
        self.assertEqual(a.belief((3, 3), True), 1)
        self.assertEqual(a.belief((2, 3), True), -2)

    def test_false_reports_do_not_expose_ground_truth(self):
        w = self.world('inverted')
        sender, receiver = w.agents[:2]
        point = w.sources[1]
        w.broadcast(sender, point, True)
        self.assertEqual(receiver.belief(point, False), -1)
        self.assertFalse(receiver.known)
        self.assertEqual(receiver.checked, 0)
        self.assertEqual(sender.false, 1)

    def test_no_communication_bonus_in_selection(self):
        w = self.world().finish()
        children = s.breed(w, 0, 0)
        for a in w.agents:
            a.true = 100 * a.index
            a.false = 200 * (s.N - a.index)
        self.assertEqual(children, s.breed(w, 0, 0))

    def test_matched_holdouts_and_replay(self):
        with open(s.ROOT / 'social.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        train = {r['map'] for r in rows if r['phase'] == 'train'}
        test = [r for r in rows if r['phase'] == 'test']
        maps = {r['map'] for r in test}
        self.assertTrue(train.isdisjoint(maps))
        self.assertEqual(len(maps), s.RUNS * 4)
        self.assertEqual(len(test), len(maps) * len(s.MODES))
        for mode in s.MODES:
            self.assertEqual({r['map'] for r in test if r['mode'] == mode}, maps)
        _, final = s.train(0)
        for r in test[:len(s.MODES)]:
            w = s.held_out(final, 0, r['mode']).finish()
            self.assertEqual(list(map(str, w.row(0, 'test', s.GENERATIONS))), list(r.values()))

    def test_viewer(self):
        old = s.pg.display.get_surface().get_size()
        keys = [s.pg.K_n, s.pg.K_m, s.pg.K_RIGHT, s.pg.K_r, s.pg.K_ESCAPE]
        events = [[s.pg.event.Event(s.pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(s.pg.event, 'get', side_effect=events), patch.object(s.g, 'clock'):
                s.demo()
        finally:
            s.pg.display.set_mode(old)
