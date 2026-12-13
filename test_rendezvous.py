import csv
import unittest
from unittest.mock import patch

import rendezvous as r


class RendezvousTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = next(r.protocols([r.language.PILOT]))

    def test_episode_replays_held_out_language_exactly(self):
        with open(r.ROOT / 'grammar_messages.csv', newline='') as f:
            messages = list(csv.DictReader(f))
        with open(r.ROOT / 'rendezvous.csv', newline='') as f:
            missions = list(csv.DictReader(f))
        self.assertEqual(len(missions), len(messages)*len(r.MODES))
        for mode, field in [('learned', 'decoded'), ('translated', 'decoded_translation'),
                            ('foreign', 'foreign')]:
            rows = [row for row in missions if row['mode'] == mode]
            self.assertEqual([(w['rep'], w['situation'], w['decoded']) for w in rows],
                             [(m['rep'], m['situation'], m[field]) for m in messages])

    def test_joint_presence_and_reward(self):
        for case in range(16):
            w = r.Mission(self.p, case, 'oracle').finish()
            self.assertTrue(w.success)
            self.assertEqual(w.scout, r.LEFT[w.truth[0]])
            self.assertEqual(w.energy[0], r.BUDGET-w.tick+r.REFILL)
            self.assertFalse(r.Mission(self.p, case, 'solo').finish().success)
            row = w.row()
            w.step()
            self.assertEqual(w.row(), row)

    def test_closed_station_needs_relay_and_busy_station_needs_time(self):
        for case in range(16):
            w = r.Mission(self.p, case, 'oracle').finish()
            if w.truth[2] == r.OFFLINE:
                self.assertIn(r.RELAY, w.trails[1])
            if w.truth[2] == r.BUSY:
                self.assertGreaterEqual(w.tick, 11)
            if w.truth[2] == r.LOW:
                self.assertNotIn(r.RISKS[w.truth[0]], w.trails[1])

    def test_distinct_physical_actions_and_energy(self):
        for case in range(16):
            w = r.Mission(self.p, case, 'oracle').finish()
            place, action, _ = w.truth
            self.assertEqual(w.operator.progress, (2, 1, 3, 1)[action])
            self.assertEqual(w.operator.pos, (r.STATIONS if action == r.MOVE else r.RIGHT)[place])
            self.assertEqual(w.energy[1], r.BUDGET+r.REFILL-w.tick-2*(action == r.CHARGE))
            for trail in w.trails:
                for (x, y), (a, b) in zip(trail, trail[1:]):
                    self.assertLessEqual(abs(x-a)+abs(y-b), 1)
                    self.assertIn((a, b), r.terrain(w.seed))

    def test_inspection_is_local_and_can_correct_instruction(self):
        w = r.Mission(self.p, 9, 'learned')
        with self.assertRaises(ValueError):
            w.inspect_pad(r.RIGHT[w.truth[0]])
        self.assertNotEqual(w.request.plan, w.truth)
        w.finish()
        self.assertEqual((w.operator.checks, w.operator.replans), (1, 1))
        self.assertEqual(w.operator.plan, w.truth)
        self.assertTrue(w.success)
        self.assertFalse(r.Mission(self.p, 9, 'unchecked').finish().success)

    def test_no_remote_information_in_search(self):
        worlds = [r.Mission(self.p, i, 'silent') for i in range(16)]
        for _ in range(4):
            for w in worlds:
                self.assertIsNone(w.request.plan)
                w.step()
            self.assertEqual(len({w.operator.pos for w in worlds}), 1)
            self.assertTrue(all(not w.operator.checks for w in worlds))
        empty = next(w for w in worlds if w.truth[0] != w.operator.plan[0])
        first = empty.operator.plan[0]
        empty.step()
        self.assertIn(first, empty.operator.excluded)
        self.assertNotEqual(first, empty.operator.plan[0])

    def test_low_energy_hazard_applies_on_entry(self):
        w = r.Mission(self.p, 2, 'unchecked')
        place, action, status = w.truth
        self.assertEqual(status, r.LOW)
        w.operator.plan = (place, action, r.READY)
        w.finish()
        self.assertEqual(w.hits, 1)
        self.assertEqual(w.energy[1], 0)
        self.assertFalse(w.success)

    def test_echo_retries_only_changed_symbols(self):
        for case in range(16):
            clean, noise, echo, repeat = [r.transmit(self.p, case, mode)
                                         for mode in ('learned', 'noise', 'echo', 'repeat')]
            self.assertEqual(echo.plan, clean.plan)
            self.assertEqual(echo.delay, 2*noise.corrupted)
            self.assertEqual(echo.corrupted, noise.corrupted)
            self.assertEqual(repeat.delay, 2)
            self.assertEqual(sum(a != b for a, b in zip(noise.sent, noise.heard)), int(noise.corrupted))

    def test_stale_message_changes_one_field_only(self):
        for case, index in enumerate(self.p.test):
            req = r.transmit(self.p, case, 'stale')
            actual, outdated = r.state(index), r.state(req.report)
            self.assertEqual(actual[0], outdated[0])
            self.assertEqual(sum(a != b for a, b in zip(actual, outdated)), 1)
            self.assertEqual(req.sent, req.heard)

    def test_two_offer_controls_preserve_choice_and_reply_distribution(self):
        replies, shuffled = [], []
        for case in range(16):
            d, fake, exact = [r.negotiate(self.p, case, mode)
                              for mode in ('reply', 'shuffled_reply', 'exact_reply')]
            self.assertNotEqual(d.offers[0]//16, d.offers[1]//16)
            self.assertTrue(set(d.offers).issubset(self.p.test))
            self.assertEqual(d.request, fake.request)
            self.assertEqual(d.chosen, fake.chosen)
            self.assertEqual(d.chosen, exact.accepted)
            replies.append(d.reply)
            shuffled.append(fake.reply)
        self.assertCountEqual(replies, shuffled)

    def test_choice_replay(self):
        with open(r.ROOT / 'rendezvous_choices.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), r.language.RUNS*16*len(r.CHOICES))
        for row in rows[:16*len(r.CHOICES)]:
            actual = r.choice_trial(self.p, int(row['case']), row['mode'])
            self.assertEqual({k: str(v) for k, v in actual.items()}, row)

    def test_viewer(self):
        original = r.pg.display.get_surface().get_size()
        keys = [r.pg.K_n, r.pg.K_c, r.pg.K_m, r.pg.K_RIGHT, r.pg.K_LEFT, r.pg.K_g,
                r.pg.K_c, r.pg.K_r, r.pg.K_SPACE, r.pg.K_ESCAPE]
        events = [[r.pg.event.Event(r.pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(r.pg.event, 'get', side_effect=events), patch.object(r.pg.time, 'wait'):
                r.demo()
        finally:
            r.pg.display.set_mode(original)
