import copy
import csv
import random
import unittest
from unittest.mock import patch

import signals as s


class SignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.learning, cls.groups = s.train(0)

    def world(self, mode='learned'):
        return s.held_out(0, self.groups, mode, 0)

    def test_private_state_does_not_leak_into_listener_choice(self):
        w = self.world()
        for token in range(4):
            decisions = [w.decide(1, 2, state, token, token, 0) for state in range(4)]
            self.assertEqual(len({(m.key, m.expected) for m in decisions}), 1)

    def test_only_personal_energy_feedback_and_observed_splits(self):
        rng = random.Random(12)
        sender, listener = s.Learner(rng), s.Learner(rng)
        sender.send[1] = [0]*4
        listener.use[0] = [0]*2
        sender.learn(1, 0, listener, 1)
        self.assertEqual(listener.predicts_share(0), .5)
        self.assertEqual(listener.use[0][1], -.3)
        self.assertEqual(sender.send[1][0], 0)
        sender.learn(1, 0, listener, 0)
        self.assertEqual(listener.predicts_share(0), 2/3)
        self.assertAlmostEqual(listener.use[0][0], .9)
        self.assertAlmostEqual(sender.send[1][0], 1.2)

    def test_symbol_relabelling_preserves_balanced_probe(self):
        group = copy.deepcopy(self.groups['learned'])
        expected = s.probe(group, group)
        for a in group:
            a.send = [row[::-1] for row in a.send]
            a.use.reverse()
            a.split.reverse()
            a.opened.reverse()
        self.assertEqual(s.probe(group, group), expected)

    def test_teaching_does_not_copy_private_estimates(self):
        rng = random.Random(123)
        student = s.Learner(rng)
        student.observe(self.groups['learned'][0], rng, range(4))
        self.assertEqual(student.split, [1]*4)
        self.assertEqual(student.opened, [2]*4)
        self.assertEqual(self.learning[0]['route'], self.learning[0]['continuous_route'])
        self.assertEqual(self.learning[0]['route'], self.learning[0]['permuted_route'])

    def test_matched_channel_interventions(self):
        normal, silent, shuffled = [self.world(m) for m in ('learned', 'silent', 'shuffled')]
        for w in (normal, silent, shuffled):
            w.step()
        def scheduled(w):
            return [(m.sender, m.operator, m.state, m.emitted) for m in w.history[0]]
        self.assertEqual(scheduled(normal), scheduled(silent))
        self.assertEqual(scheduled(normal), scheduled(shuffled))
        self.assertTrue(all(m.heard is None for m in silent.history[0]))
        self.assertCountEqual([m.heard for m in shuffled.history[0]],
                              [m.emitted for m in normal.history[0]])
        for permutation in s.DERANGEMENTS:
            self.assertTrue(all(k != v for k, v in enumerate(permutation)))

    def test_mimic_only_changes_signal_policy_for_two_senders(self):
        control, mimic = self.world(), self.world('mimic')
        for i in range(s.N):
            for state in range(4):
                target = state | 1 if i < 2 else state
                self.assertEqual(mimic.emit(i, state), control.emit(i, target))

    def test_broken_plan_and_known_partner_filter(self):
        for mode in ('breach', 'ignore_breach'):
            w = self.world(mode)
            for _ in range(2):
                m = w.decide(0, 2, 1, 0, None, 0)
                self.assertTrue(m.success and m.broken and not m.shared)
                change = [0]*s.N
                w.resolve(m, change)
                self.assertEqual(change[:3], [16, 0, -2])
            self.assertEqual(w.trust[2][0], -2)
            self.assertEqual(w.decide(0, 2, 1, 0, None, 0).key is None, mode == 'breach')
            self.assertTrue(w.decide(3, 2, 1, 0, None, 0).shared)
            w.trust[2][3] = -2
            self.assertIsNone(w.decide(3, 2, 1, 0, None, 0).key)

    def test_wrong_switch_costs_energy_but_does_not_reveal_plan(self):
        w = self.world()
        m = w.decide(0, 1, 3, 0, None, 0)
        change = [0]*s.N
        w.resolve(m, change)
        self.assertEqual(change[:2], [0, -2])
        self.assertFalse(m.success or m.shared or m.broken)
        self.assertEqual(w.trust[1][0], 0)

    def test_trials_never_modify_training(self):
        original = copy.deepcopy([vars(a) for a in self.groups['learned']])
        for mode in s.MODES:
            w = self.world(mode).finish()
            self.assertTrue(w.done())
            self.assertTrue(all(0 <= e <= s.CAPACITY for e in w.energy))
            before = w.row(0)
            w.step()
            self.assertEqual(before, w.row(0))
        self.assertEqual(original, [vars(a) for a in self.groups['learned']])

    def test_exact_replay_and_seed_separation(self):
        with open(s.ROOT / 'signals.csv', newline='') as f:
            tests = list(csv.DictReader(f))
        with open(s.ROOT / 'signals_learning.csv', newline='') as f:
            training = list(csv.DictReader(f))
        train_seeds = {row['seed'] for row in training}
        test_seeds = {row['seed'] for row in tests}
        self.assertEqual(len(train_seeds), s.GENERATIONS*s.RUNS)
        self.assertEqual(len(test_seeds), s.TRIALS*s.RUNS)
        self.assertTrue(train_seeds.isdisjoint(test_seeds))
        for mode in s.MODES:
            self.assertEqual({r['seed'] for r in tests if r['mode'] == mode}, test_seeds)
        for rep in (0, s.PILOT):
            for actual, records in zip(s.run(rep), (training, tests)):
                self.assertEqual([{k: str(v) for k, v in row.items()} for row in actual],
                                 [r for r in records if int(r['rep']) == rep])

    def test_demo_controls(self):
        old = s.pg.display.get_surface().get_size()
        keys = [s.pg.K_n, s.pg.K_m, s.pg.K_t, s.pg.K_g, s.pg.K_RIGHT,
                s.pg.K_LEFT, s.pg.K_r, s.pg.K_SPACE, s.pg.K_ESCAPE]
        events = [[s.pg.event.Event(s.pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(s.pg.event, 'get', side_effect=events), patch.object(s.g, 'clock'):
                s.demo()
        finally:
            s.pg.display.set_mode(old)
