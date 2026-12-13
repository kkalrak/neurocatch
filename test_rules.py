import csv
import random
import unittest
from collections import deque
from copy import deepcopy
from unittest.mock import patch

import rules as t


class RuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules, cls.train, cls.tests, cls.trials, cls.banks = t.prepare(t.PILOT+2)
        cls.board = cls.tests[19]

    def test_different_connected_maps_with_repeated_marks(self):
        boards = [self.train]+self.tests
        self.assertEqual(len({tuple(dict(b.marks)) for b in boards}), t.TEST+1)
        for b in boards:
            links, marks = zip(*b.marks)
            self.assertTrue(all(marks.count(i) >= 2 for i in range(t.MARKS)))
            reached = {0}
            todo = deque(reached)
            while todo:
                pos = todo.popleft()
                for link in links:
                    if pos in link:
                        for dest in link:
                            if dest not in reached:
                                todo.append(dest)
                                reached.add(dest)
            self.assertEqual(len(reached), t.N)

    def test_observations_only_and_actor_specific(self):
        for policy, trial in self.trials.items():
            known = {}
            state = self.train.start
            for step, e in enumerate(trial, 1):
                self.assertEqual(e.before, state)
                actor, dest = e.action
                self.assertEqual(dict(self.train.marks)[t.edge(state[actor], dest)], e.mark)
                key = actor, e.mark
                self.assertEqual(e.prior, known.get(key))
                self.assertEqual(e.learned, key not in known)
                known[key] = e.passed
                self.assertEqual(e.knowledge, known)
                self.assertEqual(e.passed, t.truth(self.rules)[key])
                if step == t.PROBES:
                    self.assertEqual(known, self.banks[policy])
                state = e.after

    def test_active_moves_toward_untried_mark(self):
        b = t.Board(0, 3, (0, 3, t.FLOOR), (((0, 1), 0), ((1, 2), 1), ((2, 3), 2)))
        known = {(0, 0): True, (1, 2): False}
        self.assertEqual(t.choice(b, b.start, known, random.Random(1), True), (0, 1))
        self.assertEqual(t.choice(b, (1, 3, t.FLOOR), known, random.Random(1), True), (0, 2))

    def test_unobserved_outcomes_not_used_for_action(self):
        rules2 = tuple(2 if x == 1 else 1 for x in self.rules)
        trials = t.practice(self.train, rules2, 3100000+t.PILOT+2)
        self.assertEqual(trials[0].action, self.trials['active'][0].action)
        starts = [t.solve(self.board, {}, 'no_practice', t.Model(t.layout(self.board, r)))[0]
                  for r in (self.rules, rules2)]
        self.assertEqual(starts[0].action, starts[1].action)
        self.assertIsNone(starts[0].prior)

    def test_unknown_moves_optimistic_and_errors_scored(self):
        self.assertTrue(all(mask == 3 for _, mask in t.estimate(self.board, {}, set()).links))
        self.assertEqual(t.error(self.board, {}, self.rules), .25)
        self.assertEqual(t.error(self.board, self.banks['oracle'], self.rules), 0)
        self.assertEqual(t.estimate(self.board, self.banks['oracle'], set()),
                         t.layout(self.board, self.rules))

    def test_local_failure_vs_general_rule(self):
        failed = {(1, (5, 9))}
        local = dict(t.estimate(self.board, {}, failed).links)
        general = dict(t.estimate(self.board, {(1, 0): False}, failed).links)
        for link in [(0, 4), (5, 9), (6, 7)]:
            self.assertEqual(general[link], 1)
            self.assertEqual(local[link], 1 if link == (5, 9) else 3)

    def test_demo_shows_three_failed_attempts_with_frozen_rules(self):
        active, frozen = [t.Replay(t.PILOT+2, 19, mode) for mode in ('active', 'frozen')]
        self.assertEqual(active.initial, frozen.initial)
        self.assertEqual(active.events[0].action, frozen.events[0].action)
        self.assertEqual([e.mark for e in frozen.events if not e.passed], [0]*3)
        self.assertEqual(sum(not e.passed for e in active.events), 1)
        self.assertEqual(active.events[-1].after[2], t.INSTALLED)
        self.assertNotEqual(frozen.events[-1].after[2], t.INSTALLED)
        self.assertEqual(len(active.events), 13)

    def test_no_cross_task_learning_and_bounded_steps(self):
        before = deepcopy(self.banks)
        for b in self.tests:
            world = t.Model(t.layout(b, self.rules))
            for mode, bank in self.banks.items():
                events = t.solve(b, bank, mode, world)
                self.assertLessEqual(len(events), t.STEPS)
                if mode == 'oracle':
                    self.assertTrue(all(e.passed for e in events))
                if mode in ('local_only', 'frozen'):
                    self.assertTrue(all(e.knowledge == bank for e in events))
        self.assertEqual(before, self.banks)

    def test_practice_and_test_frames(self):
        for mode in t.MODES:
            r = t.Replay(t.PILOT+2, 19, mode)
            if r.practice:
                self.assertTrue(r.frame(r.start-1)[0])
                self.assertEqual(r.frame(r.start-1)[-1], r.practice[-1].knowledge)
            self.assertEqual(r.frame(r.start), (False, self.board, [], self.board.start, r.initial))
            self.assertEqual(r.frame(r.length)[2], r.events)

    def test_saved_first_set(self):
        history, results = t.run(t.PILOT)
        for filename, data in [('rules_learning.csv', history), ('rules.csv', results)]:
            with open(t.ROOT/filename, newline='') as source:
                rows = csv.DictReader(source)
                for result in data:
                    self.assertEqual(next(rows), {k: str(v) for k, v in result.items()})

    def test_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_n, pg.K_t, pg.K_d, pg.K_f, pg.K_m, pg.K_LEFT, pg.K_RIGHT,
                pg.K_g, pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
