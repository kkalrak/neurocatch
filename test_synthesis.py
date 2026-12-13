import csv
import unittest
from collections import deque
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import synthesis as t


def shortest(task):
    model = t.Model(task.layout, task.fault)
    start = task.layout.start
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        state, depth = queue.popleft()
        if state[2] == t.INSTALLED:
            return depth
        if depth == t.STEPS:
            continue
        for action in model.actions(state):
            nxt = model.predict(state, action)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, depth+1))
    return None


class TestSynthesis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library, cls.tasks = t.prepare(t.PILOT)
        cls.demo = cls.tasks[29]
        cls.simple = t.Layout(0, 2, (0, 1, t.FLOOR), (((0, 1), 1), ((1, 2), 2)))

    def test_access_and_cargo(self):
        model = t.Model(self.simple)
        state = self.simple.start
        for action in [(1, t.PICK), (1, 0), (0, t.PASS), (0, t.FIT), (-1, 1)]:
            self.assertIsNone(model.predict(state, action))
        for action in [(0, t.PICK), (0, 1), (0, t.PASS), (1, 2), (1, t.FIT)]:
            self.assertIn(action, list(model.actions(state)))
            state = model.predict(state, action)
        self.assertEqual(state, (1, 2, t.INSTALLED))
        self.assertFalse(list(model.actions(state)))
        self.assertIsNone(model.predict(state, (1, 1)))

    def test_distinct_training_and_test(self):
        train, test = t.stream(t.PILOT)
        self.assertEqual(test, self.tasks)
        self.assertEqual(len({x.layout for x in train+test}), t.TRAIN+t.TEST)
        self.assertFalse(any(x.fault for x in train))
        self.assertEqual(sum(bool(x.fault) for x in test), t.TEST//2)

    def test_oracle_matches_breadth_first_search(self):
        for task in self.tasks:
            e = t.Episode(task, self.library, 'oracle').finish()
            self.assertEqual(len(e.actions) if e.reason == 'Installed' else None, shortest(task))
            self.assertFalse(e.fault_step)

    def test_only_successes_retained_and_suffix_validated(self):
        lib = t.Library()
        e = t.Episode(t.Task(self.simple, None), lib, 'cold').finish()
        lib.learn(self.simple, e.states[:-1], e.actions[:-1])
        self.assertFalse(lib.entries)
        lib.learn(self.simple, e.states, e.actions)
        search = t.Search(self.simple, lib, 'replay')
        self.assertEqual(search.plan(e.states[1], 4), tuple(e.actions[1:]))
        self.assertEqual(search.calls, 4)
        self.assertFalse(search.plan(e.states[1], 3))
        changed = replace(self.simple, links=(((0, 1), 1), ((1, 2), 1)))
        replay = t.Search(changed, lib, 'replay')
        self.assertFalse(replay.plan(e.states[1], 4))
        self.assertEqual((replay.calls, replay.rejected), (3, 1))

    def test_cache_and_revision_preserve_budget(self):
        search = t.Search(self.simple, self.library, 'cold')
        search.limit = 2
        state = self.simple.start
        for _ in range(3):
            self.assertEqual(search.simulate(state, (0, 1)), (1, 1, t.FLOOR))
        self.assertEqual(search.calls, 1)
        search.revise((0, 1))
        self.assertIsNone(search.simulate(state, (0, 1)))
        self.assertIsNone(search.model.predict((1, 1, 0), (0, 0)))
        with self.assertRaises(StopIteration):
            search.simulate(state, (0, t.PICK))

    def test_hidden_fault_does_not_change_first_plan(self):
        open_task = replace(self.demo, fault=None)
        clear = t.Episode(open_task, self.library, 'reuse').finish()
        stopped = t.Episode(self.demo, self.library, 'reuse_no_repair').finish()
        self.assertEqual(clear.plans, stopped.plans)
        self.assertEqual(stopped.actions, clear.actions[:6])
        self.assertEqual(stopped.states[-1], stopped.states[-2])
        self.assertEqual(stopped.reason, 'Stopped at failure')

    def test_repair_combines_new_route_and_memory(self):
        e = t.Episode(self.demo, self.library, 'reuse').finish()
        self.assertEqual((e.fault_step, e.revisions, e.handoffs), (6, 1, 1))
        self.assertEqual(e.plans[1][0], 6)
        self.assertEqual(e.from_memory[6:], [False]*3+[True]*3)
        self.assertEqual(e.search.calls, 158)
        self.assertEqual(e.reason, 'Installed')
        self.assertEqual(len(e.actions), 12)
        self.assertTrue(e.row(t.PILOT, 29)['novel'])

    def test_without_model_update_failure_repeats(self):
        e = t.Episode(self.demo, self.library, 'forget_fault').finish()
        self.assertTrue(e.fault_step)
        self.assertFalse(e.revisions)
        self.assertEqual(e.reason, 'No plan found')
        self.assertGreater(len(e.actions), e.fault_step)
        self.assertEqual(set(e.actions[e.fault_step-1:]), {(0, 6)})
        self.assertEqual(len(set(e.states[e.fault_step-1:])), 1)

    def test_all_modes_keep_memory_frozen_and_respect_limits(self):
        lib = deepcopy(self.library)
        for task in self.tasks:
            for mode in t.MODES:
                e = t.Episode(task, lib, mode).finish()
                self.assertLessEqual(len(e.actions), t.STEPS)
                self.assertEqual(len(e.actions), len(e.from_memory))
                if e.search.limit:
                    self.assertLessEqual(e.search.calls, e.search.limit)
                if not mode.startswith('reuse') and mode != 'replay':
                    self.assertFalse(any(e.from_memory))
        self.assertEqual(lib.entries, self.library.entries)
        self.assertEqual(lib.solutions, self.library.solutions)

    def test_published_first_set(self):
        with open(t.ROOT/'synthesis.csv', newline='') as source:
            rows = csv.DictReader(source)
            for result in t.run(t.PILOT):
                self.assertEqual(next(rows), {k: str(v) for k, v in result.items()})

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_n, pg.K_d, pg.K_m, pg.K_LEFT, pg.K_RIGHT, pg.K_g, pg.K_r,
                pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=key)] for key in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
