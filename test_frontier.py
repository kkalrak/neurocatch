import csv
import unittest
from unittest.mock import patch

import frontier as t


class FrontierTests(unittest.TestCase):
    def setUp(self):
        self.rep = t.PILOT
        self.maze = t.generate(self.rep)
        self.agent = t.explore(self.rep, 'curious', self.maze)

    def test_maps_connected_and_requests_distinct(self):
        self.assertEqual(len(t.DOORS), 58)
        for rep in range(t.PILOT, t.PILOT+t.RUNS):
            maze = t.generate(rep)
            self.assertEqual(set(t.routes(t.HOME, maze)), set(t.ROOMS))
            self.assertEqual(maze, t.generate(rep))
            pairs = t.requests(rep)
            self.assertEqual(len(set(pairs)), t.TASKS)
            self.assertTrue(all(a != b and t.HOME not in (a, b) for a, b in pairs))

    def test_unseen_doors_and_future_requests_are_hidden(self):
        untested = set(t.DOORS)-self.agent.opened-self.agent.blocked
        with patch.object(t, 'requests', side_effect=AssertionError):
            other = t.explore(self.rep, 'curious', self.maze ^ untested)
        self.assertEqual(self.agent.events, other.events)

    def test_all_policies_respect_feedback_and_budget(self):
        for mode in t.POLICIES:
            a = t.explore(self.rep, mode, self.maze)
            self.assertEqual(len(a.events), t.STEPS)
            pos = t.HOME
            for i, e in enumerate(a.events):
                opened, blocked = t.snapshot(a.events[:i])
                self.assertEqual(e.origin, pos)
                self.assertIn(e.dest, t.NEIGHBORS[pos])
                self.assertNotIn(t.edge(pos, e.dest), blocked)
                self.assertEqual(e.passed, t.edge(pos, e.dest) in self.maze)
                self.assertLessEqual(len(e.goal.path), t.STEPS-i)
                if e.goal.kind != 'step':
                    doors = [t.edge(u, v) for u, v in zip((pos,)+e.goal.path, e.goal.path)]
                    self.assertTrue(set(doors[:-1]) <= opened)
                    self.assertNotIn(doors[-1], opened | blocked)
                if e.passed:
                    pos = e.dest
            self.assertIsNone(a.goal)
            self.assertEqual(t.snapshot(a.events), (a.opened, a.blocked))

    def test_detour_keeps_target_without_moving_through_wall(self):
        events = self.agent.events
        e = events[29]
        self.assertFalse(e.passed)
        self.assertEqual(e.outcome, 'revised')
        self.assertEqual(e.alternate, (26, 33, 34))
        self.assertEqual(events[30].origin, e.origin)
        self.assertTrue(all(not x.fresh and x.goal.target == 34 for x in events[30:33]))
        self.assertEqual(events[32].outcome, 'reached')
        self.assertEqual(t.resolutions(events[:30]), (1, 0))
        self.assertEqual(t.resolutions(events[:33]), (1, 1))
        other = t.explore(self.rep, 'no_repair', self.maze)
        self.assertEqual(other.events[:29], events[:29])
        self.assertEqual(other.events[29].outcome, 'retired')
        self.assertTrue(other.events[30].fresh)

    def test_goal_accounting(self):
        for rep in range(16, 24):
            _, stats, _, _ = t.run(rep)
            for a in stats:
                self.assertEqual(a['goals'], a['discoveries']+a['shortcuts']+a['retired'])
                self.assertLessEqual(a['recovered'], a['retried_goals'])
                self.assertLessEqual(a['retried_goals'], a['revised'])
                if a['policy'] == 'no_shortcut':
                    self.assertEqual(a['shortcuts'], 0)
                if a['policy'] == 'no_repair':
                    self.assertEqual(a['revised'], 0)

    def test_memory_splits_and_independent_tasks(self):
        agents = {'curious': self.agent}
        before = t.snapshot(self.agent.events)
        self.assertEqual(t.memory('open_only', agents, self.maze), (before[0], set()))
        self.assertEqual(t.memory('blocked_only', agents, self.maze), (set(), before[1]))
        self.assertEqual(t.memory('cold', agents, self.maze), (set(), set()))
        for task in t.requests(self.rep):
            ok, steps = t.solve(self.maze, t.memory('curious', agents, self.maze), task, 100)
            self.assertTrue(ok)
            self.assertEqual(steps[0][0], t.HOME)
            self.assertEqual((self.agent.opened, self.agent.blocked), before)

    def test_order_matters_even_if_second_room_is_crossed_early(self):
        full = set(t.DOORS)
        task = (t.HOME+2, t.HOME+1)
        self.assertFalse(t.solve(full, (full, set()), task, 2)[0])
        ok, steps = t.solve(full, (full, set()), task, 3)
        self.assertTrue(ok)
        self.assertEqual([v for _, v, _ in steps], [task[1], task[0], task[1]])

    def test_complete_map_matches_breadth_first_distances(self):
        for a, b in t.requests(self.rep):
            shortest = len(t.routes(t.HOME, self.maze)[a])+len(t.routes(a, self.maze)[b])
            ok, steps = t.solve(self.maze, t.memory('complete', {}, self.maze), (a, b), shortest)
            self.assertTrue(ok)
            self.assertEqual(len(steps), shortest)
            self.assertTrue(all(passed for _, _, passed in steps))

    def test_progress_uses_same_trials_and_nested_budgets(self):
        rows, _, _, progress = t.run(self.rep)
        score = {(r['mode'], r['case']): r['success'] for r in rows}
        for p in progress:
            self.assertLessEqual(p['exact'], p['plus2'])
            self.assertLessEqual(p['plus2'], p['plus4'])
            if p['explored'] in (0, t.STEPS):
                mode = 'curious' if p['explored'] else 'cold'
                self.assertEqual(p['plus2'], score[mode, p['case']])

    def test_published_examples(self):
        for name, batch in zip(('frontier', 'frontier_exploration', 'frontier_goals',
                                'frontier_progress'), t.run(self.rep)):
            with open(t.ROOT/(name+'.csv'), newline='') as f:
                records = csv.DictReader(f)
                for row in batch:
                    self.assertEqual(next(records), {k: str(v) for k, v in row.items()})

    def test_published_paired_comparisons(self):
        with open(t.ROOT/'frontier.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), t.RUNS*t.TASKS*len(t.MODES))
        for row in rows:
            row['success'] = int(row['success'])
        with open(t.ROOT/'frontier_pairs.csv', newline='') as f:
            self.assertEqual(list(csv.DictReader(f)), [
                {k: str(v) for k, v in row.items()} for row in t.comparisons(rows, t.RUNS)])

    def test_demo_task_memory_changes_outcome(self):
        warm, cold = [t.replay(self.rep, 'curious', 2, flag) for flag in (False, True)]
        self.assertEqual(warm.task, cold.task)
        self.assertEqual(warm.events, cold.events)
        self.assertEqual(warm.steps[-1][1:], (warm.task[1], True))
        self.assertNotEqual(cold.steps[-1][1:], (cold.task[1], True))
        self.assertEqual(len(cold.steps), warm.budget)

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_n, pg.K_b, pg.K_t, pg.K_e, pg.K_c, pg.K_e, pg.K_LEFT,
                pg.K_RIGHT, pg.K_m, pg.K_g, pg.K_t, pg.K_e, pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
