import csv
import unittest
from unittest.mock import patch

import motive as t
from motive import f


class MotiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = t.load_models()
        cls.weights = t.policy_weights(cls.models, 'learned')
        cls.rep = 2015
        cls.maze = f.generate(cls.rep)
        cls.agent = t.explore(cls.rep, cls.maze, 'learned', cls.weights)

    def test_distance_certificates_need_both_bounds(self):
        self.assertEqual(t.certified(set(), set()), 0)
        self.assertEqual(t.certified(set(f.DOORS), set()), t.PAIRS)
        # Three sides of a square. The missing side could still shorten one path.
        opened = {(0, 1), (1, 8), (7, 8)}
        self.assertEqual(t.certified(opened, set()), 5)
        self.assertEqual(t.certified(opened, {(0, 7)}), 6)
        self.assertEqual(t.certified(self.maze, set(f.DOORS)-self.maze), t.PAIRS)

    def test_certificates_match_independent_bfs(self):
        previous = 0
        for tick in range(0, f.STEPS+1, 3):
            opened, blocked = f.snapshot(self.agent.events[:tick])
            total = 0
            for u in f.ROOMS:
                known = f.routes(u, opened)
                optimistic = f.routes(u, set(f.DOORS)-blocked)
                for v in known:
                    if u < v and len(known[v]) == len(optimistic[v]):
                        self.assertEqual(len(known[v]), len(f.routes(u, self.maze)[v]))
                        total += 1
            self.assertEqual(t.certified(opened, blocked), total)
            self.assertGreaterEqual(total, previous)
            previous = total

    def test_train_and_test_seeds_disjoint(self):
        train = set(range(t.TRAIN, t.TRAIN+len(t.SEEDS)*t.ROUNDS*t.BATCH))
        for first, rate in t.TESTS.values():
            current = set(range(first, first+t.RUNS))
            self.assertTrue(train.isdisjoint(current))
            train.update(current)
            for rep in current:
                maze = f.generate(rep, rate)
                self.assertEqual(len(f.routes(f.HOME, maze)), len(f.ROOMS))
                if rate == 0:
                    self.assertEqual(len(maze), len(f.ROOMS)-1)
                else:
                    self.assertEqual(maze, f.generate(rep))

    def test_train_uses_no_requests_or_task_planner(self):
        with patch.object(f, 'requests', side_effect=AssertionError), \
                patch.object(f, 'solve', side_effect=AssertionError):
            first = t.train(rounds=2, batch=2)
            self.assertEqual(first, t.train(rounds=2, batch=2))
        weights, history = first
        self.assertEqual(len(history), 2*t.POPULATION)
        self.assertNotEqual(weights, (0.,)*len(t.FEATURES))
        for k, value in zip(t.FEATURES, weights):
            elite = [r[k] for r in history if r['round'] == 2 and r['rank'] <= t.ELITES]
            self.assertAlmostEqual(value, sum(elite)/len(elite), places=6)

    def test_feedback_independence(self):
        unknown = set(f.DOORS)-self.agent.opened-self.agent.blocked
        self.assertTrue(unknown)
        other = t.explore(self.rep, self.maze ^ unknown, 'learned', self.weights)
        self.assertEqual(other.events, self.agent.events)
        self.assertEqual(other.decisions, self.agent.decisions)

    def test_frozen_weights_reproduce_last_elite_mean(self):
        with open(t.ROOT/'motive_training.csv', newline='') as file:
            log = list(csv.DictReader(file))
        self.assertEqual(len(log), len(t.SEEDS)*t.ROUNDS*t.POPULATION)
        for model in self.models:
            elite = [r for r in log if r['seed'] == model['seed'] and int(r['round']) == t.ROUNDS
                     and int(r['rank']) <= t.ELITES]
            self.assertEqual(len(elite), t.ELITES)
            for k in t.FEATURES:
                self.assertAlmostEqual(float(model[k]), sum(float(r[k]) for r in elite)/len(elite),
                                       places=6)

    def test_fair_fixed_baselines(self):
        for mode, policy in [('fixed', 'curious'), ('rescore', 'no_repair')]:
            a = t.explore(self.rep, self.maze, mode, self.weights)
            self.assertEqual(a.events, f.explore(self.rep, policy, self.maze).events)

    def test_actions_stay_in_budget_and_follow_known_prefix(self):
        for mode in t.MODES:
            a = t.explore(self.rep, self.maze, mode, t.policy_weights(self.models, mode))
            self.assertEqual(len(a.events), f.STEPS)
            self.assertIsNone(a.goal)
            self.assertEqual(f.snapshot(a.events), (a.opened, a.blocked))
            for i, e in enumerate(a.events):
                self.assertLessEqual(len(e.goal.path), f.STEPS-i)
                self.assertIn(e.dest, f.NEIGHBORS[e.origin])
                if e.goal.kind == 'step':
                    continue
                opened, blocked = f.snapshot(a.events[:i])
                path = (e.origin,)+e.goal.path
                doors = [f.edge(u, v) for u, v in zip(path, path[1:])]
                self.assertTrue(set(doors[:-1]) <= opened)
                self.assertNotIn(doors[-1], opened | blocked)

    def test_retry_and_switch_demos(self):
        replay = t.replay('regular', 15, 'learned', self.models)
        keep = replay.decisions[24]
        self.assertTrue(keep.retry)
        self.assertEqual(keep.best.path, (33, 26, 27))
        self.assertEqual(keep.other.target, 18)
        self.assertEqual(replay.events[26].outcome, 'reached')
        switch = replay.decisions[6]
        self.assertFalse(switch.retry)
        self.assertEqual((switch.failed, switch.best.target), (3, 1))
        self.assertTrue(all(d.best.value >= d.other.value for d in replay.decisions.values()))

    def test_forced_choices_and_neutral_ablation(self):
        for mode in ('persist', 'switch'):
            a = t.explore(self.rep, self.maze, mode, self.weights)
            contested = [d for d in a.decisions if d.contested]
            self.assertTrue(contested)
            self.assertTrue(all(d.retry == (mode == 'persist') for d in contested))
        neutral = t.explore(self.rep, self.maze, 'neutral', self.weights)
        zero = t.explore(self.rep, self.maze, 'learned', self.weights[:-1]+(0.,))
        self.assertEqual(neutral.events, zero.events)

    def test_published_first_map(self):
        records, choices, tasks = t.run('regular', 0, self.models)
        for name, data in [('', records), ('_choices', choices), ('_tasks', tasks)]:
            with open(t.ROOT/('motive'+name+'.csv'), newline='') as file:
                reader = csv.DictReader(file)
                for row in data:
                    self.assertEqual(next(reader), {k: str(v) for k, v in row.items()})
        for mode in t.MODES:
            self.assertEqual([(r['first'], r['second']) for r in tasks if r['mode'] == mode],
                             [(a+1, b+1) for a, b in f.requests(t.TESTS['regular'][0])])

    def test_paired_statistics(self):
        with open(t.ROOT/'motive.csv', newline='') as file:
            records = list(csv.DictReader(file))
        self.assertEqual(len(records), len(t.TESTS)*len(t.MODES)*t.RUNS)
        for r in records:
            for metric in ('success', 'pairs'):
                r[metric] = int(r[metric])
        with open(t.ROOT/'motive_pairs.csv', newline='') as file:
            self.assertEqual(list(csv.DictReader(file)), [
                {k: str(v) for k, v in row.items()} for row in t.comparisons(records)])

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_n, pg.K_b, pg.K_f, pg.K_e, pg.K_t, pg.K_g, pg.K_r,
                pg.K_SPACE]+[pg.K_m]*len(t.MODES)+[pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
