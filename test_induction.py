import copy
import csv
import unittest
from unittest.mock import patch

import numpy as np

import induction as t


class InductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = t.load_models()
        cls.weights = t.m.policy_weights(t.m.load_models(), 'learned')

    def test_training_split_and_feature_timing(self):
        with (t.ROOT/'selector_tasks.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        data = list(t.examples(rows))
        self.assertEqual(sum(split == 'train' for split, *_ in data), 4320)
        self.assertEqual(sum(split == 'validation' for split, *_ in data), 1440)
        self.assertLess(max(int(r['rep']) for r in rows), t.START)
        for i in range(0, len(data), t.LENGTH):
            self.assertEqual(data[i][1], t.features([]))
            self.assertEqual(len({x[0] for x in data[i:i+t.LENGTH]}), 1)
        for row in rows[:t.TASKS]:
            row.update(first='1', second='2', regime='hidden', zone='0')
        changed = list(t.examples(rows[:2*t.TASKS]))
        self.assertEqual(data[0], changed[0])
        self.assertNotEqual(data[1][1], changed[1][1])
        with self.assertRaises(ValueError):
            list(t.examples(rows[:t.TASKS-1]))

    def test_history_limit_and_symmetry(self):
        h = [1., -.5, .5]
        values = t.features(h)
        self.assertEqual(values['lag_1_1'], -.25)
        self.assertEqual(values['focus_2'], .5)
        self.assertEqual(values['bias_2'], 0.)
        self.assertEqual(t.features(h), t.features([-v for v in h]))
        self.assertEqual(t.features(h*4), t.features([-.7]+h*4))
        self.assertEqual(len(values), 27)

    def test_learning_a_threshold_and_strategy(self):
        n = t.MIN_LEAF
        x = np.array([[0.]]*n+[[1.]]*n)
        y = np.array([[0, 7, 2]]*n+[[2, 1, 6]]*n)
        tree = t.grow(x, y, ['bias_1'])
        self.assertEqual(tree['cutoff'], .5)
        self.assertEqual(tree['low']['arm'], 'demand')
        self.assertEqual(tree['high']['arm'], 'opposite')
        self.assertEqual(t.leaves(t.grow(x[:-1], y[:-1], ['bias_1'])), 1)

    def test_pruning_does_not_relabel_training_leaf(self):
        tree = dict(arm='fixed', maps=90, wins=400, feature='bias_1', cutoff=.5,
                    low=dict(arm='demand', maps=45, wins=310),
                    high=dict(arm='opposite', maps=45, wins=295))
        for outcome in [(2, 2, 8), (3, 1, 8)]:
            pruned, score = t.prune(tree, [({'bias_1': 0.}, outcome)], [])
            self.assertEqual(pruned['arm'], 'fixed')
            self.assertEqual(score, outcome[0])
            self.assertEqual(t.leaves(pruned), 1)
        keep, _ = t.prune(tree, [({'bias_1': 0.}, (2, 5, 8))], [])
        self.assertEqual(keep, tree)

    def test_exact_model_and_pruning_reproduction(self):
        models, log = t.fit()
        self.assertEqual(models, self.models)
        self.assertLess(t.leaves(models['pruned']), t.leaves(models['full']))
        with (t.ROOT/'induction_pruning.csv').open(newline='') as file:
            self.assertEqual(list(csv.DictReader(file)),
                             [{k: str(v) for k, v in row.items()} for row in log])

    def test_unseen_schedules_and_map_ids(self):
        ids = set()
        for i, group in enumerate(t.SCENARIOS):
            for stream in range(t.STREAMS):
                start = t.START+(i*t.STREAMS+stream)*t.LENGTH
                times = t.schedule(group, stream)
                self.assertEqual(len(times), t.LENGTH)
                self.assertEqual(times, t.schedule(group, stream))
                for j in range(t.LENGTH):
                    self.assertNotIn(start+j, ids)
                    ids.add(start+j)
                if group == 'irregular':
                    runs = [len(list(batch)) for _, batch in t.groupby(times)]
                    self.assertTrue(all(3 <= size <= 9 for size in runs[:-1]))

    def test_rule_matches_experiment_41(self):
        for history, arm in [([], 'fixed'), ([.375, 1.], 'demand'), ([-1., .75], 'opposite'),
                             ([.25, .75], 'fixed')]:
            self.assertEqual(t.choose('rule', self.models, history), (arm, []))

    def test_future_requests_cannot_change_current_choice(self):
        original = t.u.requests
        def changed(rep, zone):
            return original(rep, -zone if rep >= t.START+t.STREAMS*t.LENGTH+5 else zone)
        before = t.run('blocks', 0, self.models, self.weights, length=6)
        with patch.object(t.u, 'requests', side_effect=changed):
            after = t.run('blocks', 0, self.models, self.weights, length=6)
        self.assertNotEqual(before[1], after[1])
        for a, b in zip(before[0], after[0]):
            self.assertEqual((a['arm'], a['path']), (b['arm'], b['path']))

    def test_test_scores_never_update_policy(self):
        models = copy.deepcopy(self.models)
        reference = t.run('mixed', 0, models, self.weights, length=12)[0]
        original = t.u.evaluate
        def invert(*args):
            wins, _, rows = original(*args)
            for r in rows:
                r['success'] = 1-r['success']
            return t.TASKS-wins, None, rows
        with patch.object(t.u, 'evaluate', side_effect=invert):
            changed = t.run('mixed', 0, models, self.weights, length=12)[0]
        self.assertEqual(models, self.models)
        for a, b in zip(reference, changed):
            self.assertEqual(a['success']+b['success'], t.TASKS)
            self.assertEqual((a['arm'], a['path']), (b['arm'], b['path']))

    def test_single_model_cost(self):
        with patch.object(t.u, 'explore', wraps=t.u.explore) as explore, \
                patch.object(t.f, 'solve', wraps=t.f.solve) as solve:
            rows, _, _ = t.run('blocks', 0, self.models, self.weights, length=8, modes=('pruned',))
        self.assertEqual(explore.call_count, 8)
        self.assertEqual(solve.call_count, 8*t.TASKS)
        self.assertEqual(len(rows), 8)

    def test_same_branch_correct_and_false_alarm(self):
        for group, time, expected in [('blocks', 25, (8, 0)), ('irregular', 53, (4, 8))]:
            rows, _, _ = t.run(group, 0, self.models, self.weights, time, ('pruned', 'rule'))
            a, b = rows[-2:]
            self.assertEqual((a['path'], a['arm'], b['arm']), ('HHL', 'opposite', 'demand'))
            self.assertEqual((a['success'], b['success']), expected)

    def test_published_examples(self):
        r, cases, _ = t.run('mixed', 0, self.models, self.weights, length=5)
        for suffix, batch in [('', r), ('_tasks', cases)]:
            with (t.ROOT/('induction'+suffix+'.csv')).open(newline='') as file:
                reader = csv.DictReader(file)
                for row in batch:
                    self.assertEqual(next(reader), {k: str(v) for k, v in row.items()})

    def test_published_summaries(self):
        with (t.ROOT/'induction.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), t.STREAMS*t.LENGTH*len(t.SCENARIOS)*len(t.MODES))
        for r in rows:
            for k in ('stream', 'success', 'zone'):
                r[k] = int(r[k])
        summary, pairs = t.summarize(rows)
        for suffix, result in [('_summary', summary), ('_pairs', pairs), ('_paths', t.path_stats(rows))]:
            with (t.ROOT/('induction'+suffix+'.csv')).open(newline='') as file:
                self.assertEqual(list(csv.DictReader(file)), [
                    {k: str(v) for k, v in row.items()} for row in result])

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_c, pg.K_f, pg.K_c, pg.K_b, pg.K_n, pg.K_e, pg.K_t, pg.K_g,
                pg.K_r, pg.K_SPACE, pg.K_m, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
