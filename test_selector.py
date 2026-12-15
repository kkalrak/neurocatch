import csv
import unittest
from unittest.mock import patch

import selector as t


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = t.m.policy_weights(t.m.load_models(), 'learned')
        cls.rows, cls.trials, _ = t.run('mixed', 0, cls.weights)

    def test_schedules(self):
        for i in range(t.STREAMS):
            for scenario in t.SCENARIOS:
                rows = t.sequence(scenario, i)
                self.assertEqual(rows, t.sequence(scenario, i))
                self.assertEqual(len(rows), t.LENGTH)
                if scenario == 'mixed':
                    self.assertEqual({k for k, z in rows}, {'uniform', 'steady', 'alternate'})
                    self.assertTrue(all((k == 'uniform') == (z == 0) for k, z in rows))
                if scenario == 'blocks':
                    self.assertEqual([z for k, z in rows[6:]], [-z for k, z in rows[:-6]])

    def test_direction_and_context(self):
        self.assertEqual(t.direction([(0, 1)]), -1)
        self.assertEqual(t.direction([(0, 6)]), 0)
        self.assertEqual(t.direction([(5, 6)]), 1)
        for h in ([], [1], [0, 1], [-1, 0]):
            self.assertEqual(t.context(h), 'unclear')
        self.assertEqual(t.context([-1, 1, 1]), 'repeat')
        self.assertEqual(t.context([1, -1]), 'flip')

    def test_current_cases_do_not_affect_choice(self):
        original = t.u.requests
        def changed(rep, zone):
            if rep >= t.START+21:
                return original(rep, -zone)
            return original(rep, zone)
        with patch.object(t.u, 'requests', side_effect=changed):
            rows, trials, _ = t.run('mixed', 0, self.weights, length=22)
        self.assertNotEqual(trials[-1], self.trials[len(trials)-1])
        for a, b in zip(self.rows, rows):
            for key in ('arm', 'pattern', 'bonus_w', 'bonus_e', 'prior_fixed', 'prior_opposite'):
                self.assertEqual(a[key], b[key])

    def test_first_comparison_and_score_update(self):
        policy = t.Selector('selective')
        choice = policy.choose()
        self.assertEqual(choice.arm, 'fixed')
        self.assertEqual(choice.scores, (6., 6., 6.))
        self.assertEqual(policy.observe(choice, 4, [(0, 1)], {'demand': 8, 'opposite': 2}), 'startup')
        after = policy.choose()
        self.assertEqual(after.scores, (5., 7., 4.))
        self.assertTrue(after.switched)
        self.assertEqual(after.arm, 'demand')

    def test_audit_boundaries_and_missing_feedback(self):
        s = t.Selector('selective')
        tasks = [(0, 6)]
        with self.assertRaises(ValueError):
            s.observe(s.choose(), 5, tasks)
        for _ in range(3):
            s.observe(s.choose(), 7, tasks, {'demand': 6, 'opposite': 5})
        self.assertEqual(s.audit(s.choose(), 4), 'low')
        self.assertEqual(s.audit(s.choose(), 5), '')
        with self.assertRaises(ValueError):
            s.observe(s.choose(), 6, tasks, {'demand': 8, 'opposite': 8})
        for _ in range(7):
            self.assertEqual(s.observe(s.choose(), 5, tasks), '')
        self.assertEqual(s.choose().counts, (3, 3, 3))
        self.assertEqual(s.audit(s.choose(), 8), 'refresh')

    def test_solo_only_uses_selected_result(self):
        s = t.Selector('solo')
        choice = s.choose()
        s.observe(choice, 2, [(0, 6)])
        self.assertEqual(s.choose().counts, (1, 0, 0))
        self.assertNotEqual(s.choose().arm, choice.arm)

    def test_standalone_cost_and_results(self):
        for mode in ('selective', 'solo', 'rule', 'always'):
            with patch.object(t.u, 'explore', wraps=t.u.explore) as explore, \
                    patch.object(t.f, 'solve', wraps=t.f.solve) as solve:
                rows, _, _ = t.run('mixed', 0, self.weights, length=12, modes=(mode,))
            expected = sum(r['runs'] for r in rows)
            self.assertEqual(explore.call_count, expected)
            self.assertEqual(solve.call_count, expected*t.TASKS)
            self.assertEqual(rows, [r for r in self.rows if r['mode'] == mode][:12])

    def test_no_unobserved_alternatives(self):
        for row in self.rows:
            seen = [k for k in t.ARMS if row['seen_'+k] != '']
            self.assertEqual(seen, list(t.ARMS) if row['audit'] else [row['arm']])
            self.assertEqual(row['seen_'+row['arm']], row['success'])
            self.assertEqual(row['runs'], len(seen))

    def test_demand_baseline_matches_original(self):
        state = t.u.State('demand')
        for row in (r for r in self.rows if r['mode'] == 'demand'):
            self.assertEqual((row['bonus_w'], row['bonus_e']), state.bonuses())
            state.update(t.u.requests(row['rep'], row['zone']), None)

    def test_demo(self):
        rows = [r for r in self.rows if r['mode'] == 'selective']
        self.assertEqual((rows[20]['arm'], rows[20]['success'], rows[20]['seen_opposite']),
                         ('fixed', 4, 8))
        self.assertEqual((rows[21]['arm'], rows[21]['success']), ('opposite', 7))
        self.assertEqual(rows[21]['switch'], 1)
        self.assertEqual(rows[22]['runs'], 1)

    def test_published_first_stream(self):
        for suffix, batch in [('', self.rows), ('_tasks', self.trials)]:
            with (t.ROOT/('selector'+suffix+'.csv')).open(newline='') as file:
                reader = csv.DictReader(file)
                for row in batch:
                    self.assertEqual(next(reader), {k: str(v) for k, v in row.items()})

    def test_published_summaries(self):
        with (t.ROOT/'selector.csv').open(newline='') as file:
            rows = [{k: int(r[k]) if k in ('stream', 'success', 'runs', 'switch') else r[k]
                     for k in ('stream', 'success', 'runs', 'switch', 'mode', 'scenario', 'audit', 'arm')}
                    for r in csv.DictReader(file)]
        self.assertEqual(len(rows), t.STREAMS*t.LENGTH*len(t.SCENARIOS)*len(t.MODES))
        for suffix, result in [('_summary', t.summary(rows)), ('_pairs', t.comparisons(rows))]:
            with (t.ROOT/('selector'+suffix+'.csv')).open(newline='') as file:
                self.assertEqual(list(csv.DictReader(file)), [
                    {k: str(v) for k, v in row.items()} for row in result])

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_b, pg.K_n, pg.K_e, pg.K_t, pg.K_g, pg.K_r,
                pg.K_SPACE]+[pg.K_m]*len(t.MODES)+[pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        frames = t.replay('mixed', 0, 'selective', self.weights)
        try:
            with patch.object(t, 'replay', return_value=frames), \
                    patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
