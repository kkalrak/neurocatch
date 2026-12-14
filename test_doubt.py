import csv
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import doubt as d


class DoubtTests(unittest.TestCase):
    def test_paired_streams_share_all_unrelated_inputs(self):
        a, b = [d.generate(d.PILOT, change) for change in (False, True)]
        self.assertEqual(a, replace(b, second=b.first))
        self.assertNotEqual(b.first, b.second)
        self.assertEqual(b.rule(b.pivot-1), b.first)
        self.assertEqual(b.rule(b.pivot), b.second)
        for m in d.MODES:
            stable, changing = d.simulate(a, m), d.simulate(b, m)
            self.assertEqual(stable[:b.pivot], changing[:b.pivot])
            self.assertEqual(stable[b.pivot].prediction, changing[b.pivot].prediction)

    def test_future_noise_cannot_change_forecasts(self):
        stream = d.generate(d.PILOT, True)
        altered = replace(stream, flips=stream.flips[:35]+tuple(not f for f in stream.flips[35:]))
        a, b = [d.simulate(s, 'adaptive') for s in (stream, altered)]
        self.assertEqual(a[:35], b[:35])
        self.assertEqual(a[35].prediction, b[35].prediction)
        self.assertNotEqual(a[35].reading, b[35].reading)

    def test_bayesian_evidence_is_reversible(self):
        first = d.update(d.FRESH, 5, 1)
        self.assertAlmostEqual(first.sum(), 1)
        self.assertAlmostEqual(d.project(first)[5], .9)
        self.assertTrue(np.all(first > 0))
        np.testing.assert_allclose(d.update(first, 5, 0), d.FRESH)

    def test_hard_elimination_restarts_on_contradiction(self):
        first = d.update(d.FRESH, 5, 1, hard=True)
        second = d.update(first, 5, 0, hard=True)
        self.assertEqual(d.project(first)[5], 1)
        self.assertEqual(d.project(second)[5], 0)
        self.assertAlmostEqual(second.sum(), 1)

    def test_prior_mixing(self):
        for mode, rate in [('adaptive', d.HAZARD), ('static', 0), ('fast', .1)]:
            learner = d.Learner(mode)
            learner.weights[:] = 0
            learner.weights[1] = 1
            learner.predict()
            self.assertAlmostEqual(learner.weights[1], 1-rate+rate/len(d.ALL))
            self.assertAlmostEqual(learner.weights.sum(), 1)
        self.assertTrue(np.all(d.FRESH == 1/len(d.ALL)))

    def test_query_targets_a_split_and_threshold_stops_it(self):
        learner = d.Learner('adaptive')
        learner.observe(5, 0)
        x = learner.query(0, 8)
        scores = abs(d.project(learner.weights)-.5)
        self.assertEqual(scores[x], min(scores))
        learner.weights[:] = 0
        learner.weights[0:2] = [.8, .2]
        self.assertIsNone(learner.query(1, 8))
        self.assertEqual(learner.used, 1)

    def test_query_schedule_and_budget(self):
        for mode in d.MODES:
            learner = d.Learner(mode)
            checks = [learner.query(tick, 7) for tick in range(d.LENGTH)]
            used = sum(x is not None for x in checks)
            self.assertEqual(used, 0 if mode == 'no_probe' else d.BUDGET)
            if mode == 'random_probe':
                self.assertEqual(checks[:d.BUDGET], [7]*d.BUDGET)
            if mode == 'periodic':
                self.assertEqual([i for i, x in enumerate(checks) if x is not None],
                                 list(range(0, d.LENGTH, 4)))

    def test_recovery_requires_consecutive_rounds_and_caps_delay(self):
        s = d.generate(d.PILOT, True)
        r = d.simulate(s, 'adaptive')[0]
        high = replace(r, top=s.second, mass=d.TRUST)
        low = replace(high, mass=d.TRUST-.01)
        trace = [low]*d.LENGTH
        trace[s.pivot:s.pivot+4] = [high, high, low, high]
        self.assertEqual(d.recovery(s, trace), d.WINDOW+1)
        trace[s.pivot+4:s.pivot+6] = [high, high]
        self.assertEqual(d.recovery(s, trace), 6)

    def test_demo_mistakes_shift_for_noise_then_revises(self):
        s = d.generate(d.PILOT, True)
        trace = d.simulate(s, 'adaptive')
        self.assertTrue(trace[49].flagged)
        self.assertEqual(trace[49].actual, trace[49].reading)
        self.assertEqual(trace[58].accepted, s.first)
        self.assertTrue(trace[59].revised)
        self.assertEqual(trace[59].accepted, s.second)
        self.assertEqual(d.recovery(s, trace), 13)

    def test_each_probe_uses_independent_sensor_and_same_rule(self):
        s = d.generate(d.PILOT, True)
        for mode in d.MODES:
            trace = d.simulate(s, mode)
            for i, r in enumerate(trace):
                if r.probe is not None:
                    self.assertEqual(r.response, d.OUTPUT[s.rule(i)][r.probe] ^ s.extra_flips[i])
                self.assertLessEqual(r.used, d.BUDGET)
                self.assertGreaterEqual(r.brier, 0)
                self.assertLessEqual(r.brier, 1)

    def test_calibration_counts_and_pairs(self):
        with patch('builtins.print'):
            rows, logs, pairs, bins = d.benchmark(0, 2, False)
        self.assertEqual(len(logs), 4*d.LENGTH)
        for mode in d.MODES:
            group = [r for r in bins if r['mode'] == mode]
            self.assertEqual(sum(r['count'] for r in group), 4*d.LENGTH)
            self.assertAlmostEqual(sum(r['accuracy']*r['count'] for r in group),
                                   sum(r['correct'] for r in rows if r['mode'] == mode), places=4)
        self.assertTrue(all(p['low95'] <= p['difference'] <= p['high95'] for p in pairs))

    def test_published_first_pair(self):
        with open(d.ROOT/'doubt.csv', newline='') as f:
            rows = csv.DictReader(f)
            for changed in (0, 1):
                s = d.generate(d.PILOT, changed)
                for mode in d.MODES:
                    summary = d.summary(d.PILOT, mode, s, d.simulate(s, mode))
                    self.assertEqual(next(rows), {k: str(v) for k, v in summary.items()})

    def test_controls(self):
        pg = d.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_j, pg.K_n, pg.K_b, pg.K_c, pg.K_m, pg.K_LEFT,
                pg.K_RIGHT, pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                d.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
