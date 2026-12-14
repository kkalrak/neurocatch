import csv
import unittest
from unittest.mock import patch

import numpy as np

import routing as t


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.coef, cls.pair, cls.lottery = t.prepare(t.PILOT)
        cls.inputs, cls.y = cls.data.inputs, cls.data.readings
        cls.core = t.screen_tasks(cls.inputs, cls.y)

    def test_quota_at_every_step(self):
        for mode in t.ROUTES:
            quota = {'quota2': 2, 'quota6': 6}.get(mode, t.QUOTA)
            p, flags = t.predict(mode, self.inputs, self.y, self.coef, self.pair, self.lottery)
            np.testing.assert_array_equal(flags.sum(axis=0), np.full(t.s.LENGTH, quota))
            np.testing.assert_array_equal(p[~flags], self.core.forecast[~flags])
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
            if mode == 'rotation':
                np.testing.assert_array_equal(flags.sum(axis=1), np.full(t.s.TEST, 48))
        with self.assertRaises(ValueError):
            t.route(self.core, 'random', None, self.lottery, t.s.TEST+1)

    def test_past_error_lag(self):
        core = self.core
        np.testing.assert_allclose(core.errors[:, 0], .25)
        np.testing.assert_allclose(core.errors[:, 1:], .875*core.errors[:, :-1]+
                                   .125*(core.forecast[:, :-1]-self.y[:, :-1])**2)

    def test_highest_priorities_wake_helpers(self):
        scores = t.priority(self.core, 'difficulty', self.coef, self.lottery)
        ids = t.route(self.core, 'difficulty', self.coef, self.lottery, t.QUOTA)
        np.testing.assert_allclose(np.take_along_axis(scores, ids, axis=0),
                                   np.sort(scores, axis=0)[::-1][:t.QUOTA])

    def test_all_active_matches_recent_three(self):
        ids = t.route(self.core, 'random', self.coef, self.lottery, t.s.TEST)
        p, chance = t.assist(self.core, self.inputs, self.y, ids)
        signals = t.net.sources(self.inputs, self.y, t.TRIO)
        expected = t.net.merge('recent', [signals[i] for i in t.TRIO])
        np.testing.assert_allclose(p, expected[0], atol=1e-11)
        np.testing.assert_allclose(chance, expected[1], atol=1e-11)

    def test_no_helpers_returns_base(self):
        p, chance = t.assist(self.core, self.inputs, self.y, np.empty((0, t.s.LENGTH), int))
        np.testing.assert_array_equal(p, self.core.forecast)
        np.testing.assert_array_equal(chance, self.core.likelihood)

    def test_sleeping_helpers_do_not_read_skipped_feedback(self):
        ids = t.route(self.core, 'rotation', None, self.lottery, t.QUOTA)
        altered = self.y.copy()
        altered[~t.mask(altered.shape, ids)] ^= 1
        # Keep the always-on base fixed to isolate the optional learners.
        for a, b in zip(t.assist(self.core, self.inputs, self.y, ids),
                        t.assist(self.core, self.inputs, altered, ids)):
            np.testing.assert_array_equal(a, b)

    def test_first_wake_starts_with_uniform_helpers(self):
        ids = np.zeros((1, t.s.LENGTH), dtype=int)
        ids[0, 50:] = 1
        p, _ = t.assist(self.core, self.inputs, self.y, ids)
        self.assertAlmostEqual(p[1, 50], (self.core.forecast[1, 50]+1)/3)

    def test_predictions_and_grants_do_not_see_current_reading(self):
        y = self.y.copy()
        y[:, 31:] ^= 1
        for mode in t.ROUTES:
            a, flags = t.predict(mode, self.inputs, self.y, self.coef, self.pair, self.lottery)
            b, other = t.predict(mode, self.inputs, y, self.coef, self.pair, self.lottery)
            np.testing.assert_array_equal(flags[:, :32], other[:, :32])
            np.testing.assert_array_equal(a[:, :32], b[:, :32])

    def test_task_order_does_not_change_difficulty_allocation(self):
        idx = np.arange(t.s.TEST)[::-1]
        a, flags = t.predict('difficulty', self.inputs, self.y, self.coef, self.pair, self.lottery)
        b, other = t.predict('difficulty', self.inputs[idx], self.y[idx], self.coef,
                             self.pair, self.lottery[idx])
        np.testing.assert_array_equal(a[idx], b)
        np.testing.assert_array_equal(flags[idx], other)

    def test_hidden_rules_not_used(self):
        generate = t.s.generate
        def changed(rep, training):
            data = generate(rep, training)
            return t.s.Batch(3-data.regimes, (data.rules+1)%len(t.s.ALL), data.inputs, data.readings)
        with patch.object(t.s, 'generate', side_effect=changed):
            _, coef, pair, lottery = t.prepare(t.PILOT)
        np.testing.assert_array_equal(coef, self.coef)
        np.testing.assert_array_equal(lottery, self.lottery)
        self.assertEqual(pair, self.pair)

    def test_demo_correction(self):
        core, _, p, on, truth = t.replay(t.PILOT, 'difficulty')
        self.assertTrue(on[5, 59])
        self.assertGreater(core.forecast[5, 59], .5)
        self.assertLess(p[5, 59], .5)
        self.assertEqual(truth[5, 59], 0)

    def test_published_runs_and_operation_counts(self):
        rows, trace = t.run(t.PILOT)
        for mode in ('difficulty', 'fixed_two', 'random', 'learned', 'rotation'):
            self.assertEqual(sum(r['calls'] for r in rows if r['mode'] == mode), 8*96*2)
        for name, batch in [('routing', rows), ('routing_trace', trace)]:
            with open(t.ROOT/(name+'.csv'), newline='') as f:
                records = csv.DictReader(f)
                for row in batch:
                    self.assertEqual(next(records), {k: str(v) for k, v in row.items()})

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_b, pg.K_n, pg.K_m, pg.K_g, pg.K_e, pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
