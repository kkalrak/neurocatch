import csv
import unittest
from unittest.mock import patch

import numpy as np

import strategy as t


class StrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rep = t.PILOT
        cls.episode = t.prepare(cls.rep)
        cls.model, cls.test, cls.h, cls.cost, cls.weights = cls.episode
        train = t.generate(cls.rep, True)
        cls.examples = t.observe(train.inputs, train.readings)

    def test_environments_balanced_and_test_rates_unseen(self):
        self.assertTrue(set(t.TRAIN_SETTINGS).isdisjoint(t.TEST_SETTINGS))
        for train in (False, True):
            batch = t.generate(self.rep, train)
            a, b = batch.regimes.T
            half = len(a)//2
            np.testing.assert_array_equal(a[:half], b[:half])
            np.testing.assert_array_equal(3-a[half:], b[half:])
            self.assertFalse(np.array_equal(batch.inputs[0], batch.inputs[-1]))

    def test_training_subsets_nested_balanced(self):
        groups = t.generate(self.rep, True).regimes
        previous = set()
        for count in (8, 16, t.TRAIN):
            ids = t.training_indices(count)
            self.assertTrue(previous < set(ids))
            previous = set(ids)
            self.assertEqual(len(previous), count)
            np.testing.assert_array_equal(np.bincount(groups[ids, 0]), [count//4]*4)
            self.assertEqual(sum(groups[ids, 0] == groups[ids, 1]), count//2)
        with self.assertRaises(ValueError):
            t.training_indices(7)

    def test_first_update_matches_binary_bayes(self):
        h = t.observe(np.array([[0, 0]]), np.array([[1, 0]]))
        np.testing.assert_allclose(h.forecast[0, 0], .5)
        np.testing.assert_allclose(h.forecast[0, 1], (1-t.RATES)*(1-t.NOISE)+.5*t.RATES)
        np.testing.assert_allclose(h.surprise[0, 0], np.log(2))

    def test_surprise_is_log_loss_of_sensor_prediction(self):
        p = self.h.forecast*(1-2*t.NOISE)+t.NOISE
        likelihood = np.where(self.test.readings[:, :, None], p, 1-p)
        np.testing.assert_allclose(self.h.surprise, -np.log(likelihood), atol=1e-10)

    def test_training_targets_end_at_episode_boundary(self):
        losses = self.examples.surprise
        y = t.targets(losses)
        for i in (0, 44, t.LENGTH-1):
            avg = losses[:, i:i+t.HORIZON].mean(axis=1)
            np.testing.assert_allclose(y[:, i], avg-avg.mean(axis=1, keepdims=True), atol=1e-12)
        np.testing.assert_allclose(y.sum(axis=2), 0, atol=1e-12)

    def test_no_current_or_future_readings_in_decisions(self):
        y = self.test.readings.copy()
        cut = 48
        y[:, cut:] = 1-y[:, cut:]
        alt = t.observe(self.test.inputs, y)
        _, other = t.choices(self.model, t.fit(self.examples, raw=True), alt)
        np.testing.assert_array_equal(alt.forecast[:, :cut+1], self.h.forecast[:, :cut+1])
        np.testing.assert_array_equal(alt.features[:, :cut+1], self.h.features[:, :cut+1])
        for m, w in other.items():
            np.testing.assert_allclose(w[:, :cut+1], self.weights[m][:, :cut+1])
        self.assertFalse(np.allclose(other['learned'][:, cut+1:], self.weights['learned'][:, cut+1:]))

    def test_learner_never_receives_clean_labels(self):
        real = t.generate
        def alter(rep, training):
            b = real(rep, training)
            return t.Batch(3-b.regimes, (b.rules+1)%len(t.ALL), b.inputs, b.readings)
        with patch.object(t, 'generate', side_effect=alter):
            model, _, _, costs, weights = t.prepare(self.rep)
        np.testing.assert_array_equal(model.coef, self.model.coef)
        np.testing.assert_array_equal(costs, self.cost)
        for mode in t.MODES:
            np.testing.assert_array_equal(weights[mode], self.weights[mode])

    def test_separate_streams_for_learned_selector(self):
        y = self.test.readings.copy()
        y[0] = 1-y[0]
        alt = t.observe(self.test.inputs, y)
        weights = t.mix(self.model.estimate(alt.features))
        np.testing.assert_allclose(weights[1:], self.weights['learned'][1:])

    def test_mix_and_single_choice(self):
        self.assertEqual(set(self.weights), set(t.MODES))
        for w in self.weights.values():
            np.testing.assert_allclose(w.sum(axis=2), 1)
            self.assertTrue(np.all(w >= 0))
            p = t.forecasts(self.h, w)
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
        for i, name in enumerate(t.FIXED):
            np.testing.assert_allclose(t.forecasts(self.h, self.weights[name]), self.h.forecast[:, :, i])
        np.testing.assert_array_equal(self.weights['single'].argmax(axis=2), self.cost.argmin(axis=2))
        np.testing.assert_allclose(self.weights['learned'].sum(axis=0),
                                   self.weights['swapped'].sum(axis=0))

    def test_mixture_uses_both_memory_and_noise_settings(self):
        w = self.weights['learned'][4]
        self.assertGreater(w[47, [0, 3]].sum(), .5)
        self.assertGreater(w[-1, [2, 5]].sum(), .7)
        self.assertGreater(w[-1, 3:].sum(), .7)
        self.assertEqual(self.model.best, 4)

    def test_paired_intervals_by_set(self):
        rows, _ = t.run(self.rep)
        pairs = list(t.comparisons(rows, 1))
        for p in pairs:
            self.assertEqual(p['low95'], p['difference'])
            self.assertEqual(p['high95'], p['difference'])
            total = p['lower']+p['equal']+p['higher']
            self.assertEqual(total, t.TEST if p['group'] == 'all' else t.TEST//2)

    def test_published_first_set(self):
        for name, batch in zip(('strategy', 'strategy_trace'), t.run(self.rep)):
            with open(t.ROOT/(name+'.csv'), newline='') as f:
                reader = csv.DictReader(f)
                for row in batch:
                    self.assertEqual(next(reader), {k: str(v) for k, v in row.items()})

    def test_viewer_keys(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_j, pg.K_n, pg.K_b, pg.K_e, pg.K_m, pg.K_LEFT,
                pg.K_RIGHT, pg.K_g, pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
