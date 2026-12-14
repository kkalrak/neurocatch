import csv
import random
import unittest
from unittest.mock import patch

import numpy as np

import forge as t


class ForgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episode = t.prepare(t.PILOT)
        cls.programs, cls.log, cls.test, cls.predictions, cls.weights = cls.episode

    def test_pool_includes_all_six_original_learners(self):
        self.assertEqual(len(set(t.PARTS)), 30)
        a = t.components(self.test.inputs, self.test.readings)
        b = t.s.observe(self.test.inputs, self.test.readings)
        np.testing.assert_allclose(a[:, :, t.OLD], b.forecast, atol=1e-11)

    def test_breeding_produces_valid_distinct_components(self):
        rng = random.Random(50)
        for pool in (t.POOL, t.OLD):
            parents = [t.sample(rng, pool) for _ in range(2)]
            for _ in range(100):
                p = t.breed(rng, *parents, pool)
                self.assertEqual(len(set(p.parts)), 4)
                self.assertTrue(set(p.parts) <= set(pool))
                self.assertIn(p.gain, t.GAIN)
                self.assertIn(p.gate, t.GATE)
                self.assertIn(p.share, t.SHARE)
                parents = [parents[1], p]

    def test_equal_budgets_and_shared_first_generation(self):
        histories = {}
        for mode in t.SEARCHES:
            trials = [r for r in self.log if r['search'] == mode]
            histories[mode] = [t.decode(r) for r in trials]
            self.assertEqual(len(trials), t.BATCH*t.GENERATIONS)
            self.assertEqual(len(set(histories[mode])), len(trials))
        self.assertEqual(histories['evolve'][:t.BATCH], histories['random'][:t.BATCH])
        self.assertTrue(all(set(p.parts) <= set(t.OLD) for p in histories['old_pool']))

    def test_parents_always_from_earlier_elites(self):
        for mode in t.SEARCHES:
            rows = [r for r in self.log if r['search'] == mode]
            for row in rows:
                n = (row['generation']-1)*t.BATCH
                if mode == 'random' or n == 0:
                    self.assertFalse(row['parents'])
                else:
                    parents = set(map(int, row['parents'].split('-')))
                    elite = sorted(rows[:n], key=lambda r: r['train_loss'])[:t.ELITES]
                    self.assertEqual(len(parents), 2)
                    self.assertTrue(parents <= {r['index'] for r in elite})

    def test_archived_champions_use_training_loss_only(self):
        for mode in t.SEARCHES:
            rows = [r for r in self.log if r['search'] == mode]
            for g, leader in enumerate(t.archived(self.log, mode)):
                self.assertEqual(leader['train_loss'],
                                 min(r['train_loss'] for r in rows[:(g+1)*t.BATCH]))
            self.assertEqual(t.decode(leader), self.programs[mode])
            np.testing.assert_allclose(self.predictions[mode], self.predictions[mode, g])
        np.testing.assert_allclose(self.predictions['founder'], self.predictions['evolve', 0])

    def test_likelihood_gain_and_conditional_redistribution(self):
        p = t.Program((0, 1, 2, 3), 2., .4, .5)
        chances = np.array([[[.1, .2, .3, .4], [.8, .8, .8, .8], [.6, .6, .6, .6]]])
        scores, trace = t.evaluate([p], chances, True)
        raw = np.arange(1, 5)**2
        expected = .6*raw/raw.sum()+.1
        np.testing.assert_allclose(trace[0, 0, 0], .25)
        np.testing.assert_allclose(trace[0, 0, 1], expected)
        np.testing.assert_allclose(trace[0, 0, 2], expected)
        self.assertAlmostEqual(scores[0], -np.log([.25, .8, .6]).mean())

    def test_predictions_precede_feedback(self):
        altered = self.test.readings.copy()
        altered[0, 45:] = 1-altered[0, 45:]
        predictions, weights = t.execute(self.programs, self.test.inputs, altered)
        for m in self.programs:
            np.testing.assert_allclose(predictions[m][:, :46], self.predictions[m][:, :46])
            np.testing.assert_allclose(weights[m][:, :46], self.weights[m][:, :46])
            np.testing.assert_allclose(predictions[m][1:], self.predictions[m][1:])
        self.assertFalse(np.allclose(predictions['evolve'][0, 46:], self.predictions['evolve'][0, 46:]))

    def test_programs_and_forecasts_independent_of_hidden_truth(self):
        original = t.s.generate
        def alter(rep, training):
            b = original(rep, training)
            return t.replace(b, regimes=3-b.regimes, rules=(b.rules+1)%len(t.s.ALL))
        with patch.object(t.s, 'generate', side_effect=alter):
            programs, log, _, predictions, _ = t.prepare(t.PILOT)
        self.assertEqual(programs, self.programs)
        self.assertEqual(log, self.log)
        for mode in t.MODES:
            np.testing.assert_array_equal(predictions[mode], self.predictions[mode])

    def test_weights_are_normalized_and_uniform_control_is_fixed(self):
        for w in self.weights.values():
            self.assertTrue(np.all(w >= 0))
            np.testing.assert_allclose(w.sum(axis=2), 1)
        np.testing.assert_allclose(self.weights['uniform'], .25)
        for m in ('no_reset', 'uniform'):
            self.assertEqual(self.programs[m].parts, self.programs['evolve'].parts)

    def test_phase_33_reproduced_on_identical_data(self):
        model, data, h, _, picked = t.s.prepare(t.OFFSET+t.PILOT)
        np.testing.assert_array_equal(self.test.inputs, data.inputs)
        for m, old in [('learned33', 'learned'), ('bayes33', 'bayes'), ('fixed33', 'train_best')]:
            np.testing.assert_allclose(self.predictions[m], t.s.forecasts(h, picked[old]))

    def test_paired_comparisons(self):
        rows, _, _ = t.run(t.PILOT)
        for p in t.comparisons(rows, 1):
            self.assertEqual(p['low95'], p['high95'])
            self.assertEqual(p['lower']+p['equal']+p['higher'], 8 if p['group'] == 'all' else 4)

    def test_published_first_set(self):
        for name, batch in zip(('forge', 'forge_search', 'forge_progress'), t.run(t.PILOT)):
            with open(t.ROOT/(name+'.csv'), newline='') as f:
                reader = csv.DictReader(f)
                for row in batch:
                    self.assertEqual(next(reader), {k: str(v) for k, v in row.items()})

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_LEFT, pg.K_RIGHT, pg.K_m, pg.K_t, pg.K_g, pg.K_r,
                pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
