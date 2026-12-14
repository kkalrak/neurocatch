import csv
import unittest
from unittest.mock import patch

import numpy as np

import formula as t


class FormulaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episode = t.prepare(t.PILOT)
        cls.archive, cls.log, cls.data, cls.weights, cls.pred, cls.failed = cls.episode
        cls.h = t.s.observe(cls.data.inputs, cls.data.readings)
        cls.chances = t.six_chances(cls.h)

    def test_grammar_and_splicing(self):
        self.assertFalse(t.valid(('min', 'p', 'm')))
        self.assertFalse(t.valid(('+', 'w', 'p_not_a_variable')))
        self.assertTrue(t.valid(t.BAYES))
        self.assertEqual(t.node('*', 'w', 'p'), t.BAYES)
        tree = t.splice(t.BAYES, (2,), ('+', '0.05', 'w'))
        self.assertEqual(t.display(tree), '(p * (0.05 + w))')
        self.assertEqual(len(list(t.paths(tree))), 5)
        for _ in range(t.MAX_DEPTH):
            tree = t.node('*', tree, 'p')
        self.assertFalse(t.valid(tree))

    def test_bayes_equivalence(self):
        _, w, rejected = t.evaluate(t.BAYES, self.chances, True)
        self.assertFalse(rejected.any())
        np.testing.assert_allclose(w, self.weights['bayes'], atol=1e-12)
        np.testing.assert_allclose(t.s.forecasts(self.h, w), self.pred['bayes'], atol=1e-11)

    def test_first_winner_works_as_a_smoothed_update(self):
        expr = self.archive['evolve'][-1]
        self.assertEqual(t.display(expr), '(p * (w + min(0.01, p)))')
        p = self.chances[:, :-1]
        w = self.weights['evolve']
        self.assertTrue((p > .01).all())
        raw = p*(w[:, :-1]+.01)
        np.testing.assert_allclose(w[:, 1:], raw/raw.sum(axis=2, keepdims=True))

    def test_weighted_mean_is_per_environment(self):
        expr = ('+', ('*', 'w', 'p'), 'm')
        _, w, _ = t.evaluate(expr, self.chances, True)
        raw = self.chances[:, 0]/t.s.N + self.chances[:, 0].mean(axis=1, keepdims=True)
        np.testing.assert_allclose(w[:, 1], raw/raw.sum(axis=1, keepdims=True))

    def test_rejects_nonfinite_negative_zero_and_oversized(self):
        bad = [('/', 'p', ('-', 'w', 'w')), ('-', 'w', 'p'),
               ('*', 'w', ('-', 'p', 'p')), ('/', 'p', ('*', 'w', '0.000000001')),
               ('min', 'w', ('/', 'p', ('-', 'w', 'w')))]
        for expr in bad:
            cost, _, rejected = t.evaluate(expr, self.chances)
            self.assertTrue(np.isinf(cost))
            self.assertTrue(rejected.any())

    def test_invalid_test_round_keeps_only_affected_weights(self):
        p = np.array([[[.1, .9], [.7, .8]], [[.6, .8], [.8, .9]]])
        _, w, count = t.evaluate(('-', 'p', 'w'), p, True)
        np.testing.assert_array_equal(count, [1, 0])
        np.testing.assert_allclose(w[0, 1], [.5, .5])
        np.testing.assert_allclose(w[1, 1], [.25, .75])

    def test_current_reading_not_used_before_prediction(self):
        readings = self.data.readings.copy()
        readings[0, 41:] = 1-readings[0, 41:]
        altered = t.s.observe(self.data.inputs, readings)
        _, w, _ = t.evaluate(self.archive['evolve'][-1], t.six_chances(altered), True)
        p = t.s.forecasts(altered, w)
        np.testing.assert_allclose(p[:, :42], self.pred['evolve'][:, :42])
        np.testing.assert_allclose(p[1:], self.pred['evolve'][1:])
        self.assertFalse(np.allclose(p[0, 42:], self.pred['evolve'][0, 42:]))

    def test_search_budget_and_lineage(self):
        first = []
        for name in t.SEARCHES:
            rows = [r for r in self.log if r['search'] == name]
            self.assertEqual(len(set(r['formula'] for r in rows)), t.BATCH*t.GENERATIONS)
            first.append([r['formula'] for r in rows[:t.BATCH]])
            for r in rows:
                start = (r['generation']-1)*t.BATCH
                if r['parents']:
                    self.assertEqual(name, 'evolve')
                    valid = [q for q in rows[:start] if not q['rejected']]
                    elite = sorted(valid, key=lambda q: (q['train_loss'], q['nodes'], q['index']))[:4]
                    for parent in map(int, r['parents'].split('-')):
                        self.assertIn(parent, [q['index'] for q in elite])
                self.assertFalse(rows[r['leader']]['rejected'])
                self.assertLess(rows[r['leader']]['index'], start+t.BATCH)
            self.assertTrue(all(t.valid(e) for e in self.archive[name]))
        self.assertEqual(*first)

    def test_search_never_receives_true_rules(self):
        original = t.s.generate
        def modify(rep, training):
            b = original(rep, training)
            return t.f.replace(b, regimes=3-b.regimes, rules=(b.rules+1)%len(t.s.ALL))
        with patch.object(t.s, 'generate', side_effect=modify):
            archive, log, _, _, pred, _ = t.prepare(t.PILOT)
        self.assertEqual(self.archive, archive)
        self.assertEqual(self.log, log)
        for mode in t.MODES:
            np.testing.assert_array_equal(self.pred[mode], pred[mode])

    def test_template_reproduces_four_component_version(self):
        p = t.f.Program((0, 1, 2, 3), 1.5, .35, .4)
        for actual, expected in zip(t.template([p], self.chances[:, :, :4], True),
                                    t.f.evaluate([p], self.chances, True)):
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_previous_experiments_replayed_on_same_data(self):
        _, _, data, pred, _ = t.f.prepare(t.PILOT)
        np.testing.assert_array_equal(data.inputs, self.data.inputs)
        for m, name in [('forge34', 'evolve'), ('learned33', 'learned33'), ('bayes', 'bayes33')]:
            np.testing.assert_allclose(self.pred[m], pred[name], atol=1e-12)

    def test_published_first_set(self):
        for name, batch in zip(('formula', 'formula_search', 'formula_progress'), t.run(t.PILOT)):
            with open(t.ROOT/(name+'.csv'), newline='') as f:
                reader = csv.DictReader(f)
                for row in batch:
                    self.assertEqual(next(reader), {k: str(v) for k, v in row.items()})

    def test_fresh_streams_reuse_fitted_formulas(self):
        fitted = t.fit(t.PILOT)
        with patch.object(t, 'fit', side_effect=AssertionError('unexpected refit')):
            archive, log, test, *_ = t.prepare(t.PILOT, fitted, t.TRANSFER_OFFSET)
            rows = t.run(t.PILOT, fitted, t.TRANSFER_OFFSET)[0]
        self.assertEqual(self.archive, archive)
        self.assertEqual(self.log, log)
        self.assertFalse(np.array_equal(self.data.inputs, test.inputs))
        self.assertGreaterEqual(t.TRANSFER_OFFSET-t.f.OFFSET, t.RUNS)
        with open(t.ROOT/'formula_transfer.csv', newline='') as f:
            reader = csv.DictReader(f)
            for row in rows:
                self.assertEqual(next(reader), {k: str(v) for k, v in row.items()})

    def test_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_n, pg.K_b, pg.K_LEFT, pg.K_RIGHT, pg.K_m, pg.K_t, pg.K_g,
                pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=key)] for key in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
