import csv
import random
import unittest
from unittest.mock import patch

import numpy as np

import wiring as t


class WiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rep = t.DEMO
        cls.graphs, cls.log, cls.pruning, cls.test, cls.pred = t.prepare(cls.rep)
        cls.data = t.sources(cls.test.inputs, cls.test.readings, t.ALL)

    def test_canonical_graphs_drop_dead_and_duplicate_heads(self):
        self.assertIsNone(t.graph('recent', (), (('memory', ()),)))
        g = t.graph('recent', (1,), (('memory', (2,)), ('mean', (2, 1)), ('mean', (1, 2))))
        self.assertEqual(g.code(), 'recent(1,2,mean(1,2))')
        self.assertEqual(g.edges, 5)
        self.assertEqual(g.active, (1, 2))
        self.assertEqual(t.graph('mean', (), (('memory', (0, 1)),)), t.graph('memory', (0, 1)))

    def test_valid_mutations_and_monotone_deletions(self):
        rng = random.Random(36)
        for _ in range(100):
            g = t.mutate(rng, t.sample(rng))
            if g is None:
                continue
            self.assertTrue(set(g.active) <= set(t.ALL))
            self.assertLessEqual(len(g.heads), 2)
            for child in t.deletions(g):
                self.assertTrue(set(child.active) <= set(g.active))
                self.assertLess(child.edges, g.edges)

    def test_memory_and_mean_reproduce_phase_33(self):
        h = t.s.observe(self.test.inputs, self.test.readings)
        for op, weights in [('mean', np.full_like(h.forecast, 1/t.s.N)),
                            ('memory', t.s.mix(h.evidence, 1.))]:
            graph = t.graph(op, t.ALL)
            p, _ = t.forward(graph, self.data)
            np.testing.assert_allclose(p, t.s.forecasts(h, weights), atol=1e-11)

    def test_recent_window_excludes_current_and_old_readings(self):
        n = t.WINDOW+3
        p = np.zeros((1, n))
        like = np.full_like(p, .5)
        like[0, 0] = .25
        out, _ = t.merge('recent', [(p+1, like), (p, np.full_like(p, .5))])
        self.assertAlmostEqual(out[0, 0], .5)
        self.assertAlmostEqual(out[0, 1], 1/3)
        self.assertAlmostEqual(out[0, t.WINDOW], 1/3)
        self.assertAlmostEqual(out[0, t.WINDOW+1], .5)

    def test_sparse_execution_only_computes_distinct_sources_once(self):
        g = self.graphs['pruned']
        self.assertEqual(g.code(), 'memory(1,4,recent(1,5))')
        with patch.object(t, 'sources', wraps=t.sources) as collect:
            p = t.execute(g, self.test.inputs, self.test.readings)
        self.assertEqual(collect.call_count, 1)
        self.assertEqual(collect.call_args.args[2], (1, 4, 5))
        np.testing.assert_allclose(p, t.forward(g, self.data)[0], atol=1e-11)

    def test_no_current_or_future_reading_leaks(self):
        y = self.test.readings.copy()
        y[0, 45:] = 1-y[0, 45:]
        for m, g in self.graphs.items():
            p = t.execute(g, self.test.inputs, y)
            np.testing.assert_array_equal(p[:, :46], self.pred[m][:, :46])
            np.testing.assert_array_equal(p[1:], self.pred[m][1:])
        self.assertFalse(np.array_equal(p[0, 46:], self.pred[m][0, 46:]))

    def test_hidden_labels_do_not_affect_selection(self):
        original = t.s.generate
        def altered(rep, training):
            b = original(rep, training)
            return t.s.Batch(3-b.regimes, (b.rules+1)%len(t.s.ALL), b.inputs, b.readings)
        with patch.object(t.s, 'generate', side_effect=altered):
            graphs, log, pruning, _, pred = t.prepare(self.rep)
        self.assertEqual(self.graphs, graphs)
        self.assertEqual(self.log, log)
        self.assertEqual(self.pruning, pruning)
        for m in self.pred:
            np.testing.assert_array_equal(self.pred[m], pred[m])

    def test_matched_search_budgets(self):
        methods = [[r for r in self.log if r['search'] == m] for m in ('evolve', 'random')]
        for rows in methods:
            self.assertEqual(len(set(r['wiring'] for r in rows)), t.GENERATIONS*t.BATCH)
            for r in rows:
                end = r['generation']*t.BATCH
                self.assertEqual(rows[r['leader']]['objective'], min(a['objective'] for a in rows[:end]))
                if r['parent'] is not None:
                    self.assertLess(r['parent'], end-t.BATCH)
        self.assertEqual(*[[r['wiring'] for r in rows[:t.BATCH]] for rows in methods])

    def test_pruning_stops_at_local_minimum(self):
        batch = t.s.generate(t.OFFSET+self.rep, True)
        judge = t.Judge(t.sources(batch.inputs, batch.readings, t.ALL))
        for m, before in [('pruned', 'before'), ('random', 'random_before')]:
            chain = judge.prune(self.graphs[before])
            self.assertEqual(chain[-1], self.graphs[m])
            for parent, child in zip(chain, chain[1:]):
                self.assertLess(judge.objective(child), judge.objective(parent))
                self.assertLess(child.edges, parent.edges)
            for child in t.deletions(chain[-1]):
                self.assertGreaterEqual(judge.objective(child), judge.objective(chain[-1]))

    def test_flat_search_includes_all_original_subsets(self):
        self.assertFalse(self.graphs['flat_search'].heads)
        self.assertEqual(self.graphs['flat_same'].active, self.graphs['pruned'].active)
        train = t.s.generate(t.OFFSET+self.rep, True)
        judge = t.Judge(t.sources(train.inputs, train.readings, t.ALL))
        costs = [judge.objective(t.graph(op, group)) for op in t.OPS for n in range(1, 7)
                 for group in t.combinations(t.ALL, n)]
        self.assertEqual(len(judge.losses), 177)
        self.assertEqual(judge.objective(self.graphs['flat_search']), min(costs))

    def test_published_first_set(self):
        for name, batch in zip(('wiring', 'wiring_search', 'wiring_pruning'), t.run(t.PILOT)):
            with open(t.ROOT/(name+'.csv'), newline='') as f:
                records = csv.DictReader(f)
                for row in batch:
                    self.assertEqual(next(records), {k: '' if v is None else str(v) for k, v in row.items()})

    def test_replay_matches_final_test_loss(self):
        for m in ('pruned', 'random', 'flat_search'):
            steps, risks = t.replay(self.rep, m)
            self.assertEqual(steps[-1][0], self.graphs[m])
            self.assertAlmostEqual(steps[-1][1], risks[m])

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_LEFT, pg.K_RIGHT, pg.K_m, pg.K_g, pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
