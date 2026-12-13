import csv
import random
import unittest
from unittest.mock import patch

import causes as c


class TestCauses(unittest.TestCase):
    def test_complete_distinct_family(self):
        self.assertEqual(len(c.ALL), 2+12+15*10)
        self.assertEqual(len(set(c.OUTPUT)), len(c.ALL))
        for h, outputs in zip(c.HYPOTHESES, c.OUTPUT):
            changed = tuple(i for i in range(c.K)
                            if any(outputs[x] != outputs[x ^ (1 << i)] for x in c.VALUES))
            self.assertEqual(changed, h.features)

    def test_only_proxies_track_causes(self):
        w = c.generate(c.PILOT)
        causes = c.HYPOTHESES[w.target].features
        self.assertFalse(set(causes) & set(w.copies))
        self.assertEqual((len(w.ordinary), len(w.shifted)), (16, 48))
        self.assertEqual(set(w.ordinary+w.shifted), set(c.VALUES))
        for x in c.VALUES:
            self.assertEqual(x in w.ordinary,
                             all(c.bit(x, i) == c.bit(x, j) for i, j in zip(causes, w.copies)))
            for j in w.copies:
                self.assertEqual(w.outcome(x), w.outcome(x ^ (1 << j)))

    def test_even_all_passive_inputs_cannot_identify_causes(self):
        w = c.generate(c.PILOT)
        ids = c.ALL
        for x in w.ordinary:
            ids = c.update(ids, x, w.outcome(x))
        self.assertEqual(len(ids), 4)
        self.assertEqual(len({c.HYPOTHESES[i].features for i in ids}), 4)

    def test_same_first_six_observations(self):
        w, traces, _ = c.prepare(c.PILOT)
        for trace in traces.values():
            self.assertEqual(trace[:c.INITIAL], traces['active'][:c.INITIAL])
            self.assertEqual(len(set(t.x for t in trace)), c.LIMIT)
            for t in trace:
                self.assertIn(w.target, t.after)
                self.assertEqual(set(t.after), {i for i in t.before if c.OUTPUT[i][t.x] == t.y})

    def test_queries_are_single_changes_and_maximize_disagreement(self):
        w, traces, _ = c.prepare(c.PILOT)
        for mode in ('active', 'random_flip'):
            pool = c.candidates(w.ordinary[:c.INITIAL])
            for t in traces[mode][c.INITIAL:]:
                self.assertEqual((t.source ^ t.x).bit_count(), 1)
                self.assertIn(t.source, w.ordinary[:c.INITIAL])
                if mode == 'active':
                    def score(x):
                        return abs(len(t.before)-2*c.votes(t.before, x))
                    self.assertEqual(score(t.x), min(map(score, pool)))
                self.assertEqual(pool.pop(t.x), t.source)

    def test_no_extra_labels_or_access_to_unused_observations(self):
        w, traces, _ = c.prepare(c.PILOT)
        for m in c.POLICIES:
            inputs = w.ordinary[:c.LIMIT if m == 'passive' else c.INITIAL]
            with patch.object(c.World, 'outcome', wraps=w.outcome) as oracle:
                trace = c.learn(m, inputs, oracle, 3200000+c.PILOT)
            self.assertEqual(trace, traces[m])
            self.assertEqual([call.args[0] for call in oracle.call_args_list],
                             [t.x for t in trace])

    def test_demo_and_unresolved_case(self):
        w, traces, banks = c.prepare(c.PILOT)
        t = traces['active'][7]
        self.assertEqual((len(t.before), len(t.after)), (4, 2))
        self.assertEqual((w.outcome(t.source), t.y), (1, 0))
        self.assertEqual(traces['active'][8].after, (w.target,))
        self.assertEqual(len(banks['passive']), 4)
        hard, _, banks = c.prepare(c.HARD_REP)
        self.assertIn(hard.target, banks['active'])
        self.assertEqual(len(banks['active']), 2)

    def test_maps_paired_and_predictions_frozen(self):
        w, _, banks = c.prepare(c.PILOT)
        boards = list(c.boards(c.PILOT, w))
        rng = random.Random(1)
        rng.shuffle(boards)
        shapes = {}
        pred = c.masks(c.probabilities(banks['passive']))
        physical = c.masks(c.OUTPUT[w.target])
        for case, group, b in boards:
            key = (b.start, b.depot, b.goal, tuple(link for link, _ in b.marks),
                   tuple(link for link, x in b.marks if x == c.COMMON))
            self.assertEqual(key, shapes.setdefault(case, key))
            self.assertEqual(len(key[-1]), 4)
            pool = w.ordinary if group == 'matched' else w.shifted
            self.assertTrue(all(x == c.COMMON or x in pool for _, x in b.marks))
            model = c.Model(c.rules.layout(b, physical))
            expected = c.deliver(b, physical, model)
            attempt = c.deliver(b, pred, model)
            self.assertLessEqual(attempt[0], expected[0])
            self.assertEqual(expected[1], 0)
            self.assertLessEqual(len(attempt[2].split()), c.STEPS)
            self.assertEqual(attempt, c.deliver(b, pred, model))
        self.assertEqual(len(shapes), c.MAPS)

    def test_unseen_scores_exclude_every_probe(self):
        w, traces, banks = c.prepare(c.PILOT)
        _, scores, _ = c.run(c.PILOT)
        unseen = set(w.shifted)-{t.x for trace in traces.values() for t in trace}
        for row in scores:
            probs = c.probabilities(banks[row['mode']])
            self.assertEqual(row['unseen_n'], len(unseen))
            self.assertAlmostEqual(row['unseen_mse'],
                                   sum((w.outcome(x)-probs[x])**2 for x in unseen)/len(unseen))

    def test_supplementary_budget_counts(self):
        data = c.check_budgets(c.PILOT+c.RUNS, 12)
        for m in c.POLICIES:
            counts = [r['exact'] for r in data if r['mode'] == m]
            self.assertEqual(counts, sorted(counts))
            self.assertEqual(counts[0], 0)
            self.assertLessEqual(counts[-1], 12)

    def test_published_first_set(self):
        for name, batch in zip(('causes_learning', 'causes', 'causes_tasks'), c.run(c.PILOT)):
            with open(c.ROOT/(name+'.csv'), newline='') as f:
                rows = csv.DictReader(f)
                for row in batch:
                    self.assertEqual(next(rows), {k: str(v) for k, v in row.items()})

    def test_controls(self):
        pg = c.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_n, pg.K_b, pg.K_h, pg.K_f, pg.K_m, pg.K_LEFT,
                pg.K_RIGHT, pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                c.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
