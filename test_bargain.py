import csv
import unittest
from unittest.mock import patch

import numpy as np

import bargain as b


class BargainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights, cls.model, cls.history = b.train(b.PILOT)
        cls.batch = b.tasks(2850000+b.PILOT, b.TEST)

    def task(self, i=7):
        return b.case_at(self.batch, i)

    def test_each_station_has_four_assignments(self):
        for site in range(4):
            ids = np.flatnonzero(b.SITE == site)
            self.assertEqual(len(ids), 4)
            self.assertEqual({tuple(row) for row in b.PLANS[ids, 1:]},
                             {(0, 0), (1, 0), (0, 1), (1, 1)})
        np.testing.assert_array_equal(b.PAD.sum(axis=1), np.ones((1, 16)))
        np.testing.assert_array_equal(b.LEAD.sum(axis=1), np.ones((1, 16)))

    def test_first_offer_cannot_read_private_partner_state(self):
        first = self.task()
        changed = b.Tasks(*(value.copy() for value in vars(first).values()))
        changed.energy[0, 1] = 1
        changed.costs[0, 1] += 99
        changed.fault[0] = not first.fault[0]
        records = []
        for task in (first, changed):
            trace = []
            b.play(task, self.weights, self.model, trace=trace)
            records.append(trace[0])
        for column in (0, 2, 3):
            np.testing.assert_array_equal(records[0][column][0], records[1][column][0])

    def test_predictor_counts_other_agent_and_only_active_rows(self):
        model = b.Predictor()
        bins = np.zeros((2, 2, 16), dtype=int)
        bins[:, 1] = 1
        ability = np.zeros_like(bins, dtype=bool)
        ability[0, 1] = True
        model.record(bins, ability, np.array([[0, 1], [2, 3]]), np.array([True, False]))
        self.assertEqual(tuple(model.n[:2]), (16, 16))
        self.assertEqual(tuple(model.can[:2]), (16, 0))
        self.assertEqual(tuple(model.will[:2]), (1, 1))

    def test_negotiation_cannot_change_estimator(self):
        before = [v.copy() for v in vars(self.model).values()]
        trace = []
        b.play(self.task(), self.weights, self.model, trace=trace, audit=True)
        for _, _, ability, intent, _ in trace:
            self.assertTrue(np.all((ability >= 0) & (ability <= 1)))
            np.testing.assert_allclose(intent.sum(axis=1), 1)
        for old, new in zip(before, vars(self.model).values()):
            np.testing.assert_array_equal(old, new)

    def test_disagreement_does_not_spend_energy_or_trigger_outage(self):
        task = self.task()
        result = b.play(task, self.weights, self.model, 'greedy')
        self.assertFalse(result['success'][0])
        self.assertFalse(result['blocked'][0])
        self.assertEqual(result['attempts'][0], 0)
        self.assertEqual(result['reserve'][0], task.energy.sum())

    def test_first_failure_and_new_plan(self):
        task = self.task()
        trace = []
        result = b.play(task, self.weights, self.model, trace=trace)
        self.assertEqual([e[-1] for e in trace], ['Different offers', 'Outage', 'Different offers', 'Charged'])
        self.assertNotEqual(b.SITE[trace[1][0][0]], b.SITE[trace[3][0][0]])
        np.testing.assert_array_equal(trace[2][1], task.energy[0]-1)
        self.assertEqual(result['accepts'][0], 2)
        self.assertTrue(result['success'][0])
        stop = b.play(task, self.weights, self.model, 'no_retry')
        self.assertFalse(stop['success'][0])
        self.assertEqual(stop['attempts'][0], 1)

    def test_failed_station_stays_closed_and_matching_is_not_rewarded(self):
        task = self.task()
        task.energy = np.full((1, 2), 100)
        task.fault = np.array([True])
        trace = []
        result = b.play(task, np.zeros_like(self.weights), self.model, trace=trace)
        self.assertEqual(trace[0][-1], 'Outage')
        self.assertTrue(all(row[-1] == 'Site closed' for row in trace[1:]))
        self.assertEqual(result['reward'][0], 0)
        self.assertEqual(result['reserve'][0], 200-2*b.ROUNDS)

    def test_fixed_assignments_and_physical_bounds(self):
        for mode in b.MODES:
            result = b.play(self.batch, self.weights, self.model, mode)
            ids = result['plan'][result['success']]
            if mode == 'fixed_role':
                self.assertTrue(np.all(b.LEFT_ID[ids] == 0))
            if mode == 'fixed_order':
                self.assertTrue(np.all(b.FIRST[ids] == 0))
            feasible = ((self.batch.costs+self.batch.fault[:, None, None]) <=
                        self.batch.energy[:, :, None]).all(axis=1).any(axis=1)
            self.assertFalse(np.any(result['success'] & ~feasible))

    def test_execution_matches_batched_costs_and_order(self):
        for case in range(16):
            task = self.task(case)
            for plan in range(16):
                frames = list(b.execution(task, np.array([40, 40]), plan))
                positions, balance, name = frames[-1]
                np.testing.assert_array_equal(positions, b.DEST[0, :, plan])
                np.testing.assert_array_equal(40-balance, task.costs[0, :, plan])
                self.assertTrue(frames[-2][-1].startswith('AB'[b.FIRST[plan]]))
                self.assertTrue(name.startswith('AB'[1-b.FIRST[plan]]))

    def test_validation_selection_and_replay(self):
        picked = max(self.history, key=lambda x: x['validation'])
        np.testing.assert_array_equal(self.weights, [picked[k] for k in b.FEATURES])
        with open(b.ROOT/'bargain.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), b.RUNS*b.TEST*len(b.MODES))
        for mode in b.MODES:
            replay = list(b.evaluate(b.PILOT, self.weights, self.model, self.batch, mode))
            expected = [r for r in rows if int(r['rep']) == b.PILOT and r['mode'] == mode]
            self.assertEqual([{k: str(v) for k, v in row.items()} for row in replay], expected)
            single = b.Replay(self.batch, 7, self.weights, self.model, mode)
            self.assertEqual(single.result['plan'][0], replay[7]['plan'])

    def test_viewer(self):
        old = b.pg.display.get_surface().get_size()
        keys = [b.pg.K_n, b.pg.K_m, b.pg.K_RIGHT, b.pg.K_LEFT, b.pg.K_g,
                b.pg.K_r, b.pg.K_SPACE, b.pg.K_ESCAPE]
        events = [[b.pg.event.Event(b.pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(b.pg.event, 'get', side_effect=events), patch.object(b.pg.time, 'wait'):
                b.demo()
        finally:
            b.pg.display.set_mode(old)
