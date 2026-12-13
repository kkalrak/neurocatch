import csv
import unittest
from unittest.mock import patch

import numpy as np
import grammar as t


class GrammarTests(unittest.TestCase):
    def test_held_out_triples_but_all_pairs_seen(self):
        for rep in range(t.PILOT, t.PILOT+t.RUNS):
            train, test = t.split(rep)
            self.assertEqual(sorted([*train, *test]), list(range(64)))
            for i, j in ((0, 1), (0, 2), (1, 2)):
                pair = t.STATES[:, i]*4 + t.STATES[:, j]
                np.testing.assert_array_equal(np.bincount(pair[train]), np.full(16, 3))
                np.testing.assert_array_equal(np.bincount(pair[test]), np.ones(16))

    def test_discrete_probabilities_and_gradients(self):
        rng = np.random.default_rng(22)
        weights = [rng.normal(0, .12, (2, 12, 12)) for _ in range(2)]
        x = t.BASIS[np.array([[0, 5, 23], [46, 3, 57]])]

        def loss():
            q = t.probabilities(x, weights[0])
            p = t.probabilities(t.BASIS, weights[1])
            mass = np.exp(np.log(q) @ t.BASIS.T)
            np.testing.assert_allclose(mass.sum(axis=-1), 1)
            cost = -x @ np.log(p).swapaxes(-1, -2)
            return (mass*cost).sum() / x.shape[1]

        for w, grad in zip(weights, t.gradients(x, x, *weights)):
            for index in [(0, 0, 5), (1, 3, 1), (0, 8, 11)]:
                old = w[index]
                w[index] = old + 1e-5
                high = loss()
                w[index] = old - 1e-5
                low = loss()
                w[index] = old
                self.assertAlmostEqual((high-low)/2e-5, grad[index], places=7)

    def test_group_penalty_does_not_favor_a_specific_order(self):
        w = np.random.default_rng(1).normal(size=(2, 12, 12))
        order = np.arange(12).reshape(3, 4)[[1, 2, 0]].ravel()
        np.testing.assert_allclose(t.group_gradient(w[:, :, order]), t.group_gradient(w)[:, :, order])
        np.testing.assert_array_equal(t.group_gradient(np.zeros_like(w)), np.zeros_like(w))

    def test_translation_recovers_slot_and_symbol_permutations(self):
        true = t.Translation(np.array([2, 0, 1]), t.RENAMES[[2, 12, 23]])
        train, test = t.split(42)
        fitted = t.align(t.STATES[train], true.apply(t.STATES[train]))
        np.testing.assert_array_equal(fitted.apply(t.STATES[test]), true.apply(t.STATES[test]))
        for names in fitted.rename:
            self.assertEqual(sorted(names), [0, 1, 2, 3])

    def test_unseen_teacher_messages_cannot_affect_students(self):
        train, test = t.split(100)
        x = np.array([train])
        teacher = t.fit([23], x)[0]
        student = t.fit([123], x, [teacher], sparse=True)[0]
        teacher.send[test] = (teacher.send[test]+1) % 4
        teacher.read[:] = 0
        repeated = t.fit([123], x, [teacher], sparse=True)[0]
        np.testing.assert_array_equal(student.send, repeated.send)
        np.testing.assert_array_equal(student.read, repeated.read)

    def test_translation_never_uses_test_messages_as_anchors(self):
        rep, ids, test, gens, b, f, h, plain, pb = next(t.simulate([t.PILOT]))
        with patch.object(t, 'align', wraps=t.align) as align:
            t.evaluate(rep, ids, test, gens[-1], b, f, h, plain[-1], pb)
        self.assertEqual(len(align.call_args_list), 5)
        for call, n in zip(align.call_args_list[1:], t.ANCHORS):
            np.testing.assert_array_equal(call.args[0], gens[-1].send[ids[:n]])
            np.testing.assert_array_equal(call.args[1], b.send[ids[:n]])

    def test_batched_replay_and_message_audit(self):
        with open(t.ROOT / 'grammar.csv', newline='') as f:
            results = list(csv.DictReader(f))
        with open(t.ROOT / 'grammar_messages.csv', newline='') as f:
            examples = list(csv.DictReader(f))
        self.assertEqual(len(results), t.RUNS)
        self.assertEqual(len(examples), t.RUNS*16)
        for row in results:
            rep = int(row['rep'])
            batch = [r for r in examples if int(r['rep']) == rep]
            self.assertEqual({int(r['situation']) for r in batch}, set(t.split(rep)[1]))
            for field, metric in [('decoded', 'sparse'), ('foreign', 'foreign'),
                                  ('decoded_translation', 'translate_32')]:
                self.assertEqual(sum(r[field] == r['situation'] for r in batch)/16, float(row[metric]))
        for number in (0, 3):
            rep, ids, test, gens, b, f, h, plain, pb = next(t.simulate([t.PILOT+number]))
            actual = t.evaluate(rep, ids, test, gens[-1], b, f, h, plain[-1], pb)
            self.assertEqual({k: str(v) for k, v in actual.items()}, results[number])

    def test_viewer(self):
        original = t.pg.display.get_surface().get_size()
        keys = [t.pg.K_LEFT, t.pg.K_RIGHT, t.pg.K_m, t.pg.K_e, t.pg.K_g, t.pg.K_r, t.pg.K_ESCAPE]
        events = [t.pg.event.Event(t.pg.KEYDOWN, key=k) for k in keys]
        try:
            with patch.object(t.pg.event, 'wait', side_effect=events):
                t.demo()
        finally:
            t.pg.display.set_mode(original)
