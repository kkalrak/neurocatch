import csv
import unittest
from unittest.mock import patch

import interlock as t


class InterlockTests(unittest.TestCase):
    def world(self, mode='paired', press=1, share=1):
        return t.Grid(90000, [t.Policy(press, share, 0, 0)] * t.N, mode)

    def test_two_live_agents_and_affordable_press_required(self):
        w = self.world()
        for i, j in [(0, None), (None, 1)]:
            self.assertFalse(w.decide(i, j, [0]*t.N).produced)
        w.energy[0] = t.PRESS - 1
        self.assertFalse(w.decide(0, 1, [0]*t.N).produced)
        w.energy[0] = t.PRESS
        self.assertTrue(w.decide(0, 1, [0]*t.N).produced)

    def test_no_press_vs_solo_bypass(self):
        for mode, expected in [('paired', 0), ('solo', 4)]:
            w = self.world(mode, press=0, share=0)
            w.step()
            self.assertEqual(w.presses, 0)
            self.assertEqual(w.refills, expected)
            self.assertEqual(sum(w.energy), t.N*(t.START-t.UPKEEP)+expected*t.OUTPUT)
            for e in w.history[0]:
                self.assertEqual(w.trust[e.collector][e.operator], -1)
                self.assertEqual(w.trust[e.operator][e.collector], -int(mode == 'solo'))

    def test_split_and_keep_conserve_energy_and_change_private_trust(self):
        for mode, shared in [('split', True), ('keep', False)]:
            w = self.world(mode, share=int(not shared))
            w.step()
            self.assertEqual(w.refills, 4)
            for e in w.history[0]:
                i, j = e.operator, e.collector
                self.assertEqual(w.energy[i], 17 + 8*shared)
                self.assertEqual(w.energy[j], 35 - 8*shared)
                self.assertEqual(w.trust[j][i], 1)
                self.assertEqual(w.trust[i][j], 1 if shared else -1)
            self.assertEqual(w.helped, 4*shared)

    def test_roles_rotate_and_partner_choice_uses_only_private_scores(self):
        w = self.world()
        i, j = w.order[0], w.order[-1]
        w.population[i] = t.Policy(1, 1, 1, 1)
        w.trust[i][j] = 1
        priority = [0]*t.N
        noise = [[0]*t.N for _ in range(t.N)]
        self.assertEqual(next(w.pairs(priority, noise)), (i, j))
        w.mode = 'random_partner'
        self.assertNotEqual(next(w.pairs(priority, noise)), (i, j))
        for _ in range(2):
            w.step()
        for events in w.history:
            self.assertEqual(sorted(k for e in events for k in (e.operator, e.collector)),
                             list(range(t.N)))
        self.assertEqual({e.operator for e in w.history[0]}, {e.collector for e in w.history[1]})

    def test_private_scores_saturate_and_amnesia_has_none(self):
        for mode in ('amnesia', 'paired'):
            w = self.world(mode).finish()
            self.assertEqual(w.round, t.ROUNDS)
            self.assertEqual(w.energy, [t.CAPACITY]*t.N)
            self.assertEqual(w.spill, t.N*t.START + 4*t.ROUNDS*(t.OUTPUT-t.PRESS)
                             - t.N*t.ROUNDS*t.UPKEEP - t.N*t.CAPACITY)
            self.assertEqual(max(map(max, w.trust)), 0 if mode == 'amnesia' else 2)

    def test_extinction_is_final_and_unmatched_agents_do_not_generate_power(self):
        w = self.world()
        for i in w.order[::2]:
            w.energy[i] = 0
        w.finish()
        self.assertEqual((w.refills, w.round), (0, 5))
        w.step()
        self.assertEqual(w.round, 5)
        self.assertFalse(any(w.energy))
        self.assertEqual(sum(w.steps), 20)

    def test_response_can_favor_or_avoid_a_previous_defector(self):
        cooperative = t.Policy(.5, .5, 1, .5)
        contrary = t.Policy(.5, .5, -1, -.5)
        for operator in (True, False):
            self.assertEqual(cooperative.chance(operator, -1), 0)
            self.assertEqual(cooperative.chance(operator, 1), 1)
            self.assertEqual(contrary.chance(operator, -1), 1)
        self.assertEqual(cooperative.choice_gap(), .75)
        self.assertEqual(contrary.choice_gap(), -.75)

    def test_no_bonus_for_help_or_keeping(self):
        pop = t.founders(0)
        w = t.Grid(90000, pop, 'paired').finish()
        children = t.breed(pop, [w], 0, 0, False)
        w.helped = w.presses = w.returns = 1000
        w.trust = [[2]*t.N for _ in range(t.N)]
        self.assertEqual(children, t.breed(pop, [w], 0, 0, False))

    def test_matched_conditions_and_replay(self):
        with open(t.ROOT / 'interlock.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        train = {row['seed'] for row in rows if row['phase'] == 'train'}
        test = [row for row in rows if row['phase'] == 'test']
        seeds = {row['seed'] for row in test}
        self.assertEqual(len(train), t.RUNS*t.GENERATIONS*t.TRAIN)
        self.assertTrue(train.isdisjoint(seeds))
        self.assertEqual(len(seeds), t.RUNS*t.TEST)
        for mode in t.MODES:
            self.assertEqual({row['seed'] for row in test if row['mode'] == mode}, seeds)
        for rep in (0, t.PILOT):
            actual = [{k: str(v) for k, v in row.items()} for row in t.run(rep)]
            self.assertEqual(actual, [row for row in rows if row['rep'] == str(rep)])

    def test_viewer(self):
        old = t.pg.display.get_surface().get_size()
        keys = [t.pg.K_n, t.pg.K_t, t.pg.K_m, t.pg.K_RIGHT, t.pg.K_LEFT,
                t.pg.K_g, t.pg.K_r, t.pg.K_SPACE, t.pg.K_ESCAPE]
        events = [[t.pg.event.Event(t.pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(t.pg.event, 'get', side_effect=events), patch.object(t.g, 'clock'):
                t.demo()
        finally:
            t.pg.display.set_mode(old)
