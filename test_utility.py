import csv
import unittest
from unittest.mock import patch

import utility as t
from utility import f, m


class UtilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = m.policy_weights(m.load_models(), 'learned')

    def test_disjoint_maps_and_shift_schedule(self):
        reps = set()
        for scenario in t.SCENARIOS:
            for stream in range(t.STREAMS):
                initial = t.SIDES[stream % 2]
                for i in range(t.LENGTH):
                    rep, zone = t.environment(scenario, stream, i)
                    self.assertNotIn(rep, reps)
                    self.assertGreaterEqual(rep, 5000)
                    reps.add(rep)
                    if scenario == 'uniform':
                        self.assertEqual(zone, 0)
                    elif scenario == 'shift' and t.BLOCK <= i < 2*t.BLOCK:
                        self.assertEqual(zone, -initial)
                    else:
                        self.assertEqual(zone, initial)

    def test_focused_requests(self):
        for side in (-1, 0, 1):
            pairs = t.requests(5001, side)
            self.assertEqual(len(set(pairs)), t.TASKS)
            self.assertTrue(all(a != b and f.HOME not in (a, b) for a, b in pairs))
            if side:
                self.assertGreaterEqual(sum(t.ROOM[a] == t.ROOM[b] == side
                                            for a, b in pairs), t.TASKS-2)

    def test_zones_by_midpoint(self):
        self.assertEqual(t.ZONE[f.edge(f.HOME, f.HOME-f.W)], 0)
        self.assertEqual(t.ZONE[f.edge(f.HOME, f.HOME-1)], -1)
        self.assertEqual(t.ZONE[f.edge(f.HOME, f.HOME+1)], 1)
        self.assertFalse(t.WINGS[-1] & t.WINGS[1])
        self.assertEqual(len(t.WINGS[-1]), len(t.WINGS[1]))

    def test_no_bonus_reproduces_experiment_39(self):
        for rep in (5000, 5001, 6000):
            maze = f.generate(rep)
            base = m.explore(rep, maze, 'learned', self.weights)
            agent = t.explore(rep, maze, self.weights, (0., 0.))
            self.assertEqual(agent.events, base.events)
            self.assertEqual(len(agent.events), f.STEPS)

    def test_current_requests_cannot_change_exploration(self):
        original = t.requests
        with patch.object(t, 'requests', side_effect=lambda rep, z: original(rep, -z)):
            altered, tasks = t.run('shift', 0, self.weights, length=1)
        rows, other = t.run('shift', 0, self.weights, length=1)
        self.assertNotEqual(tasks, other)
        for a, b in zip(altered, rows):
            for k in ('tested_w', 'tested_e', 'tested', 'bonus_w', 'bonus_e'):
                self.assertEqual(a[k], b[k])
        self.assertNotEqual(altered[3]['next_w'], rows[3]['next_w'])

    def test_hidden_feedback_and_order(self):
        original_explore, original_requests = t.explore, t.requests
        log = []

        def explore(*args):
            log.append('explore')
            return original_explore(*args)

        def requests(*args):
            log.append('requests')
            return original_requests(*args)

        with patch.object(t, 'explore', side_effect=explore), patch.object(t, 'requests', side_effect=requests):
            t.run('shift', 1, self.weights, length=2)
        self.assertEqual(log, (['explore']*len(t.MODES)+['requests'])*2)

    def test_resets_and_shared_budgets(self):
        rows, tasks = t.run('steady', 1, self.weights, length=3)
        for mode in t.MODES:
            h = [r for r in rows if r['mode'] == mode]
            for key in ('w', 'e'):
                self.assertEqual(h[0]['bonus_'+key], 0.)
                self.assertEqual([r['next_'+key] for r in h[:-1]], [r['bonus_'+key] for r in h[1:]])
            def cases(name):
                return [(r['first'], r['second'], r['budget']) for r in tasks if r['mode'] == name]
            self.assertEqual(cases(mode), cases('fixed'))
        self.assertEqual(t.run('steady', 1, self.weights, length=3)[0], rows)

    def test_masked_replay_and_signed_gains(self):
        maze = f.generate(5000)
        agent = t.explore(5000, maze, self.weights, (.5, 0.))
        mem = agent.opened, agent.blocked
        before = tuple(s.copy() for s in mem)
        with patch.object(f, 'solve', side_effect=[(False, []), (True, []), (False, [])]) as solve:
            wins, gains, _ = t.evaluate(maze, mem, [((4, 5), 10)], True)
        self.assertEqual((wins, gains), (0, (-1., 0.)))
        self.assertEqual(solve.call_count, 3)
        for call, z in zip(solve.call_args_list[1:], t.SIDES):
            self.assertEqual(call.args[1], tuple(s-t.WINGS[z] for s in before))
            self.assertEqual(call.args[2:], ((4, 5), 10))
        self.assertEqual(mem, before)

    def test_no_extra_runs_for_lightweight_controls(self):
        with patch.object(f, 'solve', wraps=f.solve) as solve:
            _, tasks = t.run('shift', 0, self.weights, length=1, modes=('fixed', 'demand'))
        self.assertEqual(solve.call_count, len(tasks))
        self.assertTrue(all(r['omit_w'] == r['omit_e'] == '' for r in tasks))

    def test_rate_and_controls(self):
        states = {mode: t.State(mode) for mode in t.MODES}
        for s in states.values():
            s.update([(0, 1)], (1., -.25))
        self.assertEqual(states['recent'].bonuses(), (1., 0.))
        self.assertEqual(states['reverse'].bonuses(), (0., 1.))
        self.assertEqual(states['fixed'].bonuses(), (0., 0.))
        self.assertEqual(states['combined'].bonuses(), (t.RATE, 0.))
        self.assertEqual(states['demand'].bonuses(), (t.RATE, 0.))
        for s in states.values():
            s.update([(5, 6)], (0., .5))
        self.assertEqual(states['lifetime'].values, (.5, .125))
        self.assertAlmostEqual(states['recent'].values[0], t.RATE*(1-t.RATE))
        self.assertEqual(states['combined'].bonuses()[0], 0.)
        self.assertGreater(states['combined'].bonuses()[1], 0.)

    def test_demo_changes_direction(self):
        frames = t.replay('shift', 2, 'recent', self.weights)
        row, _ = frames[7]
        self.assertEqual((row['success'], row['gain_w'], row['gain_e']), (6, 0., .25))
        self.assertGreater(row['bonus_w'], row['bonus_e'])
        self.assertLess(row['next_w'], row['next_e'])
        for r, a in frames:
            self.assertEqual(len(a.opened | a.blocked), r['tested'])
            self.assertEqual(len(a.events), f.STEPS)

    def test_published_records_and_summaries(self):
        rows, tasks = t.run('shift', 0, self.weights, length=2)
        for suffix, batch in [('', rows), ('_tasks', tasks)]:
            with (t.ROOT/('utility'+suffix+'.csv')).open(newline='') as file:
                reader = csv.DictReader(file)
                for row in batch:
                    self.assertEqual(next(reader), {k: str(v) for k, v in row.items()})
        with (t.ROOT/'utility.csv').open(newline='') as file:
            records = list(csv.DictReader(file))
        self.assertEqual(len(records), t.STREAMS*t.LENGTH*len(t.SCENARIOS)*len(t.MODES))
        for r in records:
            for k in ('stream', 'time', 'zone', 'tested', 'success'):
                r[k] = int(r[k])
            for k in ('bonus_w', 'bonus_e'):
                r[k] = float(r[k])
        for suffix, results in [('_pairs', t.comparisons(records)), ('_progress', t.progress(records))]:
            with (t.ROOT/('utility'+suffix+'.csv')).open(newline='') as file:
                self.assertEqual(list(csv.DictReader(file)), [
                    {k: str(v) for k, v in row.items()} for row in results])

    def test_viewer_controls(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_d, pg.K_n, pg.K_b, pg.K_e, pg.K_t, pg.K_g, pg.K_r,
                pg.K_SPACE]+[pg.K_m]*len(t.MODES)+[pg.K_ESCAPE]
        events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
        try:
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'):
                t.demo()
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
