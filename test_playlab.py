import csv
import json
import tempfile
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest.mock import patch

import apprentice as a
import playlab as t
from playfield import Arcade, ROUNDS, bounce


class PlayLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = t.train(0)

    def test_original_bounce_and_reflections(self):
        for lane, direction in product(range(9), (-1, 1)):
            x = lane
            dx = direction
            for time in range(4):
                self.assertEqual(bounce(lane, direction, 4*time), x)
                if not 0 <= x+dx <= 8:
                    dx *= -1
                x += dx

    def test_pixels_on_both_axes(self):
        for name in ('catch', 'ring', 'dock', 'drift'):
            game = Arcade(22, name)
            for i in range(4):
                for tick in range(ROUNDS+1):
                    frame = game.frame()
                    raw = t.pg.image.tobytes(frame, 'RGB')
                    view = a.read(frame)
                    self.assertEqual(raw, t.pg.image.tobytes(frame, 'RGB'))
                    self.assertEqual(view.lanes, tuple(game.lanes))
                    self.assertEqual(view.vertical, game.paired)
                    if 4 < tick < ROUNDS:
                        self.assertIsNone(view.token)
                    else:
                        self.assertEqual(view.token, game.target())
                        self.assertEqual(view.size, 'large' if game.ring else 'small')
                    if tick < ROUNDS:
                        self.assertIsNone(view.lamp)
                        game.step(tick % 3)
                    else:
                        self.assertEqual(view.lamp, int(game.won()))
                game.start()

    def test_action_replay_requires_only_rendered_pixels(self):
        game = Arcade(17, 'dock')
        brain = a.Brain(31)
        frames = []
        for _ in range(4):
            for tick in range(ROUNDS):
                screen = game.frame()
                key = brain.act(screen)
                game.step(key)
                frames.append((screen, key))
            screen = game.frame()
            frames.append((screen, brain.finish(screen)))
            game.start()
        replay = a.Brain(31)
        for i, (screen, value) in enumerate(frames):
            fn = replay.finish if i % 13 == 12 else replay.act
            self.assertEqual(fn(screen), value)
        self.assertEqual(replay.memory, brain.memory)

    def test_prereveal_indistinguishability(self):
        games = [Arcade(7, name) for name in ('dock', 'drift')]
        for tick in range(ROUNDS):
            self.assertEqual(*[t.pg.image.tobytes(g.frame(), 'RGB') for g in games])
            for game in games:
                game.step(tick % 3)

    def test_motor_identification_without_labels(self):
        for game in ('catch', 'dock'):
            for seed in range(5):
                sim = Arcade(seed, game)
                brain = a.Brain(seed)
                t.play(sim, brain, 6)
                self.assertEqual(brain.motor.owner, sim.owner)
                self.assertEqual(brain.motor.layout[0], tuple(sim.keys))
                self.assertEqual(brain.motor.layout[1], (0, 0, 0) if sim.paired else tuple(sim.keys))

    def test_remapping(self):
        first, _ = t.episode(44, 0, 'catch', 'learn')
        locked, _ = t.episode(44, 0, 'catch', 'locked')
        self.assertEqual([r['keys'] for r in first[:8]], [r['keys'] for r in locked[:8]])
        self.assertGreater(first[-1]['resets'], 0)
        self.assertEqual(first[-1]['motor_frames'], ROUNDS)
        self.assertEqual(locked[-1]['motor_frames'], 0)

    def test_hidden_reward_swap(self):
        for name in ('catch', 'ring'):
            for seed in (0, 1):
                rows, _ = t.episode(45, seed, name, 'learn')
                self.assertEqual(rows[-1]['gap'], int((name == 'ring') ^ bool(seed)))

    def test_planner_matches_exhaustive_search(self):
        layouts = [((-1, 1, 0), (0, 0, 0)), ((1, 0, -1), (1, 0, -1))]
        values = [.2, .95, .15, .4, .18, .5, .2, .1, .2]
        for layout, start, target in product(layouts, (0, 4, 8), (1, 6)):
            def rank(keys):
                x, cost = start, 0
                for i, key in enumerate(keys, 1):
                    dx = layout[i % 2][key]
                    cost += (i+1)*abs(dx)
                    x = a.move(x, dx)
                return -values[abs(x-target)], abs(abs(x-target)-1), cost, keys, x
            best = min(rank(keys) for keys in product(range(3), repeat=5))
            self.assertEqual(a.plan(start, target, values, layout, 1, 5), best[3:])

    def test_frozen_model_and_fresh_motor(self):
        mem = deepcopy(self.source)
        agent = a.Brain(0, mem, update=False)
        self.assertIsNone(agent.motor.owner)
        t.play(Arcade(12), agent, 16)
        self.assertEqual(mem, self.source)
        self.assertIsNotNone(agent.motor.owner)

    def test_practice_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'play_memory.json'
            t.practice(16, path)
            one = a.Memory.load(path)
            self.assertIn('small', one.gaps)
            rows, _ = t.practice(16, path)
            two = a.Memory.load(path)
            self.assertEqual(two.rounds, 32)
            self.assertEqual(rows[0]['experience'], 17)
            self.assertIn('large', two.gaps)
            self.assertTrue(set(one.landings) <= set(two.landings))
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])
            self.assertNotIn('owner', json.loads(path.read_text()))

    def test_bad_version_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'play_memory.json'
            path.write_text('{"version": 100}')
            with self.assertRaises(ValueError):
                t.practice(1, path)
            self.assertEqual(path.read_text(), '{"version": 100}')

    def test_reload_matches_uninterrupted(self):
        for game in t.games(47):
            live, _ = t.episode(47, 0, game, 'live', self.source)
            read, _ = t.episode(47, 0, game, 'reload', self.source)
            self.assertEqual(live, [dict(r, mode='live') for r in read])

    def test_transfer_isolated_by_component(self):
        motion = t.prepare(self.source, 'motion')
        rules = t.prepare(self.source, 'rules')
        self.assertFalse(motion.gaps or rules.landings)
        self.assertEqual(motion.landings, self.source.landings)
        self.assertEqual(rules.gaps, self.source.gaps)
        mirrored = t.prepare(self.source, 'mirrored')
        for k in mirrored.landings:
            self.assertEqual(mirrored.landings[k], self.source.landings[k][::-1])

    def test_guard_invalidates_only_bad_prediction(self):
        game = Arcade(0, 'drift')
        memory = deepcopy(self.source)
        brain = a.Brain(0, memory, 'guard')
        for _ in range(ROUNDS):
            game.step(brain.act(game.frame()))
        code = brain.code
        brain.finish(game.frame())
        self.assertEqual(memory.forecast(code), int(game.target()))
        for k in self.source.landings:
            if k != code:
                self.assertEqual(memory.landings[k], self.source.landings[k])

    def test_joint_dock_score(self):
        for game in t.games(48):
            rows, _ = t.episode(48, 1, game, 'guard', self.source)
            for i in range(0, len(rows), 2):
                self.assertFalse(rows[i]['pair'])
                self.assertEqual(rows[i+1]['pair'], rows[i]['win']*rows[i+1]['win'])

    def test_benchmarks_and_aggregates(self):
        for phase in t.TITLES:
            with (t.ROOT/f'play{phase}.csv').open(newline='') as file:
                data = list(csv.DictReader(file))
            self.assertEqual(len(data), t.RUNS*len(t.games(phase))*len(t.MODES[phase])*t.LENGTHS[phase])
            batch, _ = t.episode(phase, 0, t.games(phase)[0], t.MODES[phase][0], self.source)
            self.assertEqual(data[:len(batch)], [{k: str(v) for k, v in row.items()} for row in batch])
            for row in data:
                for k in ('seed', 'win', 'pair', 'gap_correct', 'exact', 'motor_frames'):
                    row[k] = int(row[k])
            for suffix, rows in zip(('summary', 'pairs'), t.summarize(phase, data)):
                with (t.ROOT/f'play{phase}_{suffix}.csv').open(newline='') as file:
                    self.assertEqual(list(csv.DictReader(file)),
                                     [{k: str(v) for k, v in row.items()} for row in rows])

    def test_viewer(self):
        pg = t.pg
        old = pg.display.get_surface().get_size()
        keys = [pg.K_1, pg.K_2, pg.K_3, pg.K_4, pg.K_5, pg.K_6, pg.K_d, pg.K_n, pg.K_b,
                pg.K_LEFT, pg.K_RIGHT, pg.K_e, pg.K_m, pg.K_g, pg.K_s, pg.K_r, pg.K_SPACE, pg.K_ESCAPE]
        try:
            events = [[pg.event.Event(pg.KEYDOWN, key=k)] for k in keys]
            with patch.object(pg.event, 'get', side_effect=events), patch.object(pg.time, 'wait'), \
                    patch.object(t, 'train', return_value=self.source):
                t.demo(43)
        finally:
            pg.display.set_mode(old)


if __name__ == '__main__':
    unittest.main()
