"""Experiments 43–48. Play from pixels, score only in the external evaluator."""
import argparse
import csv
from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from apprentice import Brain, Memory
from playfield import Arcade, ROUNDS
from sense import ROOT, pg

TITLES = {43: 'Integrated play', 44: 'Find the controls', 45: 'Learn the scoring rule',
          46: 'Plan a sequence', 47: 'Persistent memory', 48: 'Transfer to Twin Dock'}
MODES = {43: ('learn', 'random'), 44: ('learn', 'locked'), 45: ('learn', 'align'),
         46: ('plan', 'pursuit', 'greedy', 'track', 'random'), 47: ('reload', 'live', 'fresh'),
         48: ('transfer', 'cold', 'guard', 'motion', 'rules', 'mirrored')}
LENGTHS = {43: 32, 44: 16, 45: 32, 46: 24, 47: 16, 48: 48}
RUNS = 32
MEMORY = ROOT/'play_memory.json'


def games(phase):
    if phase == 48:
        return ('dock', 'drift')
    return ('catch', 'ring') if phase in (45, 46, 47) else ('catch',)


def play(game, brain, count, capture=False, save_path=None):
    records, frames = [], []
    hits = 0
    for index in range(count):
        known = correct = 0
        commands = []
        previous = game.deliveries
        for tick in range(ROUNDS):
            image = game.frame()
            key = brain.act(image)
            commands.append(str(key))
            motor = brain.motor
            # Ground truth is used only for scoring. No field is sent to Brain.
            layout = (tuple(game.keys), (0, 0, 0) if game.paired else tuple(game.keys))
            known += motor.owner == game.owner
            correct += motor.owner == game.owner and motor.layout == layout
            if capture:
                frames.append(snapshot(image, brain, index, tick, hits, game.deliveries, None))
            game.step(key)
        expected = brain.expected
        size = brain.size
        image = game.frame()
        lamp = brain.finish(image)
        if lamp != game.won():
            raise ValueError('HUD disagrees with referee')
        hits += lamp
        learned = brain.memory.best_gap(size)
        records.append(dict(round=index+1, keys=''.join(commands), win=lamp,
                            pair=int(game.deliveries > previous), owner_frames=known, motor_frames=correct,
                            predicted='' if expected is None else expected, landing=int(game.target()),
                            exact=int(expected == game.target()), gap='' if learned is None else learned,
                            gap_correct=int(learned == int(game.ring ^ game.invert)),
                            resets=brain.motor.resets, experience=brain.memory.rounds))
        if capture:
            frames.append(snapshot(image, brain, index, ROUNDS, hits, game.deliveries, lamp))
        if save_path is not None:
            brain.memory.save(save_path)
        if index+1 < count:
            game.start()
    return records, frames


def train(seed):
    memory = Memory()
    for j, name in enumerate(('catch', 'ring')):
        source = 700000+seed*2+j
        play(Arcade(source, name), Brain(source, memory), 64)
    return memory


def prepare(source, mode):
    if mode in ('fresh', 'cold'):
        return Memory()
    memory = deepcopy(source)
    if mode == 'motion':
        memory.gaps.clear()
    if mode == 'rules':
        memory.landings.clear()
    if mode == 'mirrored':
        for counts in memory.landings.values():
            counts.reverse()
    return memory


def episode(phase, seed, name, mode, source=None, capture=False):
    if mode not in MODES[phase] or name not in games(phase):
        raise ValueError('Unsupported experiment condition')
    if phase < 46:
        source = None
    elif source is None:
        source = train(seed)
    if mode == 'reload':
        with TemporaryDirectory(prefix='nc47-') as folder:
            file = Path(folder)/'memory.json'
            source.save(file)
            source = Memory.load(file)
    memory = prepare(source or Memory(), mode)
    case = phase*10000+seed*2+int(name == 'ring')
    game = Arcade(case, name, change=8 if phase == 44 else None,
                  invert=phase == 45 and bool(seed % 2))
    brain = Brain(case, memory, mode, update=phase != 46)
    rows, frames = play(game, brain, LENGTHS[phase], capture)
    key = dict(phase=phase, seed=seed, game=name, mode=mode)
    return [dict(**key, **row) for row in rows], frames


def measure(phase, rows):
    if phase == 44:
        return sum(r['motor_frames'] for r in rows[8:])/(8*ROUNDS)
    if phase == 48:
        return sum(r['pair'] for r in rows[:16])/8
    return sum(r['win'] for r in rows)/len(rows)


def summarize(phase, records):
    summary, pairs = [], []
    rng = np.random.default_rng(phase*100)
    for name in games(phase):
        by_mode = {}
        for mode in MODES[phase]:
            runs = {}
            for r in records:
                if r['game'] == name and r['mode'] == mode:
                    runs.setdefault(r['seed'], []).append(r)
            rows = [r for seed in sorted(runs) for r in runs[seed]]
            by_mode[mode] = np.array([measure(phase, runs[k]) for k in sorted(runs)])
            metric = {44: 'post_flip_controls', 48: 'first_8_pairs'}.get(phase, 'wins')
            summary.append(dict(phase=phase, game=name, mode=mode, metric=metric,
                                percent=round(float(by_mode[mode].mean()*100), 5),
                                wins=sum(r['win'] for r in rows), rounds=len(rows),
                                first8=sum(r['win'] for run in runs.values() for r in run[:8]),
                                last8=sum(r['win'] for run in runs.values() for r in run[-8:]),
                                gap_final=sum(run[-1]['gap_correct'] for run in runs.values()),
                                controls=sum(r['motor_frames'] for r in rows),
                                exact=sum(r['exact'] for r in rows),
                                pairs=sum(r['pair'] for r in rows),
                                early_pairs=sum(r['pair'] for run in runs.values() for r in run[:16]),
                                late_pairs=sum(r['pair'] for run in runs.values() for r in run[-16:])))
        n = len(runs)
        draws = rng.integers(n, size=(10000, n))
        first = MODES[phase][0]
        for mode in MODES[phase][1:]:
            diff = 100*(by_mode[first]-by_mode[mode])
            lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            pairs.append(dict(phase=phase, game=name, left=first, right=mode, metric=metric,
                              difference_pp=round(diff.mean(), 5), low95=round(lo, 5),
                              high95=round(hi, 5)))
    return summary, pairs


def benchmark(phases):
    bank = {}
    for phase in phases:
        records = []
        for seed in range(RUNS):
            if phase >= 46 and seed not in bank:
                bank[seed] = train(seed)
            for name in games(phase):
                for mode in MODES[phase]:
                    records.extend(episode(phase, seed, name, mode, bank.get(seed))[0])
        summary, pairs = summarize(phase, records)
        for suffix, rows in [('', records), ('_summary', summary), ('_pairs', pairs)]:
            with (ROOT/f'play{phase}{suffix}.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
        print(phase, [(r['game'], r['mode'], r['percent']) for r in summary], flush=True)


SIZE = (1140, 754)
BG, CARD, INK = (15, 22, 37), (26, 38, 59), (233, 242, 255)
MINT, GOLD, BLUE, MUTED, PINK = (81, 232, 183), (255, 195, 87), (108, 176, 255), (157, 179, 207), (255, 110, 125)


@dataclass
class Frame:
    image: object
    index: int
    tick: int
    wins: int
    pairs: int
    lamp: int | None
    owner: int | None
    layout: tuple | None
    resets: int
    expected: int | None
    goal: int | None
    actions: tuple
    gap: int | None
    experience: int
    learned: int


def snapshot(image, brain, index, tick, wins, pairs, lamp):
    return Frame(image, index, tick, wins, pairs, lamp, brain.motor.owner,
                 brain.motor.layout, brain.motor.resets, brain.expected, brain.goal,
                 brain.actions or ((brain.key,) if brain.key is not None else ()),
                 brain.memory.best_gap(brain.size), brain.memory.rounds, len(brain.memory.landings))


def practice(count, path=MEMORY, capture=False):
    """Keep user training separate from the reproducible experiments."""
    memory = Memory.load(path) if path.exists() else Memory()
    rows, frames = [], []
    for index in range(count):
        seed = 800000+memory.rounds
        name = 'ring' if (memory.rounds//16) % 2 else 'catch'
        if index == 0 or memory.rounds % 16 == 0:
            agent = Brain(seed, memory)
            game = Arcade(seed, name)
        else:
            game.start()
        result, clip = play(game, agent, 1, capture, save_path=path)
        for frame in clip:
            frame.index = index
            frame.wins += sum(r['win'] for r in rows)
        rows.extend(result)
        frames.extend(clip)
    return rows, frames


def panel(screen, frames, pos, phase, seed, name, mode, paused):
    from apprentice import read
    frame = frames[pos]
    v = read(frame.image)
    screen.fill(BG)

    def label(x, y, text, color=INK, size=22, center=False):
        glyph = pg.font.Font(None, size).render(str(text), True, color)
        screen.blit(glyph, glyph.get_rect(center=(x, y)) if center else (x, y))

    def box(x, y, w, h, color=CARD, radius=12):
        pg.draw.rect(screen, color, (x, y, w, h), border_radius=radius)

    label(26, 19, f'NEUROCATCH    /    {phase}', MINT, 21)
    label(26, 46, TITLES[phase], INK, 33)
    total = len(frames)//(ROUNDS+1)
    for x, title, value in [(425, 'GAME', name.title()), (580, 'MODE', mode.title()),
                            (765, 'SESSION', f'{seed+1:02d}' if mode != 'practice' else 'Saved'),
                            (954, 'ROUND', f'{frame.index+1:02d} / {total}')]:
        label(x, 19, title, MUTED, 18)
        label(x, 46, value, INK, 27)
    box(24, 98, 528, 552)
    label(48, 115, 'PIXEL VIEW', MUTED, 18)
    label(210, 115, 'Predicted lane', GOLD, 18)
    label(405, 115, 'My paddle', MINT, 18)
    board = pg.transform.scale(frame.image, (480, 480))
    vertical = v.vertical
    def xy(a, b):
        return (b, a) if vertical else (a, b)
    for j in range(10):
        z = 24+48*j
        pg.draw.line(board, (34, 48, 71), xy(z, 0), xy(z, 479))
    for j in range(9):
        x = 48+48*j
        if frame.expected == j:
            for b in range(36, 329, 16):
                pg.draw.circle(board, GOLD, xy(x, b), 2)
        if frame.goal == j and frame.owner is not None:
            pg.draw.circle(board, BLUE, xy(x, 363+45*frame.owner), 21, 2)
    if frame.owner is not None:
        center = xy(48+48*v.lanes[frame.owner], 363+45*frame.owner)
        rect = pg.Rect(0, 0, 30 if vertical else 48, 48 if vertical else 30)
        rect.center = center
        pg.draw.rect(board, MINT, rect, 3, border_radius=8)
    screen.blit(board, (48, 146))
    box(569, 98, 547, 159)
    label(593, 121, 'CONTROL DISCOVERY', MUTED, 18)
    owner = 'Probing' if frame.owner is None else f'Paddle {frame.owner+1}'
    label(593, 151, owner, MINT, 30)
    label(593, 203, f'Resets    {frame.resets}', MUTED, 21)
    for j in range(3):
        x = 812+94*j
        label(x, 122, f'KEY {j}', BLUE, 19)
        for p in range(2):
            step = frame.layout[p][j] if frame.layout else None
            words = ('Up', 'Stay', 'Down') if vertical else ('Left', 'Stay', 'Right')
            label(x, 159+39*p, words[step+1] if step is not None else '?', INK, 22)
    label(748, 159, 'Odd', MUTED, 18)
    label(748, 198, 'Even', MUTED, 18)
    box(569, 271, 547, 181)
    for x, title, value, tint in [
            (593, 'LANDING', frame.expected, GOLD), (774, 'TARGET LANE', frame.goal, BLUE),
            (966, 'BEST GAP', frame.gap, MINT)]:
        label(x, 292, title, MUTED, 18)
        label(x, 320, '?' if value is None else value, tint, 29)
    label(593, 368, 'KEY PLAN', MUTED, 18)
    for j in range(ROUNDS):
        x = 593+j*42
        box(x, 395, 34, 33, (37, 85, 88) if j == 0 and frame.actions else BG, 6)
        if j < len(frame.actions):
            label(x+17, 412, frame.actions[j], MINT if j == 0 else INK, 23, True)
    box(569, 466, 547, 184)
    complete = frame.index+int(frame.lamp is not None)
    for x, title, value in [(593, 'MEMORY', f'{frame.experience} trials'),
                            (774, 'TRAJECTORIES', frame.learned), (966, 'WINS', f'{frame.wins} / {complete}')]:
        label(x, 487, title, MUTED, 18)
        label(x, 516, value, INK, 25)
    result = 'Success' if frame.lamp else 'Miss'
    if frame.lamp is None:
        result = 'Hidden' if v.token is None else 'Visible'
    label(593, 562, f'Tick    {frame.tick} / 12', MUTED, 20)
    label(774, 562, result, PINK if frame.lamp == 0 else MINT, 21)
    if phase == 48:
        label(966, 562, f'Pairs   {frame.pairs} / {complete//2}', GOLD, 20)
    else:
        label(966, 562, 'Paused' if paused else 'Playing', INK, 20)
    for i in range(total):
        end = (i+1)*(ROUNDS+1)-1
        color = (MINT if frames[end].lamp else PINK) if end <= pos else BG
        x = 593+int(i*500/total)
        box(x, 603, max(3, int(500/total)-3), 17, color, 3)
        if i == frame.index:
            pg.draw.line(screen, GOLD, (x, 625), (x+int(500/total)-4, 625), 2)
    label(26, 670, '1 - 6   Experiment     M   Method     G   Game     S   Session     D   Demo     Left / Right   Round     B / N   Tick', INK, 21)
    label(26, 707, 'SPACE   Play / pause     R   Replay     E   End     P   Train and save 16 rounds     ESC   Close', MUTED, 20)


def demo(phase):
    screen = pg.display.set_mode(SIZE)
    pg.display.set_caption('NeuroCatch  /  Learning to play')
    seed, mode, name = 0, MODES[phase][0], games(phase)[0]
    frames = episode(phase, seed, name, mode, capture=True)[1]
    pos, paused, last = 0, False, pg.time.get_ticks()
    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return
            if event.type != pg.KEYDOWN:
                continue
            k = event.key
            if k == pg.K_ESCAPE:
                return
            if k == pg.K_SPACE:
                paused = not paused
            if k == pg.K_r:
                pos, paused = 0, False
            if k == pg.K_e:
                pos, paused = len(frames)-1, True
            if k in (pg.K_b, pg.K_n, pg.K_LEFT, pg.K_RIGHT):
                step = ROUNDS+1 if k in (pg.K_LEFT, pg.K_RIGHT) else 1
                pos = max(0, min(len(frames)-1, pos+(-step if k in (pg.K_b, pg.K_LEFT) else step)))
                paused = True
            if k == pg.K_p:
                phase, seed, mode = 47, 0, 'practice'
                frames = practice(16, capture=True)[1]
                name = 'session'
                pos, paused = 0, False
            if pg.K_1 <= k <= pg.K_6 or k in (pg.K_m, pg.K_g, pg.K_s, pg.K_d):
                if pg.K_1 <= k <= pg.K_6:
                    phase = 43+k-pg.K_1
                    mode, name, pos, paused = MODES[phase][0], games(phase)[0], 0, False
                if mode == 'practice':
                    mode, name = MODES[phase][0], games(phase)[0]
                if k == pg.K_m:
                    mode = MODES[phase][(MODES[phase].index(mode)+1) % len(MODES[phase])]
                if k == pg.K_g:
                    name = games(phase)[(games(phase).index(name)+1) % len(games(phase))]
                if k == pg.K_s:
                    seed = (seed+1) % RUNS
                if k == pg.K_d:
                    seed, mode = 0, MODES[phase][0]
                    name = 'ring' if phase == 45 else games(phase)[0]
                    pos, paused = (8 if phase == 44 else 6)*(ROUNDS+1)+3, True
                frames = episode(phase, seed, name, mode, capture=True)[1]
            last = pg.time.get_ticks()
        now = pg.time.get_ticks()
        if not paused and now-last >= (450 if frames[pos].lamp is not None else 120):
            pos = min(len(frames)-1, pos+1)
            paused = pos == len(frames)-1
            last = now
        panel(screen, frames, pos, phase, seed, name, mode, paused)
        pg.display.flip()
        pg.time.wait(32)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', type=int, choices=TITLES)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--watch', action='store_true')
    group.add_argument('--practice', type=int, metavar='ROUNDS')
    args = parser.parse_args()
    if args.watch:
        demo(args.phase or 43)
    elif args.practice is not None:
        if args.practice < 1:
            parser.error('Practice requires a positive round count')
        rows, _ = practice(args.practice)
        print('Saved trials', rows[-1]['experience'], 'in', MEMORY)
    else:
        benchmark([args.phase] if args.phase else TITLES)
    pg.quit()
