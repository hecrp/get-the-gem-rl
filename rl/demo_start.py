"""Start PPO episodes from states along the planner's winning demonstrations.

PPO on v2 maps never learned the layouts where the door is away from the spawn
or up a ledge: the reward for delivering the gem there is too far away to be
found by exploration. Starting some training episodes part-way through a
demonstration (Nair et al. 2018; Salimans & Chen 2018; Go-Explore's
robustification phase) puts the agent where those skills are needed, with the
reward within reach. The policy is still trained only by PPO on its own reward;
the planner never labels actions.

A demonstration is the list of decisions (one button per ``frame_skip`` frames)
with which the fair planner won a map, played through ``GemEnv``. Replaying the
prefix through the full wrapper stack rebuilds every history channel (explored
map, breadcrumbs, landmarks, odometry); only the GRU memory starts empty.

    python -m rl.demo_start collect --config runs/x/config.json --preset v2_huge \
        --start-seed 80000000 --count 1000 --workers 12 --out runs/x/demos
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np


def _level(preset, seed):
    from pcg import ALL_PRESETS, LevelDistribution
    return LevelDistribution(ALL_PRESETS[preset], seed).get(0)


def collect_one(job):
    """The planner plays one map through GemEnv; returns its decisions."""
    from rl.oracle_dagger import Teacher
    from rl.ppo import make_vec_env
    config, preset, seed, out = job
    path = Path(out) / f'{preset}_{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    start = time.time()
    level = _level(preset, seed)
    vec = make_vec_env([level], 1, argparse.Namespace(**config))
    env = vec.envs[0]
    env.reset(seed=seed, options={'level': level})
    game = env.unwrapped.game
    teacher = Teacher(game, env.unwrapped.frame_skip)
    actions, gem_index, misses = [], None, 0
    while not game.is_done:
        a = teacher.label()
        if a is None:
            misses += 1
            if misses > 8:
                break
            a = 0
        _, _, term, trunc, _ = env.step(int(a))
        teacher.advance(int(a))
        actions.append(int(a))
        if gem_index is None and game.has_gem:
            gem_index = len(actions)
        if term or trunc:
            break
    row = dict(preset=preset, seed=seed, reset_seed=seed, outcome=game.end_reason or 'stuck',
               actions=actions, gem_index=gem_index, seconds=round(time.time() - start, 1))
    vec.close()
    path.write_text(json.dumps(row))
    return row


def collect(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(a.config).read_text())
    jobs = [(config, a.preset, s, str(out)) for s in range(a.start_seed, a.start_seed + a.count)]
    won = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, row in enumerate(pool.map(collect_one, jobs)):
            won += row['outcome'] == 'won'
            if i % 20 == 0:
                print(f'{i + 1}/{len(jobs)} demos, {won} won', flush=True)
    print(f'done: {won}/{len(jobs)} winning demos', flush=True)


def load_demos(folder):
    demos = []
    for f in sorted(Path(folder).glob('*.json')):
        d = json.loads(f.read_text())
        if d.get('outcome') == 'won' and d.get('actions'):
            demos.append(d)
    if not demos:
        raise ValueError(f'no winning demonstrations in {folder}')
    return demos


class DemoStart(gym.Wrapper):
    """With probability ``prob`` a reset replays a random prefix of a demonstration.

    The cut is uniform over the demonstration's decisions (never the final
    one), so every phase of the map is a start state. Rewards of the prefix
    are dropped; the episode continues on the map's normal clock.
    """

    def __init__(self, env, demos, prob, seed=0):
        super().__init__(env)
        self.demos, self.prob = demos, prob
        self.rng = np.random.default_rng(seed)
        self.levels = {}
        self.started = self.demo_resets = 0

    def reset(self, *, seed=None, options=None):
        if seed is None:
            # A demo start reseeds the inner env, so keep normal resets drawing fresh levels.
            seed = int(self.rng.integers(2 ** 31))
        if options and 'level' in options or self.rng.random() >= self.prob:
            return self.env.reset(seed=seed, options=options)
        demo = self.demos[int(self.rng.integers(len(self.demos)))]
        key = (demo['preset'], demo['seed'])
        if key not in self.levels:
            self.levels[key] = _level(*key)
        cut = int(self.rng.integers(len(demo['actions'])))
        obs, info = self.env.reset(seed=demo['reset_seed'], options={'level': self.levels[key]})
        for a in demo['actions'][:cut]:
            obs, _, term, trunc, info = self.env.step(a)
            if term or trunc:            # a demo that no longer replays: start normally
                return self.env.reset(seed=seed)
        self.demo_resets += 1
        return obs, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--config', required=True, help="config.json whose observation wrappers to use")
    c.add_argument('--preset', default='v2_huge')
    c.add_argument('--start-seed', type=int, required=True)
    c.add_argument('--count', type=int, default=1000)
    c.add_argument('--workers', type=int, default=12)
    c.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    collect(a)


if __name__ == '__main__':
    main()
