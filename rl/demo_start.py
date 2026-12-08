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


def _level(preset, seed, levels=None):
    """The level of a demonstration. ``levels`` (the training level source)
    serves it when it holds that preset and seed: a ``--level-cache`` reads it
    from disk instead of generating it, which takes about a minute and a half
    on a ``rooms_mv_train`` level."""
    start, count = getattr(levels, 'start_seed', None), getattr(levels, 'num_levels', 0)
    if getattr(levels, 'preset', None) == preset and start is not None and count \
            and start <= seed < start + count:
        ref = levels.last_ref
        try:
            return levels.get(seed - start)
        finally:
            levels.last_ref = ref         # bookkeeping of the env's own draws stays as it was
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


def load_demos(folders, weights=None):
    """Winning demonstrations in a folder, or in a list of folders.

    With ``weights`` (one per folder), each demonstration gets a ``draw``
    probability: a folder's weight shared among its demonstrations, so
    ``DemoReplay`` draws each folder in proportion to its weight however many
    demonstrations it holds.
    """
    folders = [folders] if isinstance(folders, (str, Path)) else list(folders)
    groups = []
    for folder in folders:
        group = []
        for f in sorted(Path(folder).glob('*.json')):
            d = json.loads(f.read_text())
            if d.get('outcome') == 'won' and d.get('actions'):
                group.append(d)
        groups.append(group)
    demos = [d for g in groups for d in g]
    if not demos:
        raise ValueError(f'no winning demonstrations in {", ".join(map(str, folders))}')
    if weights is not None:
        if len(weights) != len(folders):
            raise ValueError('one weight per demonstration folder')
        live = sum(w for w, g in zip(weights, groups) if g)
        if not live:
            raise ValueError('every weighted demonstration folder is empty')
        for w, g in zip(weights, groups):
            for d in g:
                d['draw'] = w / live / len(g)
    return demos


class DemoStart(gym.Wrapper):
    """With probability ``prob`` a reset replays a random prefix of a demonstration.

    The cut is uniform over the demonstration's decisions (never the final
    one), so every phase of the map is a start state. Rewards of the prefix
    are dropped; the episode continues on the map's normal clock.
    """

    def __init__(self, env, demos, prob, seed=0, levels=None):
        super().__init__(env)
        self.demos, self.prob, self.source = demos, prob, levels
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
            self.levels[key] = _level(*key, self.source)
        cut = int(self.rng.integers(len(demo['actions'])))
        obs, info = self.env.reset(seed=demo['reset_seed'], options={'level': self.levels[key]})
        for a in demo['actions'][:cut]:
            obs, _, term, trunc, info = self.env.step(a)
            if term or trunc:            # a demo that no longer replays: start normally
                return self.env.reset(seed=seed)
        self.demo_resets += 1
        return obs, info


class DemoReplay(gym.Wrapper):
    """Plays whole demonstrations instead of the policy, for an imitation loss.

    Every reset starts a random demonstration from its first decision. A step
    ignores the action it is given and plays the demonstration's next one.
    ``info['demo_action']`` holds the button the demonstration presses in the
    state just observed. The observations are those of the agent's own wrapper
    stack, so ``rl.ppo --demo-bc`` can train the network to press that button
    with its memory built along the demonstration. With ``demos=None`` it only
    adds ``demo_action = -1``, so every environment has the same info keys.

    Demonstrations with a ``draw`` probability (``load_demos(..., weights)``)
    are drawn by it, otherwise uniformly.

    A demonstration with ``label_from`` (``rl.death_recovery``) replays the
    network's own decisions up to that index and the planner's after it; only
    the latter are labels. A replayed step with no label (that prefix, or a
    step after the demonstration ran out) has ``demo_action = -2``: it is not
    the policy's step either, so ``rl.ppo`` leaves it out of every loss.
    """

    def __init__(self, env, demos=None, seed=0, levels=None):
        super().__init__(env)
        self.demos, self.source = demos, levels
        self.rng = np.random.default_rng(seed)
        self.levels = {}
        self.actions, self.i, self.label_from = (), 0, 0
        draw = [d.get('draw') for d in demos or ()]
        self.draw = None if not draw or None in draw else np.asarray(draw) / sum(draw)

    def stop_replay(self):
        """From now on play the policy's actions (the episode in flight goes on)."""
        self.demos = None

    def _info(self, info):
        if self.demos is None:
            info['demo_action'] = -1
        elif self.label_from <= self.i < len(self.actions):
            info['demo_action'] = self.actions[self.i]
        else:
            info['demo_action'] = -2
        return info

    def reset(self, *, seed=None, options=None):
        if self.demos is None:
            obs, info = self.env.reset(seed=seed, options=options)
            return obs, self._info(info)
        if self.draw is None:
            demo = self.demos[int(self.rng.integers(len(self.demos)))]
        else:            # load_demos(..., weights): each folder in proportion to its weight
            demo = self.demos[int(self.rng.choice(len(self.demos), p=self.draw))]
        key = (demo['preset'], demo['seed'])
        if key not in self.levels:
            self.levels[key] = _level(*key, self.source)
        self.actions, self.i, self.label_from = demo['actions'], 0, demo.get('label_from', 0)
        obs, info = self.env.reset(seed=demo['reset_seed'], options={'level': self.levels[key]})
        return obs, self._info(info)

    def step(self, action):
        if self.demos is not None:
            action = self.actions[self.i] if self.i < len(self.actions) else 0
            self.i += 1
        obs, reward, term, trunc, info = self.env.step(action)
        return obs, reward, term, trunc, self._info(info)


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
