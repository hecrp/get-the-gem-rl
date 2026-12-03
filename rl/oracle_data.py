"""Record the fair frontier oracle playing through ``GemEnv``, with the exact
observations a PPO policy of a given run configuration would receive.

The oracle (``rl.oracle_explorer.Explorer``, fair mode) plans moves made of
whole decisions; here every decision goes through the env's wrapper stack
(place novelty, breadcrumbs, explored map, odometry...), and the observation
seen *before* it is stored with the oracle's button. One compressed ``.npz``
per level: ``grid`` (T, C, H, W) uint8, ``vec`` (T, D) float32, ``action`` (T,)
int8, plus the outcome.

    python -m rl.oracle_data --config runs/places_night_v1/huge_only/config.json \
        --preset huge --start-seed 10000000 --levels 600 --workers 6 --out runs/oracle_bc_v1/data
"""
import argparse
import json
import time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rl.oracle_explorer import Explorer


class Recorder(Explorer):
    """An explorer whose decisions are played through a GemEnv."""

    def __init__(self, env, obs, **kw):
        self.env, self.obs = env, obs
        self.frames_per = env.unwrapped.frame_skip
        self.grids, self.vecs, self.actions = [], [], []
        game = env.unwrapped.game
        super().__init__(game.level, game=game, frame_skip=self.frames_per, **kw)

    def _execute(self, frames):
        k = self.frames_per
        for i in range(0, len(frames), k):
            block = frames[i:i + k]
            a = block[0]
            self.grids.append(self.obs['grid'])
            self.vecs.append(self.obs['vec'])
            self.actions.append(a)
            had = self.game.has_gem
            self.obs, _, term, trunc, _ = self.env.step(a)
            if self.game.has_gem and not had:
                self.gem_step = self.game.step_count
            self._look()
            if term or trunc:
                return True
        return False


def record(level, args, seed=0, **kw):
    """Play one level; returns (arrays dict, result dict)."""
    from rl.ppo import make_vec_env
    env = make_vec_env([level], 1, args).envs[0]
    obs, _ = env.reset(seed=seed, options={'level': level})
    rec = Recorder(env, obs, **kw)
    result = rec.run()
    arrays = dict(grid=np.asarray(rec.grids, np.uint8), vec=np.asarray(rec.vecs, np.float32),
                  action=np.asarray(rec.actions, np.int8))
    return arrays, result


def _job(job):
    config, preset, seed, out = job
    from pcg import ALL_PRESETS, LevelDistribution
    args = Namespace(**json.loads(Path(config).read_text()))
    level = LevelDistribution(ALL_PRESETS[preset], seed, 1).get(0)
    t = time.time()
    arrays, result = record(level, args, seed=seed % (2 ** 31))
    path = Path(out) / f'{preset}_{seed}.npz'
    np.savez_compressed(path, **arrays, outcome=result['outcome'], seed=seed)
    return dict(seed=seed, decisions=len(arrays['action']), seconds=round(time.time() - t, 1),
                **result)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', required=True, help="a PPO run's config.json (observation setup)")
    ap.add_argument('--preset', default='huge')
    ap.add_argument('--start-seed', type=int, default=10_000_000)
    ap.add_argument('--levels', type=int, default=100)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.config, a.preset, a.start_seed + i, str(out)) for i in range(a.levels)
            if not (out / f'{a.preset}_{a.start_seed + i}.npz').exists()]
    log = (out / 'log.jsonl').open('a')
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(_job, jobs):
            log.write(json.dumps(r) + '\n')
            log.flush()
            print(r['seed'], r['outcome'], r['decisions'], r['seconds'], flush=True)


if __name__ == '__main__':
    main()
