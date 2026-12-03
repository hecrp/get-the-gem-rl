"""Environments stepped in worker processes match the in-process vector env."""
import argparse

import numpy as np

from pcg import PRESETS, LevelDistribution
from rl.vec import vector_env

ARGS = argparse.Namespace(frame_skip=4, gem_reward=3.0, win_reward=6.0, death_penalty=0.0,
                          step_penalty=0.0, no_goal_vector=True, distance_shaping=0.0, gamma=0.999,
                          coarse_view=True, odometry=True, breadcrumbs=True, explore_map=True,
                          landmarks=True, place_coef=0.02, lifelong_cap=5.0, seed=0)


def _flatten(x, prefix=''):
    if isinstance(x, dict):
        for k, v in sorted(x.items()):
            yield from _flatten(v, f'{prefix}/{k}')
    else:
        yield prefix, x


def _same(a, b):
    fa, fb = dict(_flatten(a)), dict(_flatten(b))
    assert fa.keys() == fb.keys()
    for k in fa:
        x, y = np.asarray(fa[k]), np.asarray(fb[k])
        if x.dtype == object:
            assert len(x) == len(y)
            for u, v in zip(x, y):
                _same(u, v) if isinstance(u, dict) else (u is None) == (v is None)
        else:
            assert np.array_equal(x, y), k


def test_grouped_workers_reproduce_the_sync_env():
    levels = LevelDistribution(PRESETS['tiny'], 0, 0)
    sync = vector_env(levels, 6, ARGS)
    grouped = vector_env(levels, 6, ARGS, workers=3)
    try:
        o1, i1 = sync.reset(seed=11)
        o2, i2 = grouped.reset(seed=11)
        _same(o1, o2)
        rng = np.random.default_rng(0)
        ends = 0
        for _ in range(1000):          # tiny maps time out after 450 decisions
            a = rng.integers(6, size=6)
            r1 = sync.step(a)
            r2 = grouped.step(a)
            _same(r1[0], r2[0])
            for x, y in zip(r1[1:4], r2[1:4]):
                assert np.array_equal(x, y)
            _same(r1[4], r2[4])
            ends += int((r1[2] | r1[3]).sum())
        assert ends > 0                       # episode ends (final_obs/final_info) were compared
        assert grouped.call('get_wrapper_attr', 'frame_skip') == sync.call('get_wrapper_attr', 'frame_skip')
    finally:
        sync.close()
        grouped.close()


def test_split_keeps_preset_groups_apart():
    from rl.vec import split
    for n, w, groups in [(32, 6, (8,)), (32, 6, ()), (4, 2, (1,)), (5, 1, (2,)), (3, 8, (1,))]:
        slices = split(n, w, groups)
        assert slices[0][0] == 0 and slices[-1][1] == n
        assert all(a < b for a, b in slices) and all(x[1] == y[0] for x, y in zip(slices, slices[1:]))
        assert len(slices) <= max(w, len(groups) + 1)
        for g in groups:
            assert any(b == g for _, b in slices)


def test_workers_mix_generators_with_different_level_refs():
    from pcg import ALL_PRESETS
    args = argparse.Namespace(**{**vars(ARGS), 'mix_envs': 1})
    v1 = LevelDistribution(ALL_PRESETS['tiny'], 0, 4)
    v2 = LevelDistribution(ALL_PRESETS['v2_large'], 0, 2)
    envs = vector_env(v2, 3, args, secondary=v1, workers=2)
    try:
        _, info = envs.reset(seed=3)
        assert list(info['level_ref']['preset']) == ['tiny', 'v2_large', 'v2_large']
        for _ in range(5):
            envs.step(np.zeros(3, dtype=int))
    finally:
        envs.close()
