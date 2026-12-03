"""Planner demonstrations replay exactly and seed PPO episodes part-way through."""
import argparse

from rl.demo_start import DemoStart, collect_one, load_demos
from rl.ppo import make_vec_env

CONFIG = dict(frame_skip=4, gem_reward=3.0, win_reward=6.0, death_penalty=0.0, step_penalty=0.0,
              no_goal_vector=True, distance_shaping=0.0, gamma=0.999, coarse_view=True,
              odometry=True, breadcrumbs=True, explore_map=True, landmarks=True, place_coef=0.02,
              lifelong_cap=5.0, seed=0, demo_start_prob=1.0)


def _demo(tmp_path):
    return collect_one((CONFIG, 'large', 3, str(tmp_path)))


def test_demo_wins_and_replays_through_the_wrapper(tmp_path):
    demo = _demo(tmp_path)
    assert demo['outcome'] == 'won' and demo['gem_index'] is not None
    demos = load_demos(tmp_path)
    vec = make_vec_env([1], 1, argparse.Namespace(**CONFIG), demos=demos)
    env = vec.envs[0]
    wrapper = env
    while not isinstance(wrapper, DemoStart):
        wrapper = wrapper.env
    # Force the last cut: one decision from the end, the remaining one wins.
    class LastCut:
        def random(self):
            return 0.0

        def integers(self, n):
            return n - 1
    wrapper.rng = LastCut()
    obs, _ = env.reset()
    assert obs['grid'].shape[0] == 15 and wrapper.demo_resets == 1
    assert obs['grid'][13:].any()                     # landmarks rebuilt by the replayed prefix
    _, _, term, _, _ = env.step(demo['actions'][-1])
    assert term and env.unwrapped.game.is_won


def test_normal_resets_keep_drawing_levels(tmp_path):
    _demo(tmp_path)
    config = argparse.Namespace(**{**CONFIG, 'demo_start_prob': 0.0})
    from pcg import PRESETS, LevelDistribution
    vec = make_vec_env(LevelDistribution(PRESETS['large'], 0, 0), 1, config, demos=load_demos(tmp_path))
    env = vec.envs[0]
    hashes = set()
    for _ in range(6):
        env.reset()
        hashes.add(id(env.unwrapped.game.level))
    assert len(hashes) > 3
