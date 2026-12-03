"""A single planned move must replay at the policy's decision boundaries."""
import argparse

import numpy as np
import torch

from game import Game
from pcg import PRESETS, generate_level
from rl.ppo import make_vec_env
from rl.v2_diagnosis import advance
from rl.v2_handoff import HandoffExplorer
from rl.v2_landing_ranker import FEATURES, Selector, network, prior


def test_first_move_replays_with_clock_and_observation_wrappers():
    level = generate_level(3, PRESETS['large'])
    teacher = HandoffExplorer(level)
    teacher.run()
    end = teacher.edges[0]
    assert 0 < end <= len(teacher.buttons)
    replay = Game(level)
    cfg = argparse.Namespace(frame_skip=4, coarse_view=True, gem_reward=3, death_penalty=0,
                             step_penalty=0, no_goal_vector=True, distance_shaping=0)
    vec = make_vec_env([level], 1, cfg)
    env = vec.envs[0]
    obs, _ = env.reset(seed=0, options={'level': level})
    selector = Selector(env, obs)
    options = selector.options()
    features = selector.features(options)
    assert features.shape == (len(options), FEATURES)
    assert np.isfinite(features).all()
    assert network()(torch.from_numpy(features)).squeeze(-1).shape == prior(features).shape
    for button in teacher.buttons[:end]:
        advance(replay, button)
        selector.button(button)
    assert selector.game.save_state() == replay.save_state()
    assert replay.step_count > 0
    assert any(e.state == replay.save_state() for e in options)
    vec.close()


def test_summary_pairs_by_map_even_if_episodes_arrive_in_different_orders():
    from rl.v2_landing_ranker import FIT_SEEDS, summarize

    rows = []
    for mode, fit_seed in [('parent', None), ('greedy', None), *(('ranker', s) for s in FIT_SEEDS)]:
        for seed in ([8, 7] if fit_seed else [7, 8]):
            won = seed == 7 or mode == 'ranker'
            rows.append(dict(seed=seed, fit_seed=fit_seed, mode=mode, hash=str(seed),
                             preset='v2_huge', layout='floor/route', gem=won,
                             outcome='won' if won else 'timeout'))
    result = summarize(rows, ['v2_huge'])['v2_huge']
    assert result['arms']['parent']['wins'] == 1
    assert result['arms']['ranker12']['wins'] == 2
    assert result['learned_minus']['greedy']['delta_pp'] == 50
