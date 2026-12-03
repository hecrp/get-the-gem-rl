import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from pcg import PRESETS, LevelDistribution
from rl import GemEnv
from rl.places import PlaceNovelty
from rl.ppo import parse_args, train


def make(coef=0.1, **kw):
    base = GemEnv(levels=LevelDistribution(PRESETS['small'], 0, 8), goal_vector=False)
    return PlaceNovelty(base, coef, **kw)


def test_spaces_and_check_env():
    env = make(breadcrumbs=True)
    assert env.observation_space['grid'].shape == (6, 21, 31)
    assert env.observation_space['vec'].shape == (14,)
    check_env(env, skip_render_check=True)


def test_odometry_starts_at_zero_and_tracks_displacement():
    env = make()
    obs, _ = env.reset(seed=0)
    assert np.allclose(obs['vec'][-2:], 0)
    p = env.unwrapped.game.player
    x0 = p.x
    for _ in range(10):
        obs, *_ = env.step(2)                      # RIGHT
    assert obs['vec'][-2] == pytest.approx((p.x - x0) / 240, abs=1e-6)


def test_bonus_only_on_first_visit():
    env = make(coef=0.25)
    env.reset(seed=0)
    total, places = 0.0, 1
    for _ in range(40):
        _, r, term, trunc, info = env.step(2)
        total += r
        if term or trunc:
            break
    assert info['places'] >= 2
    gained = info['places'] - places
    assert total == pytest.approx(0.25 * gained + (0.0 if not info['is_success'] else 1.0))
    # Standing still adds nothing.
    _, r, *_ = env.step(0)
    _, r2, *_ = env.step(0)
    assert r2 == 0.0


def test_breadcrumbs_mark_current_region():
    env = make(breadcrumbs=True)
    obs, _ = env.reset(seed=0)
    trail = obs['grid'][-1]
    assert trail[10, 15] == 1                      # the player's tile is in a visited region
    assert trail.sum() >= 16


def test_ppo_runs_with_place_novelty(tmp_path):
    args = parse_args(['--preset', 'small', '--num-levels', '4', '--no-goal-vector',
                       '--odometry', '--breadcrumbs', '--place-coef', '0.02',
                       '--total-steps', '256', '--num-envs', '2', '--num-steps', '64',
                       '--minibatches', '2', '--epochs', '1', '--eval-episodes', '2',
                       '--eval-envs', '2', '--device', 'cpu', '--runs-dir', str(tmp_path),
                       '--name', 'places'])
    train(args)
    assert (tmp_path / 'places' / 'eval.json').exists()


def test_height_bonus_pays_each_new_band_once():
    env = make(coef=0.0, height_coef=1.0)
    env.reset(seed=0)
    w = env.unwrapped
    p = w.game.player
    total = 0.0
    for _ in range(60):
        _, r, term, trunc, info = env.step(3)          # JUMP in place
        total += r
        if term or trunc:
            break
    bands = int(info['climb'] * 160 // 32)
    assert total == pytest.approx(bands)


def test_lifelong_rarity_boosts_rare_displacements():
    env = make(coef=1.0, lifelong_cap=4.0)
    for ep in range(8):                                # spawn region: reached every episode
        env.reset(seed=ep)
        for _ in range(3):
            env.step(0)
    assert env._rarity == pytest.approx(1.0)
    p = env.unwrapped.game.player
    p.y -= 5 * 32                                      # a displacement never reached before
    assert env._visit()
    assert 1.0 < env._rarity <= 4.0
    p.y -= 32                                          # and the boost is capped
    env._lifelong_total *= 1000
    assert env._visit() and env._rarity == pytest.approx(4.0)


def test_explore_map_channels_mark_visits_and_world_edge():
    env = make(breadcrumbs=True, explore_map=True)
    assert env.observation_space['grid'].shape == (8, 21, 31)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    visited, outside = obs['grid'][-2], obs['grid'][-1]
    assert visited[10, 15] == 1 and visited.sum() == 1   # only the player's cell so far
    level = env.unwrapped.level
    cells_w, cells_h = -(-level.width // 64), -(-level.height // 64)
    assert (outside == 0).sum() <= cells_w * cells_h      # the world fits inside the crop
    assert outside[10, 15] == 0
    p = env.unwrapped.game.player
    p.x += 3 * 64                                        # three cells to the right
    obs, *_ = env.step(0)
    assert obs['grid'][-2][10, 15] == 1 and obs['grid'][-2][10, 12] == 1


def test_init_from_pads_new_channels_with_zero_weight():
    import torch
    from rl.ppo import Agent
    src = Agent((6, 21, 31), 14, 6)
    dst = Agent((8, 21, 31), 14, 6)
    dst.initialise_from(src.state_dict())
    g, v = torch.rand(2, 8, 21, 31), torch.rand(2, 14)
    a, _ = src.step_features(g[:, :6], v, None)
    b, _ = dst.step_features(g, v, None)
    assert torch.allclose(a, b, atol=1e-6)


def test_init_from_inserts_coarse_channels_before_place_channels():
    import torch
    from rl.ppo import Agent
    src = Agent((6, 21, 31), 14, 6)          # 5 local + breadcrumbs
    dst = Agent((11, 21, 31), 14, 6)         # 5 local + 5 coarse + breadcrumbs
    dst.initialise_from(src.state_dict(), insert_at=5, insert=5)
    g, v = torch.rand(2, 11, 21, 31), torch.rand(2, 14)
    a, _ = src.step_features(torch.cat((g[:, :5], g[:, 10:]), dim=1), v, None)
    b, _ = dst.step_features(g, v, None)
    assert torch.allclose(a, b, atol=1e-6)


def test_place_bonus_scaled_once_the_gem_is_held():
    env = make(coef=0.25, after_gem=0.0)
    env.reset(seed=0)
    game = env.unwrapped.game
    p = game.player
    p.x += 64
    _, r, *_ = env.step(0)                           # new place, no gem: full bonus
    assert r == pytest.approx(0.25)
    game._gem_collected = True
    env.unwrapped._had_gem = True
    p.x += 64
    _, r, *_ = env.step(0)                           # new place with the gem: nothing
    assert r == pytest.approx(0.0)
    with pytest.raises(ValueError):
        make(after_gem=2.0)


def test_init_from_feedforward_into_recurrent_preserves_the_policy():
    import torch
    from rl.ppo import Agent
    src = Agent((6, 21, 31), 14, 6)
    dst = Agent((6, 21, 31), 14, 6, recurrent=True)
    dst.initialise_from(src.state_dict())
    g, v = torch.rand(5, 6, 21, 31), torch.rand(5, 14)
    a, _ = src.step_features(g, v, None)
    memory = None
    for _ in range(3):                               # the state stays zero step after step
        b, memory = dst.step_features(g, v, memory)
        assert torch.allclose(a, b, atol=1e-6)
    assert memory.abs().max() == 0
    _, _, _, value = dst.action_value(b)
    value.sum().backward()
    assert dst.memory.weight_ih_l0.grad[2 * 256:].abs().sum() > 0   # it can still learn


def test_odometry_origin_is_the_level_spawn_under_a_start_curriculum():
    base = GemEnv(levels=LevelDistribution(PRESETS['small'], 0, 8), goal_vector=False)
    env = PlaceNovelty(base, 0.0)
    base.set_curriculum_progress(1.0)
    moved = 0
    for seed in range(12):
        obs, _ = env.reset(seed=seed)
        p, (sx, sy) = base.game.player, base.level.player_spawn
        assert obs['vec'][-2] == pytest.approx((p.x - sx) / 240, abs=1e-6)
        assert obs['vec'][-1] == pytest.approx((p.y - sy) / 160, abs=1e-6)
        moved += (p.x, p.y) != (sx, sy)
    assert moved > 0                                   # some episodes started on the route


def test_evaluation_counts_one_quota_per_env_so_long_episodes_count():
    """A finishing order that favours short episodes must not bias the rate."""
    from argparse import Namespace
    from rl.ppo import Agent, evaluate, make_vec_env, parse_args
    args = parse_args(['--preset', 'tiny', '--num-levels', '0', '--no-goal-vector',
                       '--odometry', '--place-coef', '0.02', '--eval-envs', '3',
                       '--device', 'cpu'])
    from pcg import PRESETS, LevelDistribution
    levels = LevelDistribution(PRESETS['tiny'], 1_000_000, 20)
    sp = make_vec_env(levels, 1, args).single_observation_space
    agent = Agent(sp['grid'].shape, sp['vec'].shape[0], 6)
    out = evaluate(agent, levels, 7, args, 'cpu', greedy=True)
    assert out['episodes'] == 7
    again = evaluate(agent, levels, 7, args, 'cpu', greedy=True)
    assert again == out    # fixed seed and quota: the same levels and outcomes


def test_win_reward_flag_reaches_the_env():
    from rl.ppo import make_vec_env, parse_args
    from pcg import PRESETS, LevelDistribution
    args = parse_args(['--preset', 'tiny', '--win-reward', '3', '--gem-reward', '1.5'])
    env = make_vec_env(LevelDistribution(PRESETS['tiny'], 0, 5), 1, args).envs[0]
    assert env.unwrapped.win_reward == 3.0 and env.unwrapped.gem_reward == 1.5


def test_landmarks_remember_the_door_and_the_gem_once_seen():
    from game.constants import TILE_SIZE
    with pytest.raises(ValueError):
        make(landmarks=True)                              # needs the explored map
    env = make(explore_map=True, landmarks=True)
    assert env.observation_space['grid'].shape == (9, 21, 31)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    base = env.unwrapped
    door, gem, p = base.level.exit, base.level.gem, base.game.player

    def cell(rect):                                       # the rect's map cell in the crop
        x, y = p.x + p.w / 2, p.y + p.h / 2
        return int(rect.y // 64) - int(y // 64) + 10, int(rect.x // 64) - int(x // 64) + 15

    assert obs['grid'][3].any()                           # the door is next to the spawn
    assert obs['grid'][-2][cell(door)] == 1
    # Far from the door and next to the gem: the door is still marked where it was seen.
    p.x, p.y = gem.x - 6 * TILE_SIZE, gem.y
    obs, *_ = env.step(0)
    assert obs['grid'][-2][cell(door)] == 1
    assert obs['grid'][2].any() and obs['grid'][-1][cell(gem)] == 1
    base.game._gem_collected = True                       # held: the gem's mark goes
    obs, *_ = env.step(0)
    assert obs['grid'][-1].sum() == 0 and obs['grid'][-2][cell(door)] == 1


def test_landmarks_flag_reaches_the_env_and_init_from_pads_it():
    import torch
    from rl.ppo import Agent, make_vec_env
    args = parse_args(['--preset', 'small', '--no-goal-vector', '--odometry', '--explore-map',
                       '--landmarks', '--coarse-view'])
    envs = make_vec_env(LevelDistribution(PRESETS['small'], 0, 4), 1, args)
    assert envs.single_observation_space['grid'].shape == (10 + 2 + 2, 21, 31)
    envs.close()
    src, dst = Agent((12, 21, 31), 14, 6), Agent((14, 21, 31), 14, 6)
    dst.initialise_from(src.state_dict())
    g, v = torch.rand(2, 14, 21, 31), torch.rand(2, 14)
    assert torch.allclose(src.step_features(g[:, :12], v, None)[0],
                          dst.step_features(g, v, None)[0], atol=1e-6)


def test_observed_offsets_require_sight_and_move_with_odometry():
    env = PlaceNovelty(GemEnv(levels=4, goal_vector=False, coarse_view=True),
                       odometry=True, observed_goal_memory=True)
    env.reset()
    blank = np.zeros((10, 21, 31), np.uint8)
    odo = np.zeros(2, np.float32)
    env._remembered = [None, None]
    np.testing.assert_array_equal(env._observed_offsets(blank, odo, False), [0]*4)
    coarse = blank.copy()
    coarse[8, 10, 16] = 1     # observed door one coarse cell to the right
    assert env._observed_offsets(coarse, odo, False)[2] == pytest.approx(32/240)
    local = blank.copy()
    local[3, 10, 17] = 1      # refine to two local cells
    local[2, 8, 15] = 1
    offsets = env._observed_offsets(local, odo, False)
    np.testing.assert_allclose(offsets, [0, -16/160, 16/240, 0])
    np.testing.assert_allclose(env._observed_offsets(blank, odo + [1, 0], True),
                               [0, 0, 16/240-1, 0])
    env._remembered = [(-1, np.array([100., 100.]))] * 2
    env.reset()
    assert all(record is None or record[0] >= 0 for record in env._remembered)


def test_spatial_policy_replay_matches_training_inputs(tmp_path):
    import torch
    from rl.ppo import Agent, make_vec_env
    from rl.rollout import load_policy

    args = parse_args(['--no-goal-vector', '--odometry', '--observed-goal-memory',
                       '--coarse-view', '--breadcrumbs', '--explore-map', '--recurrent'])
    train_envs = make_vec_env([4], 1, args)
    space = train_envs.single_observation_space
    agent = Agent(space['grid'].shape, space['vec'].shape[0], 6, recurrent=True)
    filename = tmp_path / 'model.pt'
    torch.save({'model': agent.state_dict(), 'config': vars(args)}, filename)
    policy = load_policy(filename)
    replay_env = policy.make_env(4)
    reference = train_envs.envs[0]
    a, b = reference.reset(seed=8)[0], replay_env.reset(seed=8)[0]
    for action in [2, 2, 4, 1, 0]:
        for key in ('grid', 'vec'):
            np.testing.assert_array_equal(a[key], b[key])
        a, *_ = reference.step(action)
        b, *_ = replay_env.step(action)
    train_envs.close()
    replay_env.close()
