"""Prioritised level replay: scores, sampling distribution and the PPO hook."""
import json
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pytest

from pcg import PRESETS, LevelDistribution
from rl.plr import EpisodeScores, LevelReplay, ReplayLevels

torch = pytest.importorskip("torch")


def test_only_new_levels_until_warmup_then_replay_by_rank_and_staleness():
    r = LevelReplay(10, replay_prob=0.5, beta=0.3, rho=0.3, warmup=3)
    for i in range(2):
        r.started(i)
        r.finished(i, score=float(i), won=False)
    w = r.weights()
    assert w[:2].sum() == 0 and np.allclose(w[2:], 1 / 8)
    r.started(2)
    r.finished(2, score=5.0, won=True)
    w = r.weights()
    assert np.isclose(w.sum(), 1) and np.isclose(w[:3].sum(), 0.5) and np.allclose(w[3:], 0.5 / 7)
    r.rho = 0.0                                     # score only: by rank
    w = r.weights()
    assert w[2] > w[1] > w[0]
    r.rho = 1.0                                     # staleness only: oldest start first
    w = r.weights()
    assert w[0] > w[1] > w[2] == 0


def test_all_seen_means_replay_only():
    r = LevelReplay(3, warmup=1)
    for i in range(3):
        r.started(i)
        r.finished(i, score=1.0 + i, won=False)
    assert np.isclose(r.weights().sum(), 1) and (r.weights() > 0).all()


def test_replay_levels_follow_the_pushed_weights():
    source = LevelDistribution(PRESETS['tiny'], 100, 5)
    levels = ReplayLevels(source)
    rng = np.random.default_rng(0)
    levels.set_weights([0, 0, 0, 1, 0])
    for _ in range(5):
        levels.sample(rng)
        assert levels.last_ref['seed'] == 103
    with pytest.raises(ValueError):
        levels.set_weights([0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        ReplayLevels(LevelDistribution(PRESETS['tiny'], 0, 0))


def test_episode_score_spans_rollouts():
    r = LevelReplay(10, warmup=0)
    s = EpisodeScores(r, envs=[1], start_seed=50)
    s.begin(1, 52)
    T = 4
    adv = np.zeros((T, 2))
    adv[:, 1] = [1.0, -2.0, 3.0, 0.0]
    done = np.zeros((T, 2), dtype=bool)
    assert s.rollout(adv, done, [{}] * T, [{}] * T) == []
    adv2 = np.zeros((T, 2))
    adv2[:, 1] = [2.0, 9.0, 9.0, 9.0]
    done2 = np.zeros((T, 2), dtype=bool)
    done2[0, 1] = True
    finished = s.rollout(adv2, done2, [{1: True}, {}, {}, {}], [{1: 57}, {}, {}, {}])
    assert finished == [(2, pytest.approx((1 + 3 + 2) / 5), True)]
    assert r.plays[2] == 1 and r.wins[2] == 1 and s.level[1] == 7
    assert r.clock == 2 and r.last[7] == 2
    # Seeds outside the replayed set (another preset) are not scored.
    s.begin(1, 10_000)
    done3 = np.zeros((T, 2), dtype=bool)
    done3[1, 1] = True
    assert s.rollout(adv2, done3, [{}, {1: False}, {}, {}], [{}, {1: 53}, {}, {}]) == []


def test_ppo_with_plr_and_mixed_preset(tmp_path, monkeypatch):
    from rl import ppo
    monkeypatch.setattr(ppo, 'ROOT', tmp_path)
    args = ppo.parse_args(['--preset', 'tiny', '--num-levels', '6', '--eval-levels', '3',
                           '--mix-preset', 'tiny', '--mix-envs', '1', '--plr', '--plr-warmup', '2',
                           '--total-steps', '3600', '--num-envs', '4', '--num-steps', '150',
                           '--minibatches', '2', '--epochs', '1', '--eval-every', '0',
                           '--ckpt-every', '3', '--eval-episodes', '2', '--eval-envs', '2', '--device', 'cpu', '--threads', '1',
                           '--env-workers', '2', '--name', 'plr'])
    ppo.train(args)
    out = tmp_path / 'runs' / 'plr'
    rows = [json.loads(x) for x in (out / 'plr_episodes.jsonl').read_text().splitlines()]
    assert rows and all(0 <= r['seed'] - args.start_seed < 6 and r['score'] >= 0 for r in rows)
    metrics = [json.loads(x) for x in (out / 'metrics.jsonl').read_text().splitlines()]
    assert metrics[-1]['plr']['seen'] > 0
    ckpt = torch.load(next((out / 'ckpt').glob('*.pt')), weights_only=False)
    assert ckpt['plr']['seen'].sum() == metrics[-1]['plr']['seen']


def test_mix_envs_sets_the_secondary_share():
    from rl import ppo
    args = ppo.parse_args(['--preset', 'large', '--mix-preset', 'small', '--mix-envs', '1'])
    envs = ppo.make_vec_env(ppo.level_source(args), 4, args,
                            secondary=LevelDistribution(PRESETS['small'], 0, 200))
    try:
        envs.reset(seed=1)
        assert [env.level.width for env in envs.envs] == [480, 960, 960, 960]
    finally:
        envs.close()
