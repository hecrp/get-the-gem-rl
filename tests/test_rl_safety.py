"""Fatal-action labels from the simulator and the PPO safety loss."""
import json
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import argparse

import numpy as np
import pytest

from game import Game
from rl.safety import SafetyLabels, danger_within_reach, safe_actions

torch = pytest.importorskip("torch")


def _level_with_spikes():
    from rl.env import _load_level
    for n in range(1, 7):
        level = _load_level(n)
        if level.hazards:
            return level
    pytest.skip('no built-in level with hazards')


def test_falling_onto_spikes_marks_the_actions_that_cannot_escape():
    level = _level_with_spikes()
    h = level.hazards[0]
    sim = Game(level, max_steps=None)
    # Just above the middle of the spikes, falling fast: every action lands on them.
    doomed = (h.x + h.w / 2 - 6, h.y - 17, 0.0, 4.0, False)
    assert safe_actions(sim, doomed, horizon=4, frame_skip=4) == []
    game = Game(level)
    game.player.x, game.player.y = h.x, h.y - 40
    assert danger_within_reach(game, 6, 4)


def test_wrapper_labels_every_step_and_ppo_trains_with_the_loss(tmp_path, monkeypatch):
    from rl import ppo
    from rl.env import GemEnv
    env = SafetyLabels(GemEnv(levels=[_level_with_spikes()]), horizon=4)
    _, info = env.reset(seed=0)
    assert info['fatal'].shape == (6,) and info['fatal'].dtype == np.uint8
    for _ in range(50):
        *_, term, trunc, info = env.step(env.action_space.sample())
        assert 'fatal' in info and not info['fatal'].all()
        if term or trunc:
            break
    monkeypatch.setattr(ppo, 'ROOT', tmp_path)
    args = ppo.parse_args(['--preset', 'tiny', '--num-levels', '4', '--eval-levels', '2',
                           '--safety-coef', '1', '--safety-horizon', '4', '--safety-steps', '256',
                           '--recurrent',
                           '--total-steps', '256', '--num-envs', '4', '--num-steps', '32',
                           '--minibatches', '2', '--epochs', '1', '--eval-every', '0',
                           '--eval-episodes', '2', '--eval-envs', '2', '--log-every', '1',
                           '--device', 'cpu', '--threads', '1', '--env-workers', '2', '--name', 's'])
    ppo.train(args)
    rows = [json.loads(x) for x in (tmp_path / 'runs' / 's' / 'metrics.jsonl').read_text().splitlines()]
    assert all('safety_critical' in r for r in rows)
    assert [r['safety_coef'] for r in rows] == [1.0, 0.5]     # annealed over the 2 updates of 128 steps


def test_labelling_can_be_switched_off():
    from rl.env import GemEnv
    env = SafetyLabels(GemEnv(levels=[_level_with_spikes()]), horizon=4)
    env.reset(seed=0)
    searches = env.searches
    env.set_labelling(False)
    for _ in range(50):
        *_, term, trunc, info = env.step(env.action_space.sample())
        assert not info['fatal'].any()
        if term or trunc:
            break
    assert env.searches == searches


def test_ppo_stops_the_search_once_the_safety_weight_is_zero(tmp_path, monkeypatch):
    from rl import ppo, safety
    calls = []
    monkeypatch.setattr(safety.SafetyLabels, 'set_labelling',
                        lambda self, on: calls.append(on) or setattr(self, 'labelling', on))
    monkeypatch.setattr(ppo, 'ROOT', tmp_path)
    args = ppo.parse_args(['--preset', 'tiny', '--num-levels', '4', '--eval-levels', '2',
                           '--safety-coef', '1', '--safety-horizon', '4', '--safety-steps', '128',
                           '--total-steps', '384', '--num-envs', '4', '--num-steps', '32',
                           '--minibatches', '2', '--epochs', '1', '--eval-every', '0',
                           '--eval-episodes', '2', '--eval-envs', '2', '--log-every', '1',
                           '--device', 'cpu', '--threads', '1', '--name', 'off'])
    ppo.train(args)
    rows = [json.loads(x) for x in (tmp_path / 'runs' / 'off' / 'metrics.jsonl').read_text().splitlines()]
    assert [r['safety_coef'] for r in rows] == [1.0, 0.0, 0.0]
    assert calls == [False] * 4                 # once, in each of the 4 in-process environments


def test_safety_weight_is_constant_or_annealed_to_zero():
    from types import SimpleNamespace
    from rl.ppo import safety_weight
    assert safety_weight(SimpleNamespace(safety_coef=0.5, safety_steps=0), 10**9) == 0.5
    annealed = SimpleNamespace(safety_coef=0.5, safety_steps=1000)
    assert [safety_weight(annealed, n) for n in (0, 500, 1000, 2000)] == [0.5, 0.25, 0.0, 0.0]



def test_labels_follow_enemies_in_time_on_gem_levels():
    """An enemy walking into the player: only running ahead of it survives. Half a
    period later the same place is safe except towards it. (Room chains are won by
    the gem alone, which the search must not count as already held.)"""
    from game.player import Player
    from pcg.rooms import RoomsConfig
    level = RoomsConfig(rooms=4, min_w=18, min_h=12, hazards=0.5,
                        enemies=1.0, lifts=1.0).generate(3)
    assert level.win_condition == 'gem'
    m = next(m for m in level.movers if m.kind == 'enemy' and m.speed == 1.0)
    left = min(m.x0, m.x1)
    t = next(t for t in range(m.period()) if m.at(t)[0] == left and m.at(t + 1)[0] > left)
    x, y = m.at(t)
    h = Player(0, 0).h
    sim = Game(level, max_steps=None)
    touching = (x + m.w, y + m.h - h, 0.0, 0.0, True, t)
    assert safe_actions(sim, touching, horizon=6, frame_skip=4) == [2, 5]
    later = (x + m.w + 4, y + m.h - h, 0.0, 0.0, True, t + m.period() // 2)
    assert safe_actions(sim, later, horizon=6, frame_skip=4) == [0, 1, 3, 4]
    game = Game(level)
    game.player.x, game.player.y = x + m.w + 4, y + m.h - h
    assert danger_within_reach(game, 6, 4)
