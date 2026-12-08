"""The restart rule: a death puts the player back at the spawn, gem in place, same clock."""
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pytest


def _level(seed=3):
    from pcg.rooms import RoomsConfig
    return RoomsConfig(rooms=2, min_w=18, min_h=12, hazards=0.5, enemies=1.0, lifts=1.0).generate(seed)


def test_a_death_restarts_the_level_against_the_same_clock():
    from rl.env import GemEnv
    level = _level()
    env = GemEnv(levels=[level], respawn='start', gem_reward=3.0, death_penalty=1.0)
    env.reset(seed=0, options={'level': level})
    game = env.unwrapped.game
    for _ in range(5):
        env.step(0)
    spawn = level.player_spawn
    game._gem_collected = game._exit_open = True
    env.unwrapped._had_gem = True
    clock = game.step_count
    game.player.y = level.height + 10                 # out of the world: dies on the next frame
    _, reward, term, trunc, info = env.step(0)
    assert info['respawned'] and not term and not trunc
    assert reward == pytest.approx(-1.0)
    p = game.player
    assert p.alive and (p.x, p.y) == (float(spawn[0]), float(spawn[1]))
    assert not game.has_gem and not game.is_exit_open
    assert clock < game.step_count <= clock + env.unwrapped.frame_skip
    assert env.unwrapped._had_gem                     # picking the gem up again pays nothing more


def test_the_rule_reaches_evaluation_and_training():
    from rl import ppo
    from rl.expert_iteration import main
    assert ppo.parse_args(['--preset', 'tiny', '--start-respawn']).start_respawn
    with pytest.raises(SystemExit):
        ppo.parse_args(['--preset', 'tiny', '--start-respawn', '--room-respawn'])
    with pytest.raises(ValueError):
        from rl.env import GemEnv
        GemEnv(levels=[_level()], respawn='back')
