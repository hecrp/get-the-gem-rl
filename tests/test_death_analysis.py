"""The point-of-no-return search used by rl.death_analysis."""
from game import Game
from rl.death_analysis import _state, safe_actions
from rl.env import _load_level


def test_resting_on_the_spawn_is_safe_and_below_the_world_is_not():
    level = _load_level(2)
    game = Game(level)
    sim = Game(level, max_steps=None)
    assert safe_actions(sim, _state(game), horizon=6, frame_skip=4)
    p = game.player
    doomed = (p.x, level.height + 1.0, 0.0, 3.5, False)
    assert safe_actions(sim, doomed, horizon=6, frame_skip=4) == []
