"""Timeout analysis: reachability from a state, and the row classification."""
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

from game import Game
from pcg import PRESETS, LevelDistribution
from rl.timeout_analysis import _reachable, classify


def test_gem_reachable_from_spawn_on_a_generated_level():
    level = LevelDistribution(PRESETS['tiny'], 100).get(0)
    ok, expanded = _reachable(level, Game(level).save_state(), budget=5000)
    assert ok is True and expanded >= 1


def test_budget_gives_unknown():
    level = LevelDistribution(PRESETS['tiny'], 100).get(0)
    ok, expanded = _reachable(level, Game(level).save_state(), budget=0)
    assert ok is None and expanded == 0


def test_classify():
    row = dict(phase='before_gem', seen=dict(gem_coarse=3, door_coarse=None), tail_cells=2)
    assert classify(row) == ('before_gem', 'gem seen', 'stuck')
    row = dict(phase='after_gem', seen=dict(gem_coarse=3, door_coarse=None), tail_cells=40)
    assert classify(row) == ('after_gem', 'door never seen', 'wandering')
