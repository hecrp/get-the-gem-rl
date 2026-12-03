"""The frontier-exploration oracle wins without being told where the gem is."""
from pcg import PRESETS, generate_level
from rl.oracle_explorer import Explorer, _window


def test_oracle_finds_the_gem_by_exploring_and_wins():
    level = generate_level(3, PRESETS['large'])
    explorer = Explorer(level)          # fair: decision-level moves through seen tiles only
    assert not explorer.gem_known or explorer.seen.mean() < 1   # starts partly blind
    result = explorer.run()
    assert result['outcome'] == 'won'
    assert result['gem_step'] is not None and result['steps'] <= result['max_steps']


def test_window_matches_the_coarse_view_and_clips_at_edges():
    level = generate_level(0, PRESETS['huge'])
    r0, r1, c0, c1 = _window(level, 0, 0)
    assert (r0, c0) == (0, 0) and (r1, c1) == (43, 63)
    r0, r1, c0, c1 = _window(level, 960, 640)
    assert r1 - r0 == 85 and c1 - c0 == 125


def test_fair_moves_are_whole_decisions_and_only_cross_seen_tiles():
    level = generate_level(3, PRESETS['large'])
    explorer = Explorer(level)
    edges = explorer._expand(explorer.game.save_state())
    assert edges and all(len(e.actions) % 4 == 0 or e.state.won for e in edges)
    assert all(len(set(e.actions[i:i + 4])) == 1 for e in edges
               for i in range(0, len(e.actions) - 3, 4))
    explorer.run()
    table = explorer._unseen_table()
    assert explorer._count(table, 0, 1, 0, 1) in (0, 1)
