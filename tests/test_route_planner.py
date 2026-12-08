"""The full-map route planner wins room chains with enemies and lifts."""
from game import Game
from pcg.rooms import RoomsConfig
from rl.route_planner import RoutePlanner, moves, solve


def _enemy_level(seed=3):
    return RoomsConfig(rooms=2, min_w=18, min_h=12, hazards=0.5, enemies=1.0, lifts=1.0).generate(seed)


def test_the_plan_wins_when_played_and_is_made_of_whole_decisions():
    level = _enemy_level()
    assert any(m.kind == 'enemy' for m in level.movers)
    game = Game(level)
    path = RoutePlanner(level).plan(game.save_state(), deadline=game.max_steps)
    assert path
    for seg in path[:-1]:                 # the winning move may stop mid-decision
        assert len(seg) % 4 == 0 and all(len(set(seg[i:i + 4])) == 1 for i in range(0, len(seg), 4))
    for a in (a for seg in path for a in seg):
        game.step(a)
    assert game.is_won


def test_waits_keep_the_position_and_spend_time():
    level = _enemy_level()
    sim = Game(level, max_steps=None)
    start = sim.save_state()
    waited = [s for s, frames in moves(sim, start, waits=True)
              if (s.player_x, s.player_y) == (start.player_x, start.player_y)]
    assert sorted(s.step_count for s in waited) == [4, 8, 16, 32]
    assert not [s for s, _ in moves(sim, start) if (s.player_x, s.player_y) == (start.player_x, start.player_y)]


def test_it_wins_where_the_frontier_explorer_falls_into_a_pit():
    from rl.ladder import level_for
    result = solve(level_for('rooms_8_max', 70000011))     # rl.oracle_explorer gets stuck here
    assert result['outcome'] == 'won' and result['gem_frame'] == result['frames']


def test_its_decisions_replay_to_a_win_in_the_environment():
    from rl.env import GemEnv
    level = _enemy_level()
    actions = solve(level)['actions']
    env = GemEnv(levels=[level])
    env.reset(seed=0, options={'level': level})
    for i, a in enumerate(actions):
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    assert i == len(actions) - 1 and env.unwrapped.game.is_won
