"""Enemies and lifts (game.entities.Mover): pure functions of the step number."""
import pytest

from game import Game, Level
from game.actions import Action
from game.entities import Mover
from game.level import level_hash


def box_level(movers, spawn=(16, 8), floor=19):
    rows = ['#' * 30] + ['#' + '.' * 28 + '#' for _ in range(18)] + ['#' * 30]
    rows[floor] = '#' * 30
    return Level.from_dict({'version': 3, 'tile_size': 8, 'tiles': rows, 'player_spawn': list(spawn),
                            'gem': [200, 40], 'max_steps': 5000, 'movers': movers})


def test_ping_pong_positions_are_exact_and_periodic():
    m = Mover('enemy', 10, 20, 30, 20, 8, 8, 0.5)
    assert [m.at(t) for t in (0, 1, 40, 41, 80)] == [(10, 20), (10.5, 20), (30, 20), (29.5, 20), (10, 20)]
    assert m.period() == 80
    v = Mover('lift', 40, 100, 40, 60, 24, 8, 1.0, phase=10)
    assert v.at(0) == (40, 90) and v.at(30) == (40, 60) and v.at(31) == (40, 61)


def test_movers_round_trip_and_change_the_hash():
    movers = [{'kind': 'enemy', 'from': [40, 136], 'to': [120, 136], 'size': [8, 8], 'speed': 0.5},
              {'kind': 'lift', 'from': [160, 140], 'to': [160, 60], 'size': [24, 8], 'speed': 0.5, 'phase': 4}]
    level = box_level(movers)
    again = Level.from_dict(level.to_dict())
    assert again == level and level_hash(again) == level_hash(level)
    assert level.to_dict()['movers'] == movers
    assert level_hash(level) != level_hash(box_level([]))
    assert 'movers' not in box_level([]).to_dict()
    with pytest.raises(ValueError):
        box_level([{'kind': 'enemy', 'from': [0, 0], 'to': [8, 8], 'size': [8, 8], 'speed': 1}])
    with pytest.raises(ValueError):
        box_level([{'kind': 'ghost', 'from': [0, 0], 'to': [8, 0], 'size': [8, 8], 'speed': 1}])


def settle(game, n=40):
    for _ in range(n):
        game.step(Action.NOOP)


def test_an_enemy_kills_on_contact():
    # floor top at y=152; the player stands at x=100, an enemy walks over from the left
    game = Game(box_level([{'kind': 'enemy', 'from': [20, 144], 'to': [200, 144], 'size': [8, 8], 'speed': 1}],
                          spawn=(100, 136)))
    for _ in range(200):
        if game.step(Action.NOOP).done:
            break
    assert game.is_dead and game.end_reason == 'hazard'
    assert 68 < game.step_count < 90


def test_a_lift_carries_the_player_and_can_be_jumped_off():
    # a horizontal lift at y=100; the player falls onto it
    lift = {'kind': 'lift', 'from': [60, 100], 'to': [180, 100], 'size': [32, 8], 'speed': 0.25}
    game = Game(box_level([lift], spawn=(70, 60)))
    settle(game)
    p = game.player
    assert p.grounded and p.y + p.h == 100
    x = p.x
    settle(game, 20)
    assert p.x == x + 5 and p.y + p.h == 100            # carried 0.25 px per step
    game.step(Action.JUMP)
    assert p.vy < 0
    for _ in range(80):
        game.step(Action.NOOP)
        if p.grounded:
            break
    assert p.grounded and p.y + p.h == 100               # lands back on it (it moved on)


def test_a_vertical_lift_lifts_and_passes_through_from_below():
    lift = {'kind': 'lift', 'from': [100, 144], 'to': [100, 64], 'size': [32, 8], 'speed': 0.5}
    game = Game(box_level([lift], spawn=(104, 128)))
    p = game.player
    game.step(Action.NOOP)
    assert p.grounded and p.y + p.h == game.level.movers[0].at(1)[1]   # standing on it
    settle(game, 100)
    assert p.y + p.h == 144 - 50.5                        # rode up 0.5 px per step
    # a player under a lift jumps through it
    game2 = Game(box_level([{'kind': 'lift', 'from': [100, 120], 'to': [140, 120], 'size': [32, 8], 'speed': 0.25}],
                           spawn=(104, 136)))
    game2.step(Action.JUMP)
    ys = []
    for _ in range(30):
        game2.step(Action.NOOP)
        ys.append(game2.player.y)
    assert min(ys) < 120 - 16                             # its head went above the lift


def test_a_lift_does_not_crush_into_the_ceiling():
    lift = {'kind': 'lift', 'from': [100, 144], 'to': [100, 8], 'size': [32, 8], 'speed': 1}
    game = Game(box_level([lift], spawn=(104, 128)))
    for _ in range(400):
        game.step(Action.NOOP)
    assert game.player.alive and game.player.y >= 8      # dropped off below the ceiling


def test_snapshots_replay_movers_exactly():
    movers = [{'kind': 'enemy', 'from': [20, 144], 'to': [60, 144], 'size': [8, 8], 'speed': 0.5},
              {'kind': 'lift', 'from': [100, 120], 'to': [180, 120], 'size': [32, 8], 'speed': 0.75}]
    game = Game(box_level(movers, spawn=(110, 80)))
    settle(game, 30)
    snap = game.save_state()
    a = [game.step(Action.RIGHT).state for _ in range(50)]
    game.load_state(snap)
    b = [game.step(Action.RIGHT).state for _ in range(50)]
    assert a == b


def test_the_mover_view_marks_enemies_and_lifts_now_and_soon():
    import numpy as np
    from rl.env import GemEnv, MOVER_CHANNELS, MOVER_SOON, grid_shape
    level = box_level([{'kind': 'enemy', 'from': [40, 144], 'to': [200, 144], 'size': [8, 8], 'speed': 1},
                       {'kind': 'lift', 'from': [96, 100], 'to': [96, 60], 'size': [24, 8], 'speed': 0.5}],
                      spawn=(120, 136))
    env = GemEnv(levels=level, mover_view=True, coarse_view=True)
    obs, _ = env.reset()
    assert obs['grid'].shape == grid_shape(True, (31, 21), True)
    movers = obs['grid'][-len(MOVER_CHANNELS):]
    cols, rows = 31, 21
    pc, pr = int((120 + 6) // 8), int((136 + 8) // 8)

    def at(ch, x, y):                       # world px -> crop cell
        return movers[ch, int(y // 8) + rows // 2 - pr, int(x // 8) + cols // 2 - pc]

    assert at(0, 40, 144) == 1 and at(2, 40 + MOVER_SOON, 144) == 1 and at(0, 40 + MOVER_SOON + 8, 144) == 0
    assert at(1, 96, 100) == 1 and at(3, 96, 100 - MOVER_SOON * 0.5) == 1
    plain = GemEnv(levels=box_level([]), mover_view=True)
    assert not plain.reset()[0]['grid'][-4:].any()


def test_the_enemy_look_ahead_adds_later_enemy_positions():
    from rl.env import ENEMY_AHEAD, GemEnv, grid_shape
    level = box_level([{'kind': 'enemy', 'from': [40, 144], 'to': [200, 144], 'size': [8, 8], 'speed': 1},
                       {'kind': 'lift', 'from': [96, 100], 'to': [96, 60], 'size': [24, 8], 'speed': 0.5}],
                      spawn=(120, 136))
    env = GemEnv(levels=level, mover_view=True, coarse_view=True, enemy_ahead=True)
    grid = env.reset()[0]['grid']
    assert grid.shape == grid_shape(True, (31, 21), True, True)
    base = GemEnv(levels=level, mover_view=True, coarse_view=True).reset()[0]['grid']
    assert (grid[:len(base)] == base).all()           # the same channels first
    ahead = grid[len(base):]
    assert len(ahead) == len(ENEMY_AHEAD) == len(grid) - len(base)
    cols, rows = 31, 21
    pc, pr = int((120 + 6) // 8), int((136 + 8) // 8)
    for ch, d in enumerate(ENEMY_AHEAD):
        x = 40 + d                                    # speed 1 from the left end
        assert ahead[ch, int(144 // 8) + rows // 2 - pr, int(x // 8) + cols // 2 - pc] == 1
        assert ahead[ch].sum() == (1 if x % 8 == 0 else 2)    # an 8 px enemy, no lift
    with pytest.raises(ValueError):
        GemEnv(levels=level, enemy_ahead=True)


def test_landmarks_never_read_mover_channels_as_the_gem():
    from rl.env import GemEnv
    from rl.places import wrap_places
    level = box_level([{'kind': 'enemy', 'from': [40, 144], 'to': [200, 144], 'size': [8, 8], 'speed': 1}],
                      spawn=(120, 136))
    for ahead in (False, True):
        env = wrap_places(GemEnv(levels=level, mover_view=True, coarse_view=True, enemy_ahead=ahead),
                          {'explore_map': True, 'landmarks': True})
        assert env._gem_ch == [2, 7] and env._door_ch == [3, 8]
