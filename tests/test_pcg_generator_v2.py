"""Generator v2: varied configs per seed, alongside an untouched v1."""
import pytest

from pcg import (ALL_PRESETS, PRESETS, PRESETS_V2, GenConfig, GenConfigV2, LevelDistribution,
                 VariedSpace, generate_level, generate_level_v2, resolve_ref_v2)
from pcg.generator_v2 import GENERATOR_VERSION, config_from_dict
from tools.solve_level import solve

SEEDS = range(3_000_000, 3_000_030)


@pytest.fixture(scope='module')
def large_levels():
    space = PRESETS_V2['v2_large']
    return [space.generate(s) for s in SEEDS]


def test_v1_presets_stay_v1_and_unchanged():
    assert set(PRESETS) == {'tiny', 'small', 'wide', 'tall', 'large', 'huge'}
    assert all(isinstance(c, GenConfig) for c in PRESETS.values())
    from pcg import PRESETS_ROOMS
    assert set(ALL_PRESETS) == set(PRESETS) | set(PRESETS_V2) | set(PRESETS_ROOMS)
    d = LevelDistribution(PRESETS['small'], 0, 5)
    assert d.get(2) == generate_level(2, PRESETS['small'])
    assert d.last_ref['kind'] == 'pcg' and d.last_ref['generator_version'] == 1


def test_same_seed_gives_the_same_level_and_config():
    space = PRESETS_V2['v2_mixed']
    assert space.draw(11) == space.draw(11)
    assert space.generate(11) == space.generate(11)
    assert space.generate(11) != space.generate(12)
    cfg = GenConfigV2(cols=120, rows=80, branches=0.2, thick=0.4, start='ledge', door='route')
    assert generate_level_v2(5, cfg) == generate_level_v2(5, cfg)


def test_refs_round_trip_through_the_distribution():
    d = LevelDistribution(PRESETS_V2['v2_large'], 1_000_000, 50)
    level = d.get(7)
    ref = d.last_ref
    assert ref['kind'] == 'pcg_v2' and ref['preset'] == 'v2_large'
    assert ref['generator_version'] == GENERATOR_VERSION and ref['seed'] == 1_000_007
    assert resolve_ref_v2(ref) == level
    from rl.rollout import resolve_ref
    assert resolve_ref(ref) == level
    cfg = GenConfigV2(cols=90, rows=40, ledge_w=(3, 5), hazards=0.2)
    assert config_from_dict(cfg.ref(3)['config']) == cfg
    assert resolve_ref_v2(cfg.ref(3)) == generate_level_v2(3, cfg)


def test_metadata_records_the_drawn_config(large_levels):
    space = PRESETS_V2['v2_large']
    for seed, level in zip(SEEDS, large_levels):
        gen = level.metadata['generator']
        assert gen['version'] == GENERATOR_VERSION and gen['seed'] == seed
        assert gen['config'] == space.draw(seed, gen['redraw']).to_dict()
        assert level.name == f'gen-v2-{seed}'


def test_the_space_actually_varies(large_levels):
    configs = [lv.metadata['generator']['config'] for lv in large_levels]
    assert len({c['difficulty'] for c in configs}) >= 5
    assert len({tuple(c['ledge_w']) for c in configs}) >= 3
    assert {c['start'] for c in configs} == {'floor', 'ledge'}
    stats = [lv.metadata['stats'] for lv in large_levels]
    assert sum(s['branches'] for s in stats) > 0
    assert sum(s['thick_ledges'] for s in stats) > 0
    assert any(lv.metadata['door_waypoint'] > 0 for lv in large_levels)
    # An elevated start puts spawn and door above the floor.
    floor_y = large_levels[0].height - 2 * 8 - 16
    assert any(lv.player_spawn[1] < floor_y for lv in large_levels)
    mixed = PRESETS_V2['v2_mixed']
    assert len({(lv.width, lv.height) for lv in (mixed.generate(s) for s in range(12))}) >= 3


def test_door_on_the_route_sits_on_a_route_ledge():
    cfg = GenConfigV2(cols=120, rows=80, difficulty=0.5, door='route')
    for seed in range(6):
        level = generate_level_v2(seed, cfg)
        k = level.metadata['door_waypoint']
        if k == 0:
            continue
        r, c0, c1 = level.metadata['waypoints'][k - 1]
        e = level.exit
        assert e.y + e.h == r * 8 and c0 * 8 <= e.x < (c1 + 1) * 8
        assert abs(e.x - level.player_spawn[0]) + abs(e.y - level.player_spawn[1]) > 8
        return
    pytest.fail('no seed put the door on the route')


def test_thick_ledges_hang_below_their_walking_surface():
    cfg = GenConfigV2(cols=120, rows=80, thick=1.0)
    level = generate_level_v2(1, cfg)
    assert level.metadata['stats']['thick_ledges'] > 0
    rows = level.tiles
    deep = sum(1 for r, c0, _ in level.metadata['waypoints']
               if rows[r][c0] == '#' and r + 1 < len(rows) and rows[r + 1][c0] == '#')
    assert deep > 0


@pytest.mark.parametrize('index', [0, 4, 9, 13, 21])
def test_varied_levels_are_solvable(large_levels, index):
    sequence, _ = solve(large_levels[index], k=3)
    assert sequence is not None


def test_config_validation():
    with pytest.raises(ValueError):
        GenConfigV2(start='roof')
    with pytest.raises(ValueError):
        GenConfigV2(door='anywhere')
    with pytest.raises(ValueError):
        GenConfigV2(ledge_w=(2, 4))
    with pytest.raises(ValueError):
        GenConfigV2(branches=1.5)
    with pytest.raises(ValueError):
        VariedSpace(sizes=((100, 80),))


def test_ppo_trains_on_a_v2_preset(tmp_path):
    from rl.ppo import parse_args, train
    args = parse_args(['--preset', 'v2_large', '--num-levels', '0', '--no-goal-vector',
                       '--odometry', '--breadcrumbs', '--explore-map', '--coarse-view',
                       '--place-coef', '0.02', '--total-steps', '512', '--num-envs', '4',
                       '--num-steps', '64', '--minibatches', '2', '--epochs', '1',
                       '--eval-episodes', '2', '--eval-envs', '2', '--threads', '1',
                       '--device', 'cpu', '--runs-dir', str(tmp_path), '--name', 'v2'])
    train(args)
    assert (tmp_path / 'v2' / 'eval.json').exists()


def test_floor_return_is_opt_in_and_leaves_old_levels_alone():
    from pcg.generator_v2 import GenConfigV2, VariedSpace
    assert 'floor_return' not in GenConfigV2().to_dict()
    assert 'floor_return' not in VariedSpace().to_dict()
    assert GenConfigV2(floor_return=True).to_dict()['floor_return'] is True
    assert VariedSpace(floor_return=True).draw(5).floor_return is True


def test_floor_return_gives_a_way_up_from_the_floor():
    from game import Game
    from pcg.generator_v2 import GenConfigV2, generate_level_v2
    from rl.timeout_analysis import _reachable
    level = generate_level_v2(11, GenConfigV2(cols=120, rows=80, start='ledge', difficulty=0.6,
                                               floor_return=True))
    chain = level.metadata['floor_return']
    floor = level.height // 8 - 2
    assert not chain or chain[-1][0] >= floor - 4      # empty: a path ledge was already in reach
    rows = level.tiles
    col = next(c for c in range(2, level.width // 8 - 3)
               if rows[floor][c] == rows[floor][c + 1] == '#'
               and all(rows[r][k] == '.' for r in (floor - 2, floor - 1) for k in (c, c + 1)))
    game = Game(level, max_steps=None)
    p = game.player
    p.x, p.y, p.vx, p.vy, p.grounded = col * 8.0, floor * 8.0 - p.h, 0.0, 0.0, True
    ok, _ = _reachable(level, game.save_state(), 20000)
    assert ok is True


def test_v2_huge_easy_draws_the_base_rung_configs():
    space = PRESETS_V2['v2_huge_easy']
    for seed in range(20):
        c = space.draw(seed)
        assert (c.cols, c.rows) == (240, 160)
        assert (c.hazards, c.branches, c.thick, c.start, c.door) == (0.0, 0.0, 0.0, 'floor', 'spawn')
