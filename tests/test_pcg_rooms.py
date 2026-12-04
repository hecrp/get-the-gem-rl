"""Room-chain levels (pcg.rooms)."""
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pytest

from game.level import level_hash
from pcg import ALL_PRESETS, LevelDistribution, PRESETS_ROOMS, RoomsConfig, pcg_ref
from pcg.rooms import reachable


def test_same_seed_same_level_and_ref_round_trip():
    from rl.rollout import resolve_ref
    cfg = RoomsConfig(rooms=3)
    a, b = cfg.generate(4), cfg.generate(4)
    assert level_hash(a) == level_hash(b)
    assert level_hash(cfg.generate(5)) != level_hash(a)
    ref = pcg_ref(4, cfg, 'x')
    assert ref['kind'] == 'pcg_rooms'
    assert level_hash(resolve_ref(ref)) == level_hash(a)


def test_rooms_form_a_chain_of_enclosed_rooms():
    cfg = RoomsConfig(rooms=6)
    level = cfg.generate(11)
    rooms = level.metadata['rooms']
    assert len(rooms) == 6
    assert [r['exit'] for r in rooms][-1] == 'goal'
    for a, b in zip(rooms, rooms[1:]):
        (ac, ar, w, h), (bc, br, _, _) = a['box'], b['box']
        assert (bc - ac, br - ar) == ((w, 0) if a['exit'] == 'right' else (0, -h))
    tiles = level.to_dict()['tiles']
    assert all(ch == '#' for ch in tiles[0]) and all(ch == '#' for ch in tiles[-1])
    assert all(row[0] == '#' and row[-1] == '#' for row in tiles)   # enclosed: no falls
    for r in rooms:                                                  # entries inside their room
        c0, r0, w, h = r['box']
        x, y = r['entry']
        assert c0 * 8 < x < (c0 + w) * 8 and r0 * 8 < y < (r0 + h) * 8


@pytest.mark.parametrize('kw', [dict(rooms=3), dict(rooms=3, hazards=0.8, difficulty=0.9),
                                dict(rooms=3, hazards=0.0, difficulty=0.2, up=1.0)])
def test_levels_are_winnable(kw):
    cfg = RoomsConfig(**kw)
    for seed in range(3):
        assert reachable(cfg.generate(seed), None, node_limit=20000)


def test_config_is_validated():
    with pytest.raises(ValueError):
        RoomsConfig(rooms=0)
    with pytest.raises(ValueError):
        RoomsConfig(rooms=20)            # more than fits in 1920x1280 at 30x20 rooms
    with pytest.raises(ValueError):
        RoomsConfig(hazards=1.5)


def test_presets_and_distribution():
    assert set(PRESETS_ROOMS) <= set(ALL_PRESETS)
    d = LevelDistribution(PRESETS_ROOMS['rooms_1'], 100, 4)
    level = d.get(2)
    assert d.last_ref['kind'] == 'pcg_rooms' and d.last_ref['preset'] == 'rooms_1'
    assert len(level.metadata['rooms']) == 1


def _spike_room_level():
    from rl.env import room_of
    cfg = RoomsConfig(rooms=3, hazards=0.9, difficulty=0.6, win_condition='exit_with_gem')
    for seed in range(20):
        level = cfg.generate(seed)
        for h in level.hazards:
            i = room_of(level, h.x + h.w / 2, h.y + h.h / 2)
            if i >= 1:
                return level, h, i
    raise AssertionError('no spike outside the first room')


def _step_onto(env, spike):
    p = env.unwrapped.game.player
    p.x, p.y, p.vx, p.vy = spike.x + spike.w / 2 - p.w / 2, spike.y + spike.h / 2 - p.h, 0.0, 0.0
    return env.step(0)


def test_room_of_finds_each_entry_room():
    from rl.env import room_of
    level = RoomsConfig(rooms=6).generate(3)
    for i, room in enumerate(level.metadata['rooms']):
        x, feet = room['entry']
        assert room_of(level, x + 6, feet - 8) == i
    assert room_of(RoomsConfig(rooms=1).generate(0), -50, -50) == 0      # nearest room
    from pcg import PRESETS_V2
    assert room_of(PRESETS_V2['v2_30x20'].generate(1), 10, 10) is None


def test_room_respawn_puts_the_player_back_at_its_room_entry():
    from rl.env import GemEnv
    level, spike, i = _spike_room_level()
    env = GemEnv(level, respawn='room', death_penalty=0.25)
    env.reset(seed=0)
    game = env.unwrapped.game
    game._gem_collected = True                       # kept across a respawn
    before = game.step_count
    _, reward, term, trunc, info = _step_onto(env, spike)
    assert info['respawned'] and not term and not trunc
    assert reward == pytest.approx(-0.25)
    x, feet = level.metadata['rooms'][i]['entry']
    p = game.player
    assert (p.x, p.y + p.h) == (x, feet) and p.alive and p.grounded
    assert game.has_gem and game.step_count > before
    _, _, term, _, info = env.step(0)                # plays on from the entry
    assert not term and not info['respawned']


def test_without_room_respawn_a_death_ends_the_episode():
    from rl.env import GemEnv
    level, spike, _ = _spike_room_level()
    env = GemEnv(level)
    env.reset(seed=0)
    _, _, term, _, info = _step_onto(env, spike)
    assert term and not info['respawned'] and env.unwrapped.game.is_dead
    with pytest.raises(ValueError):
        GemEnv(level, respawn='back')


def test_rooms_space_draws_per_seed_and_round_trips():
    import json
    from pcg import RoomsSpace
    from rl.rollout import resolve_ref
    space = ALL_PRESETS['rooms_train']
    assert isinstance(space, RoomsSpace)
    assert {space.draw(s).rooms for s in range(40)} == set(range(1, 9))
    level = space.generate(7)
    assert len(level.metadata['rooms']) == space.draw(7).rooms
    ref = json.loads(json.dumps(pcg_ref(7, space, 'rooms_train')))
    assert level_hash(resolve_ref(ref)) == level_hash(level)
    same = RoomsConfig(rooms=space.draw(7).rooms, name='rooms_train')
    assert level.max_steps == 2 * same.generate(7).max_steps          # clock x2, same layout
    assert 'clock' not in RoomsConfig().to_dict()                     # earlier refs unchanged
    with pytest.raises(ValueError):
        RoomsSpace(rooms=(5, 2))


def test_rooms_space_falls_back_to_fewer_rooms_when_a_chain_cannot_be_built(monkeypatch):
    from pcg.rooms import GenerationError, RoomsSpace
    built = RoomsConfig.generate

    def fails_above_two(self, seed, physics=None):
        if self.rooms > 2:
            raise GenerationError('test')
        return built(self, seed, physics)

    monkeypatch.setattr(RoomsConfig, 'generate', fails_above_two)
    space = RoomsSpace(rooms=(4, 4))
    assert len(space.generate(3).metadata['rooms']) == 2
    monkeypatch.setattr(RoomsConfig, 'generate', lambda self, seed, physics=None: (_ for _ in ()).throw(GenerationError('x')))
    with pytest.raises(GenerationError):
        space.generate(3)


def test_fixed_size_levels_keep_their_layout():
    # Level caches and refs of the fixed-size presets depend on this layout.
    assert level_hash(RoomsConfig(rooms=3).generate(4)) == \
        'sha256:bbea53985e31fb2134b4978d67f7cb4c41cc9c1263e574558d71e3d2ae82f94e'


@pytest.fixture(scope='module')
def varying():
    return RoomsConfig(rooms=4, min_w=18, min_h=12), RoomsConfig(rooms=4, min_w=18, min_h=12).generate(3)


def test_rooms_of_varying_size_sit_in_their_cells_with_dark_rock_around(varying):
    cfg, level = varying
    rows = level.tiles
    rooms = level.metadata['rooms']
    assert len({tuple(r['box'][2:]) for r in rooms}) > 1
    for room in rooms:
        c0, r0, w, h = room['box']
        x0, y0, cw, ch = room['cell']
        assert (cw, ch) == (cfg.room_w, cfg.room_h)
        assert cfg.min_w <= w and cfg.min_h <= h
        assert x0 <= c0 and c0 + w <= x0 + cw and y0 <= r0 and r0 + h <= y0 + ch
    dark = level.metadata['dark']
    assert dark
    for x, y, w, h in dark:                              # deep rock: solid, solid all around
        for r in range(y // 8, (y + h) // 8):
            for c in range(x // 8, (x + w) // 8):
                for rr in range(max(r - 1, 0), min(r + 1, len(rows) - 1) + 1):
                    for cc in range(max(c - 1, 0), min(c + 1, len(rows[0]) - 1) + 1):
                        assert rows[rr][cc] == '#'
    assert reachable(level, node_limit=4000)
    ref = pcg_ref(3, cfg, 'x')
    assert ref['config']['min_w'] == 18
    from rl.rollout import resolve_ref
    assert level_hash(resolve_ref(ref)) == level_hash(level)


def test_the_camera_stays_on_the_current_room(varying):
    from game.camera import room_viewport, viewport
    _, level = varying
    rooms = level.metadata['rooms']
    for room in rooms:
        x, feet = room['entry']
        vp = room_viewport(level, x, feet - 16)
        c0, r0, w, h = room['cell']
        assert (vp.x, vp.y, vp.w, vp.h) == (c0 * 8, r0 * 8, 240, 160)
    other = LevelDistribution(ALL_PRESETS['tiny'], 1).get(0)
    assert room_viewport(other, 10, 10) is None
    assert viewport(other, 10, 10) is not None


def test_varying_size_is_validated():
    with pytest.raises(ValueError):
        RoomsConfig(min_w=18)
    with pytest.raises(ValueError):
        RoomsConfig(min_w=10, min_h=12)
    assert 'min_w' not in RoomsConfig().to_dict()


@pytest.fixture(scope='module')
def with_movers():
    cfg = RoomsConfig(rooms=4, min_w=18, min_h=12, hazards=0.5, enemies=1.0, lifts=1.0)
    return cfg, cfg.generate(3)


def test_rooms_get_enemies_and_lifts_on_an_exact_common_period(with_movers):
    from pcg.rooms import MOVER_PERIOD
    cfg, level = with_movers
    kinds = [m.kind for m in level.movers]
    assert 'enemy' in kinds and 'lift' in kinds
    stats = level.metadata['stats']
    assert (stats['enemies'], stats['lifts']) == (kinds.count('enemy'), kinds.count('lift'))
    for m in level.movers:
        assert m.period() and MOVER_PERIOD % m.period() == 0
        for t in range(0, m.period(), 7):
            x, y = m.at(t)
            assert x * 4 == int(x * 4) and y * 4 == int(y * 4)       # exact in floating point
    assert level.max_steps > RoomsConfig(rooms=4, min_w=18, min_h=12, hazards=0.5).generate(3).max_steps \
        or stats['enemies'] + stats['lifts'] == 0
    ref = pcg_ref(3, cfg, "x")
    assert ref['config']['enemies'] == 1.0
    from rl.rollout import resolve_ref
    assert level_hash(resolve_ref(ref)) == level_hash(level)
    from game.level import Level
    assert level_hash(Level.from_dict(level.to_dict())) == level_hash(level)


def test_waiting_at_a_room_entry_is_always_safe(with_movers):
    # The simulated check starts every room at step 0; a player arriving at any
    # other time can wait at the entry until the movers repeat.
    from game import Game
    from pcg.rooms import MOVER_PERIOD
    _, level = with_movers
    for start in (0, 101):
        for room in level.metadata['rooms']:
            game = Game(level, max_steps=None)
            game.reset()
            x, feet = room['entry']
            game.player.x, game.player.y = float(x), float(feet - game.player.h)
            game.step_count = start
            for _ in range(MOVER_PERIOD):
                game.step(0)
            assert game.player.alive


def test_movers_are_off_by_default_and_validated():
    assert 'enemies' not in RoomsConfig().to_dict() and 'lifts' not in RoomsConfig().to_dict()
    assert not RoomsConfig(rooms=2, min_w=18, min_h=12).generate(1).movers
    with pytest.raises(ValueError):
        RoomsConfig(enemies=1.5)
    space = ALL_PRESETS['rooms_mv_train']
    assert 'enemies' in space.to_dict() and 'enemies' not in ALL_PRESETS['rooms_var_train'].to_dict()
    assert len({space.draw(s).enemies for s in range(20)}) > 1
