"""Engine and rl additions of the race (spec 14: E-6 to E-9)."""
import hashlib
import json
import os
import random
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pytest

from game import Game, Level
from game.level import level_hash
from game.replay import reference_replays, rle_encode, simulate, simulate_replay
from game.rules import RoomTimes, restart_keep_clock

ROOT = Path(__file__).resolve().parents[1]
# sha256 over every field of ``simulate`` on the reference solutions, computed
# with the engine as it was before ``respawn`` existed (commit 63c789c).
GOLDEN = '376982c7da4aac292c840e904e1743ea7446257d8d8bdbfd903c68c6f2433456'


def _level(seed=3):
    from pcg.rooms import RoomsConfig
    return RoomsConfig(rooms=2, min_w=18, min_h=12, hazards=0.5, enemies=1.0,
                       lifts=1.0).generate(seed)


# -- E-6 -------------------------------------------------------------------------

def test_restart_keeps_the_clock_and_the_rng_and_nothing_else():
    level = _level()
    game = Game(level)
    for _ in range(40):
        game.step(2)
    game._gem_collected = game._exit_open = True
    game.player.y = level.height + 10
    game.step(0)
    assert game.is_dead
    dead = game.save_state()
    restart_keep_clock(game)
    fresh = Game(level).save_state()
    from dataclasses import replace
    assert game.save_state() == replace(fresh, step_count=dead.step_count,
                                        rng_state=dead.rng_state)


def test_the_training_env_uses_the_same_rule():
    from rl.env import respawn_at_start
    level = _level()
    a, b = Game(level), Game(level)
    for game in (a, b):
        for _ in range(25):
            game.step(5)
        game.player.y = level.height + 10
        game.step(0)
    assert respawn_at_start(a) is True
    restart_keep_clock(b)
    assert a.save_state() == b.save_state()


# -- E-7 -------------------------------------------------------------------------

def test_simulate_without_respawn_is_bit_for_bit_what_it_was():
    digest = hashlib.sha256()
    for rec in reference_replays(ROOT / 'levels' / 'solutions'):
        level = Level.from_json(ROOT / 'levels' / f"level_{rec['n']:03d}.json")
        t = simulate(level, rec['actions'])
        digest.update(repr((t.xy, t.flags, t.events, t.engine_steps, t.env_steps, t.result,
                            t.end_reason, t.gem_step, t.win_step, t.death_xy, t.final_state,
                            t.outcome())).encode())
        assert t.deaths is None and t.room_frames is None
    assert digest.hexdigest() == GOLDEN


def _random_actions(seed, n):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        out += [rng.choice([1, 2, 2, 2, 3, 4, 5, 5])] * rng.randint(1, 8)
    return out[:n]


def test_respawn_start_is_the_game_the_env_plays_frame_by_frame():
    from rl.env import GemEnv
    deaths_seen = 0
    for seed in range(1, 6):
        level = _level(seed)
        env = GemEnv(levels=[level], respawn='start')
        env.reset(seed=0, options={'level': level})
        game = env.unwrapped.game
        xy = [game.player.x, game.player.y]
        step = game.step

        def recording(action, step=step, game=game):
            result = step(action)
            xy.extend((game.player.x, game.player.y))
            return result
        game.step = recording
        taken, deaths = [], 0
        for action in _random_actions(seed, 450):
            _, _, term, trunc, info = env.step(action)
            taken.append(action)
            deaths += bool(info.get('respawned'))
            if term or trunc:
                break
        t = simulate(level, rle_encode(taken), frame_skip=env.unwrapped.frame_skip,
                     respawn='start')
        assert list(t.xy) == xy
        assert (t.deaths, t.engine_steps) == (deaths, game.step_count)
        assert t.final_state == game.get_state()
        assert [e['type'] for e in t.events].count('death') == deaths
        deaths_seen += deaths
    assert deaths_seen > 0                      # the rule was actually exercised


def test_replays_carry_the_rule_and_room_times():
    level = _level()
    actions = rle_encode(_random_actions(1, 450))
    plain = simulate_replay({'actions': actions, 'env': {'frame_skip': 4}}, level)
    restarted = simulate_replay({'actions': actions,
                                 'env': {'frame_skip': 4, 'respawn': 'start'}}, level)
    assert plain.deaths is None and 'deaths' not in plain.outcome()
    assert restarted.outcome()['deaths'] == restarted.deaths
    assert restarted.room_frames[0] == 0 and len(restarted.room_frames) == 2
    with pytest.raises(ValueError):
        simulate(level, actions, respawn='back')


def test_room_times_ignore_the_dead():
    level = _level()
    game = Game(level)
    times = RoomTimes(game)
    assert times.frames == [0, None] and times.reached == 1
    game.player.alive = False
    game.player.x = level.width - 20
    assert times.observe(game) is None and times.frames == [0, None]


@pytest.mark.slow
def test_pool_ghosts_conform_on_hard_maps():
    """M13a: on 50 maps of rooms_mv_8_hard the engine alone reproduces the
    network's episode as ``rl.expert_iteration`` recorded it."""
    from rl.ghosts import check_episode, load_level
    out = ROOT / 'runs' / 'race'
    paths = sorted((out / 'ghosts' / 'ft_s12').glob('rooms_mv_8_hard_*.json'))
    if len(paths) < 50:
        pytest.skip('needs 50 ghosts of rooms_mv_8_hard in runs/race (python -m rl.ghosts)')
    for path in paths[:50]:
        ghost = json.loads(path.read_text())
        level = load_level(out, ghost['level_hash'].split(':', 1)[1])
        assert level is not None and level_hash(level) == ghost['level_hash']
        assert check_episode(level, ghost) == [], path.name


# -- E-8 and E-9 -----------------------------------------------------------------

@pytest.fixture(scope='module')
def model(tmp_path_factory):
    """An untrained recurrent network with the observation of the race ghost."""
    torch = pytest.importorskip('torch')
    from rl import ppo
    from rl.ppo import make_vec_env
    from rl.v2_diagnosis import Agent
    args = ppo.parse_args(['--preset', 'tiny', '--recurrent', '--mover-view', '--enemy-ahead',
                           '--start-respawn'])
    torch.manual_seed(1)
    level = _level()
    vec = make_vec_env([level], 1, args)
    space = vec.single_observation_space
    agent = Agent(space['grid'].shape, space['vec'].shape[0], 6, recurrent=args.recurrent,
                  compact=args.compact_encoder)
    vec.close()
    folder = tmp_path_factory.mktemp('model')
    (folder / 'config.json').write_text(json.dumps(vars(args)))
    torch.save({'model': agent.state_dict()}, folder / 'model.pt')
    return folder


def test_saving_actions_changes_nothing_else_in_the_row(model):
    from rl.expert_iteration import evaluate_episode
    level = _level()
    job = (str(model), 'rooms_mv_4', 5, None, 1.0, 'start', 1.0, None)
    plain = evaluate_episode(job, level=level)
    saved = evaluate_episode(job + (True,), level=level)
    assert set(saved) - set(plain) == {'actions', 'frame_skip', 'room_frames'}
    assert {k: saved[k] for k in plain} == plain
    t = simulate(level, saved['actions'], frame_skip=saved['frame_skip'], respawn='start')
    assert (t.result, t.engine_steps, t.deaths, t.gem_step, list(t.room_frames)) == (
        saved['outcome'], saved['frames'], saved['deaths'], saved['gem_frame'],
        saved['room_frames'])


def test_ghosts_are_verified_resumable_and_record_unbuildable_maps(model, tmp_path, monkeypatch):
    import rl.ladder
    from pcg.rooms import GenerationError
    from rl import ghosts
    level = _level()
    built = []

    def level_for(preset, seed):
        built.append(seed)
        if seed == 77000001:
            raise GenerationError('no chain of rooms')
        return level
    monkeypatch.setattr(rl.ladder, 'level_for', level_for)
    out = tmp_path / 'race'
    argv = ['--model', str(model), '--model-id', 'tiny', '--presets', 'rooms_mv_4', '--num', '2',
            '--workers', '1', '--out', str(out)]
    assert ghosts.main(argv) == 0
    path = out / 'ghosts' / 'tiny' / 'rooms_mv_4_77000000.json'
    ghost = json.loads(path.read_text())
    assert ghost['verified'] and ghost['level_hash'] == level_hash(level)
    assert ghosts.check_episode(level, ghost) == []
    assert json.loads((out / 'models.json').read_text())['default'] == 'tiny'
    lines = (out / 'unbuildable.jsonl').read_text().splitlines()
    assert [json.loads(x)['seed'] for x in lines] == [77000001]

    built.clear()
    before = path.stat().st_mtime_ns
    summary = ghosts.run(ghosts.parse_args(argv))
    assert summary['already_done'] == 2 and summary['maps'] == 0
    assert built == [] and path.stat().st_mtime_ns == before

    # a cached level whose content no longer matches its name is not used
    cached = out / 'levels' / f"{ghost['level_hash'].split(':')[1]}.json"
    data = json.loads(cached.read_text())
    data['max_steps'] += 1
    cached.write_text(json.dumps(data))
    assert ghosts.load_level(out, cached.stem) is None
