"""Death diagnosis, recovery demonstrations (DAgger on deaths) and the risk dial."""
import json
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pytest

torch = pytest.importorskip("torch")


def _enemy_level(seed=3):
    from pcg.rooms import RoomsConfig
    return RoomsConfig(rooms=2, min_w=18, min_h=12, hazards=0.5, enemies=1.0, lifts=1.0).generate(seed)


def test_replay_matches_the_environment_and_the_planner_wins_from_part_way():
    from rl.death_recovery import plan_from, replay
    from rl.env import GemEnv
    from rl.route_planner import solve
    level = _enemy_level()
    actions = solve(level)['actions']
    env = GemEnv(levels=[level])
    env.reset(seed=5, options={'level': level})
    for a in actions[:20]:
        env.step(a)
    game = replay(level, 5, actions[:20])
    g = env.unwrapped.game
    assert (game.player.x, game.player.y, game.step_count) == (g.player.x, g.player.y, g.step_count)
    rest = plan_from(level, 5, actions[:20], budget=6000)
    assert rest and replay(level, 5, actions[:20] + rest).is_won


def test_death_cause_and_enemy_view():
    from game import Game
    from rl.death_recovery import death_cause, in_view
    level = _enemy_level()
    enemy = next(m for m in level.movers if m.kind == 'enemy')
    x, y = enemy.at(0)
    assert in_view(enemy, 0, (x, y), (31, 21))
    assert not in_view(enemy, 0, (x + 40 * 8, y), (31, 21))
    game = Game(level)
    game.player.y = level.height + 1
    assert death_cause(game) == ('fall', None)


def test_recovery_demos_label_only_the_planners_part():
    from rl.demo_start import DemoReplay
    from rl.env import GemEnv
    from rl.route_planner import solve
    level = _enemy_level()
    actions = solve(level)['actions']
    demo = dict(preset='p', seed=0, reset_seed=0, actions=actions, label_from=3, outcome='won')
    env = DemoReplay(GemEnv(levels=[level]), [demo])
    env.levels[('p', 0)] = level
    _, info = env.reset()
    shown = [info['demo_action']]
    while True:
        _, _, term, trunc, info = env.step(0)
        if term or trunc:
            break
        shown.append(info['demo_action'])
    assert shown[:3] == [-2, -2, -2] and shown[3:] == list(actions[3:len(shown)])
    assert env.unwrapped.game.is_won


def test_risk_dial_sets_the_death_cost_and_shows_the_dial():
    from rl.env import GemEnv
    from rl.risk_dial import DIAL_SLOT, RiskDial
    level = _enemy_level()
    env = RiskDial(GemEnv(levels=[level], goal_vector=False), 3.0, (0.0, 0.5, 1.0), seed=1)
    seen = set()
    for _ in range(12):
        obs, info = env.reset(seed=0)
        assert obs['vec'][DIAL_SLOT] == info['risk_dial'] == env.dial
        assert env.unwrapped.death_penalty == 3.0 * env.dial
        obs, *_ = env.step(0)
        assert obs['vec'][DIAL_SLOT] == env.dial
        seen.add(env.dial)
    assert seen == {0.0, 0.5, 1.0}
    fixed = RiskDial(GemEnv(levels=[level], goal_vector=False), 3.0, (0.0, 1.0), fixed=0.25)
    obs, _ = fixed.reset(seed=0)
    assert obs['vec'][DIAL_SLOT] == 0.25 and fixed.unwrapped.death_penalty == 0.75


def test_ppo_trains_with_the_risk_dial_and_room_respawn(tmp_path, monkeypatch):
    from rl import ppo
    monkeypatch.setattr(ppo, 'ROOT', tmp_path)
    args = ppo.parse_args(['--preset', 'rooms_mv_4', '--num-levels', '4', '--eval-levels', '2',
                           '--no-goal-vector', '--mover-view', '--room-respawn', '--step-penalty', '0.001',
                           '--risk-dial', '3', '--recurrent', '--sequence-length', '8',
                           '--total-steps', '128', '--num-envs', '2', '--num-steps', '32',
                           '--minibatches', '2', '--epochs', '1', '--eval-every', '0',
                           '--eval-episodes', '2', '--eval-envs', '2', '--log-every', '1',
                           '--device', 'cpu', '--threads', '1', '--name', 'dial'])
    ppo.train(args)
    cfg = json.loads((tmp_path / 'runs' / 'dial' / 'config.json').read_text())
    assert cfg['risk_dial'] == 3 and cfg['room_respawn']
    with pytest.raises(SystemExit):
        ppo.parse_args(['--preset', 'tiny', '--risk-dial', '3'])


def test_demo_weights_draw_each_folder_by_its_share(tmp_path):
    from rl.demo_start import DemoReplay, load_demos
    from rl.env import GemEnv
    from rl.route_planner import solve
    level = _enemy_level()
    actions = solve(level)['actions']
    for folder, count in (('routes', 6), ('recovery', 2)):
        (tmp_path / folder).mkdir()
        for i in range(count):
            demo = dict(preset='p', seed=i, reset_seed=0, actions=actions, outcome='won', kind=folder)
            (tmp_path / folder / f'{i}.json').write_text(json.dumps(demo))
    folders = [tmp_path / 'routes', tmp_path / 'recovery']
    assert all('draw' not in d for d in load_demos(folders))
    demos = load_demos(folders, [0.25, 0.75])
    assert abs(sum(d['draw'] for d in demos) - 1) < 1e-9
    env = DemoReplay(GemEnv(levels=[level]), demos, seed=0)
    for i in range(6):
        env.levels[('p', i)] = level
    kinds = []
    for _ in range(400):
        env.reset()
        kinds.append(next(d['kind'] for d in demos if d['actions'] is env.actions))
    assert 0.65 < kinds.count('recovery') / len(kinds) < 0.85
    with pytest.raises(ValueError):
        load_demos(folders, [1.0])


def test_ppo_checks_the_demo_weights():
    from rl import ppo
    base = ['--preset', 'tiny', '--demo-bc', 'a', 'b']
    assert ppo.parse_args(base + ['--demo-bc-weights', '1', '2']).demo_bc_weights == [1.0, 2.0]
    for bad in (['--demo-bc-weights', '1'], ['--demo-bc-weights', '0', '0'], ['--demo-bc-weights', '-1', '2']):
        with pytest.raises(SystemExit):
            ppo.parse_args(base + bad)
