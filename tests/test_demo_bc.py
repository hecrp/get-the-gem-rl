"""Demonstrations played in some training environments, and the PPO imitation loss."""
import json
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope='module')
def demo_dir(tmp_path_factory):
    from rl.route_planner import demo_one
    out = tmp_path_factory.mktemp('demos')
    for seed in range(2):
        assert demo_one(('tiny', seed, str(out)))['outcome'] == 'won'
    return out


def test_replay_plays_the_demonstration_whatever_the_policy_presses(demo_dir):
    from rl.demo_start import DemoReplay, _level, load_demos
    from rl.env import GemEnv
    demos = load_demos(demo_dir)
    env = DemoReplay(GemEnv(levels=[_level('tiny', 0)]), demos, seed=0)
    _, info = env.reset()
    shown = [info['demo_action']]
    while True:
        _, _, term, trunc, info = env.step(0)           # ignored
        if term or trunc:
            break
        shown.append(info['demo_action'])
    assert env.unwrapped.game.is_won
    assert shown == list(env.actions)
    env.stop_replay()
    _, info = env.reset()
    assert info['demo_action'] == -1


def test_ppo_imitates_in_the_demo_environments_and_then_stops(tmp_path, monkeypatch, demo_dir):
    from rl import ppo
    monkeypatch.setattr(ppo, 'ROOT', tmp_path)
    args = ppo.parse_args(['--preset', 'tiny', '--num-levels', '4', '--eval-levels', '2',
                           '--demo-bc', str(demo_dir), '--demo-bc-envs', '2', '--demo-bc-coef', '1',
                           '--demo-bc-steps', '256', '--recurrent', '--sequence-length', '8',
                           '--total-steps', '384', '--num-envs', '4', '--num-steps', '32',
                           '--minibatches', '2', '--epochs', '1', '--eval-every', '0',
                           '--eval-episodes', '2', '--eval-envs', '2', '--log-every', '1',
                           '--device', 'cpu', '--threads', '1', '--env-workers', '2', '--name', 'bc'])
    ppo.train(args)
    rows = [json.loads(x) for x in (tmp_path / 'runs' / 'bc' / 'metrics.jsonl').read_text().splitlines()]
    assert [r['demo_bc_coef'] for r in rows] == [1.0, 0.5, 0.0]
    assert rows[0]['demo_bc_loss'] > 0 and 0 <= rows[0]['demo_bc_accuracy'] <= 1
    assert rows[2]['demo_bc_loss'] == 0          # the loss is off once the weight is 0


def test_demo_bc_weight_anneals():
    from types import SimpleNamespace
    from rl.ppo import demo_bc_weight
    on = SimpleNamespace(demo_bc='d', demo_bc_coef=0.5, demo_bc_steps=1000)
    assert [demo_bc_weight(on, n) for n in (0, 500, 1000)] == [0.5, 0.25, 0.0]
    assert demo_bc_weight(SimpleNamespace(demo_bc=None, demo_bc_coef=0.5, demo_bc_steps=0), 0) == 0.0


def test_demo_levels_come_from_the_training_source_when_it_holds_them(monkeypatch):
    import pcg
    from rl import demo_start

    class Source:
        preset, start_seed, num_levels, last_ref = 'rooms_mv_train', 100, 10, 'mine'

        def get(self, index):
            self.last_ref = 'demo'
            return ('level', index)

    def no_generation(*a):
        raise AssertionError('generated a level the source holds')
    monkeypatch.setattr(pcg, 'LevelDistribution', no_generation)
    source = Source()
    assert demo_start._level('rooms_mv_train', 104, source) == ('level', 4)
    assert source.last_ref == 'mine'
    import pytest
    with pytest.raises(AssertionError):
        demo_start._level('rooms_mv_train', 110, source)          # outside the source: generated
