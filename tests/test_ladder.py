"""Evaluation ladder: generator knob variants and the respawn rule."""
import json
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pytest

from game.level import level_hash
from pcg import ALL_PRESETS, LevelDistribution
from rl.ladder import RUNGS, level_for

torch = pytest.importorskip("torch")


def test_a_variant_keeps_the_draw_and_changes_only_the_knob():
    space = ALL_PRESETS['v2_large']
    seed = 70
    plain = LevelDistribution(space, seed).get(0)
    drawn = space.draw(seed, plain.metadata['generator'].get('redraw', 0))
    assert level_hash(space.variant(seed, thick=drawn.thick)) == level_hash(plain)
    floor = space.variant(seed, start='floor', door='spawn')
    meta = floor.metadata['generator']['config']
    assert (meta['start'], meta['door'], meta['difficulty']) == ('floor', 'spawn', drawn.difficulty)


def test_rungs_resolve_to_levels():
    assert all(base in ALL_PRESETS for base, _ in RUNGS.values())
    assert level_hash(level_for('tiny', 5)) == level_hash(LevelDistribution(ALL_PRESETS['tiny'], 5).get(0))


def test_respawn_keeps_playing_after_a_death(tmp_path, monkeypatch):
    from rl import ppo
    from rl.expert_iteration import evaluate_episode
    monkeypatch.setattr(ppo, 'ROOT', tmp_path)
    args = ppo.parse_args(['--preset', 'small', '--num-levels', '4', '--total-steps', '600',
                           '--num-envs', '2', '--num-steps', '150', '--minibatches', '1', '--epochs', '1',
                           '--eval-every', '0', '--device', 'cpu', '--threads', '1', '--name', 'r',
                           '--death-penalty', '0'])
    ppo.train(args)
    run = tmp_path / 'runs' / 'r'
    for name in ('plain', 'again', 'respawn'):
        (tmp_path / name).mkdir()
    rows = []
    for seed in range(20):
        plain = evaluate_episode((str(run), 'small', seed, str(tmp_path / 'plain'), 1.0, False))
        again = evaluate_episode((str(run), 'small', seed, str(tmp_path / 'again'), 1.0, False))
        respawn = evaluate_episode((str(run), 'small', seed, str(tmp_path / 'respawn'), 1.0, True))
        assert (plain['outcome'], plain['frames']) == (again['outcome'], again['frames'])
        assert respawn['outcome'] not in ('hazard', 'fall') or respawn['deaths'] >= 1
        rows.append((plain, respawn))
    died = [(p, r) for p, r in rows if p['outcome'] in ('hazard', 'fall')]
    assert died and all(r['deaths'] >= 1 and r['frames'] > p['frames'] for p, r in died)
    assert all(json.loads((tmp_path / 'respawn' / f"small_{r['seed']}.json").read_text()) == r for _, r in rows)


def test_an_unbuildable_variant_is_recorded_not_raised(tmp_path, monkeypatch):
    from pcg.generator_v2 import GenerationError
    from rl import expert_iteration

    def fail(run, preset, seed, dial=None):
        raise GenerationError('no valid level')
    monkeypatch.setattr(expert_iteration, '_setup', fail)
    row = expert_iteration.evaluate_episode(('run', 'v2_huge.easy_jumps', 3, str(tmp_path)))
    assert row['outcome'] == 'unbuildable' and (tmp_path / 'v2_huge.easy_jumps_3.json').exists()
