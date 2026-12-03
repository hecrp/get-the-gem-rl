import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from pcg import PRESETS, generate_level
from rl.subgoals import collect, demo, visible_target


def test_demo_replays_with_wrapper_clock():
    level = generate_level(0, PRESETS['large'])
    actions, targets = demo(level)
    assert targets[-1][:2] == (len(actions), 'door')
    assert [kind for _, kind, *_ in targets].count('gem') == 1
    assert all(a[0] < b[0] for a, b in zip(targets, targets[1:]))
    data = []
    collect(level, (actions, targets), data)
    assert len(data) == len(actions)


def test_selector_projects_onto_visible_support():
    grid = np.zeros((5, 21, 31), dtype=np.uint8)
    grid[0, 11, 20] = 1
    obs = dict(grid=grid, vec=np.zeros(12, dtype=np.float32))
    point = visible_target(obs, np.array([-1., -1.]))
    np.testing.assert_allclose(point, [5.5*8/120, 0.])


def test_recovery_demonstration_keeps_the_snapshot_clock():
    from dataclasses import replace

    from game import Game
    from rl.recovery import replan
    from rl.subgoals import landmarks

    level = generate_level(0, PRESETS['large'])
    actions, targets = demo(level)
    game = Game(level)
    for action in actions[:16]:
        for _ in range(4):
            game.step(action)
    snapshot = game.save_state()
    assert landmarks(level, actions[16:], snapshot)[-1][0] == len(actions) - 16
    assert landmarks(level, actions[16:], replace(snapshot, step_count=game.max_steps - 4)) == []
    revised_actions, revised_targets, _ = replan(level, snapshot)
    assert revised_targets[-1][:2] == (len(revised_actions), 'door')


def test_rescue_reaches_pending_landing_under_level_clock():
    from dataclasses import replace

    from game import Game
    from rl.rescue import rescue_actions
    from rl.subgoals import land_target_reached

    level = generate_level(0, PRESETS['large'])
    actions, targets = demo(level)
    step, kind, x, y = next(target for target in targets if target[1] == 'land')
    game = Game(level)
    for action in actions[:max(0, step - 4)]:
        for _ in range(4):
            game.step(action)
    snapshot = game.save_state()
    target = (step, kind, x, y)
    plan = rescue_actions(level, snapshot, target)
    assert 0 < len(plan) <= 32
    for action in plan:
        for _ in range(4):
            game.step(action)
    assert land_target_reached(game.player, target)
    expiring = replace(snapshot, step_count=game.max_steps - 1)
    assert rescue_actions(level, expiring, target) == ()
