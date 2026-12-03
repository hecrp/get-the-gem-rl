"""The DAgger teacher labels states of a game someone else drives."""
from game import Game
from pcg import PRESETS, generate_level
from rl.oracle_dagger import Teacher


def _drive(level, override=None):
    game = Game(level)
    teacher = Teacher(game, frame_skip=4)
    n = 0
    while not game.is_done and n < 4000:
        a = teacher.label()
        a = 0 if a is None else a
        if override and n in override:
            a = override[n]
        for _ in range(4):
            game.step(a)
            if game.is_done:
                break
        teacher.advance(a)
        n += 1
    return game, teacher


def test_following_the_labels_wins():
    game, _ = _drive(generate_level(3, PRESETS['large']))
    assert game.is_won


def test_a_deviation_drops_the_plan_and_the_teacher_recovers():
    level = generate_level(3, PRESETS['large'])
    _, calm = _drive(level)
    game, pushed = _drive(level, override={5: 1, 6: 1, 7: 2, 8: 2})
    assert game.is_won or game.is_timeout       # still plays on from where it was pushed
    assert pushed.replans > calm.replans
