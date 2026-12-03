from types import SimpleNamespace

import numpy as np
import pytest

from rl.v2_exploration import Discovery


def selector():
    def edge(action, x):
        return SimpleNamespace(actions=(action,) * 8, child=(x, 0, False),
                               state=SimpleNamespace(player_x=x, player_y=0))
    return SimpleNamespace(
        gem_known=False, frame_skip=4,
        game=SimpleNamespace(has_gem=False, player=SimpleNamespace(w=2, h=2)),
        options=lambda:[edge(1, 0), edge(3, 10)], _unseen_table=lambda:None,
        _gain=lambda table,x,y:x,
    )


@pytest.mark.parametrize('mode, first', [('safe_explore',1),('local_explore',3)])
def test_safe_landings_and_new_terrain_have_different_choices(mode, first):
    discovery = Discovery(mode, budget=1)
    view = selector()
    probs = np.ones(6)/6
    assert discovery.choose(view,1,probs) == first
    assert discovery.choose(view,1,probs) == first
    assert discovery.choose(view,1,probs) is None
    assert discovery.moves == 1


def test_sighting_interrupts_mid_move():
    discovery = Discovery('local_explore', budget=96)
    view = selector()
    assert discovery.choose(view,1,np.ones(6)) == 3
    view.gem_known = True
    assert discovery.choose(view,1,np.ones(6)) is None
    assert discovery.moves == 1
