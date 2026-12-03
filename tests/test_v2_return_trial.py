from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from rl.v2_landing_ranker import return_lookahead


def edge(x, frame, *, won=False, hidden=False):
    state = SimpleNamespace(player_x=x, player_y=0, step_count=frame, won=won)
    return SimpleNamespace(state=state, child=(x, 0, True), actions=[0]*4, box=(hidden,))


@pytest.mark.parametrize('hidden, end_frame, expected', [(False, 12, 1), (True, 12, 0), (False, 24, 0)])
def test_second_landing_can_justify_a_detour_only_in_seen_terrain_and_time(hidden, end_frame, expected):
    first = [edge(8, 4), edge(-8, 4)]
    follow = edge(32, end_frame, won=True, hidden=hidden)
    selector = SimpleNamespace(
        game=SimpleNamespace(max_steps=16, player=SimpleNamespace(w=4, h=4)),
        level=SimpleNamespace(exit=SimpleNamespace(x=32, y=0, w=4, h=4)),
        visits=Counter(), _unseen_table=lambda: None, _count=lambda table, hidden: int(hidden),
        _expand=lambda state: [follow] if state.player_x < 0 else [],
    )
    assert return_lookahead(selector, first, np.array([0.1, -0.1])) == expected
    assert not selector.visits


def test_immediate_win_needs_no_second_expansion():
    assert return_lookahead(None, [edge(0, 4, won=True)], np.array([15.0])) == 0


def test_approach_can_change_pickup_only_after_controls_share_the_same_history():
    from rl.v2_approach_trial import MODES, summarize

    rows = [dict(mode=mode, seed=7, hash='same', first_gem_view=0, frames=40,
                 approach_frame=12, approach_signature='same history', approach_stuck=False,
                 gem=mode == 'both_route', pickup_frame=20 if mode == 'both_route' else None,
                 outcome='won' if mode == 'both_route' else 'fall') for mode in MODES]
    result = summarize(rows, [7])
    assert result['both_minus']['route_extra']['gem']['gained'] == 1
    rows[-1]['approach_signature'] = 'another history'
    with pytest.raises(AssertionError, match='unequal histories'):
        summarize(rows, [7])
