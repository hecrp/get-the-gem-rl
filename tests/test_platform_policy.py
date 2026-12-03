import pytest

pytest.importorskip('torch')

from game import Game
from pcg import PRESETS, generate_level
from rl.platform_policy import candidates


def test_candidates_replay_and_preserve_the_start_state():
    level = generate_level(200, PRESETS['large'])
    game = Game(level, seed=0)
    start = game.save_state()
    moves = candidates(game, start)
    assert game.save_state() == start
    assert moves
    assert len({move.position for move in moves}) == len(moves)
    for move in moves:
        game.load_state(start)
        for action in move.actions:
            game.step(action)
        assert game.save_state() == move.state
        assert game.is_won or (game.player.grounded and not game.is_done)


def test_return_graph_does_not_invent_reverse_edges():
    from rl.platform_policy import ReturnGraph

    graph = ReturnGraph()
    graph.incoming[(0, 0)][(0, 4)] = 20
    graph.incoming[(0, 4)][(0, 7)] = 10
    graph.incoming[(1, 7)][(0, 7)] = 5
    assert graph.return_costs((0, 0)) == {(0, 0): 0, (0, 4): 20, (0, 7): 30}


def test_targeted_label_requires_a_repeated_edge_with_an_alternative():
    from types import SimpleNamespace

    from rl.platform_targeted import LoopLabels

    def state(x):
        return SimpleNamespace(player_x=x, player_y=0, gem_collected=False)

    labels = LoopLabels()
    moves = [SimpleNamespace(state=state(8)), SimpleNamespace(state=state(16))]
    labels(0, 0, state(0), moves, 0, 'first', 1)
    labels(4, 0, state(0), moves, 0, 'repeat', 1)
    labels(8, 0, state(0), moves, 0, 'duplicate', 1)
    labels(12, 1, state(0), moves, 0, 'progress', 1)
    assert labels.targeted == [('repeat', 1)]
    assert labels.periodic == [(sample, 1) for sample in ('first', 'repeat', 'duplicate', 'progress')]


def test_ppo_terminal_return_uses_engine_frames():
    from rl.platform_ppo import GAMMA_FRAME, returns

    assert returns([4, 16, 8], True) == pytest.approx([GAMMA_FRAME**28, GAMMA_FRAME**24,
                                                       GAMMA_FRAME**8])
    assert returns([4, 16, 8], False) == [0, 0, 0]


def test_outbound_memory_routes_to_an_unvisited_region_within_the_clock():
    from rl.platform_route_memory import OutboundMemory, region

    memory = OutboundMemory()
    origin = (0, 40, 0, True, False)
    junction = (40, 40, 0, True, False)
    frontier = (80, 40, 0, True, False)
    pickup = (80, 40, 0, True, True)
    memory.visited.update(map(region, (origin, junction)))
    memory.edges = {origin: {junction: 30}, junction: {frontier: 30, pickup: 40}}
    assert not memory.find_frontier(origin, (80, 40), 59)
    assert list(memory.find_frontier(origin, (80, 40), 60)) == [junction, frontier]
    assert list(memory.find_frontier(origin, (80, 40), 70)) == [junction, pickup]
    assert not memory.find_frontier(junction, (80, 40), 29)


def test_outbound_memory_drops_a_route_if_its_next_move_is_unavailable():
    from types import SimpleNamespace

    from rl.platform_route_memory import OutboundMemory

    def state(x):
        return SimpleNamespace(player_x=x, player_y=40, velocity_y=0, grounded=True,
                               gem_collected=False)

    game = SimpleNamespace(has_gem=False, get_state=lambda: state(0))
    moves = [SimpleNamespace(state=state(x), actions=(1,)) for x in (8, 16)]
    memory = OutboundMemory()
    memory.route.append((32, 40, 0, True, False))
    assert memory(game, moves, [0.1, 0.2]) == 1
    assert not memory.route
    assert memory.stats['interrupted'] == 1
    assert memory.first_override is None


def test_relative_waypoint_cost_distinguishes_candidates_above_absolute_cap():
    from types import SimpleNamespace

    import numpy as np

    from rl.platform_waypoint_learning import Ledges

    ledges = Ledges.__new__(Ledges)
    ledges.centers = np.array([[0, 0], [10, 0], [0, 10]])
    ledges.cost = np.array([8000., 7900., 8100.])
    ledges.static = np.full((3, 1), 5.)
    game = SimpleNamespace(player=SimpleNamespace(x=0, y=0, w=12, h=16))
    rows = ledges.features([1, 2], game, progress_from=0)
    assert rows[:, -2].tolist() == [5., 5.]
    assert rows[0, -1] > 0 > rows[1, -1]


def test_shortest_waypoint_route_replans_when_an_edge_fails():
    from rl.platform_waypoint_learning import Ledges
    from rl.platform_waypoint_planning import ShortestRoute

    ledges = Ledges.__new__(Ledges)
    ledges.nodes = [None] * 5
    ledges.gem = 4
    ledges.incoming = [[], [(0, 8)], [(0, 12)], [(1, 8), (2, 8)], [(3, 8)]]
    ledges.edge_cost = {(i, j): cost for j, edges in enumerate(ledges.incoming)
                        for i, cost in edges}
    ledges.cost = ledges.distances_to_gem()
    planner = ShortestRoute(ledges)
    assert planner.choose(0, [1, 2], None) == 1
    planner.record_failure((1, 3))
    assert planner.choose(0, [1, 2], None) == 2
    assert ledges.cost[0] == 24
