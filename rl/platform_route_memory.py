"""Test directed route memory before gem pickup on fresh large maps."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
from pathlib import Path

from game.constants import TILE_SIZE
from pcg import PRESETS, generate_level
from .platform_experiment import prepare_worker
from .platform_lookahead import SEEDS, evaluate_episode
from .platform_policy import distance, objective

STALL_MOVES = 16
REGION_WIDTH = 4 * TILE_SIZE
TEST_SEEDS = range(10_000_000, 10_000_096)


def node(state):
    # The integrator overwrites horizontal velocity on every frame.
    return state.player_x, state.player_y, state.velocity_y, state.grounded, state.gem_collected


def region(point):
    return int(point[0] // REGION_WIDTH), point[1]


class OutboundMemory:
    def __init__(self):
        self.edges = {}
        self.visited = set()
        self.stalled = 0
        self.route = deque()
        self.first_override = None
        self.stats = dict(plans=0, routing_moves=0, frontiers_reached=0, interrupted=0)

    def find_frontier(self, origin, goal, remaining):
        costs = {origin: 0}
        parents = {}
        queue = [(0, origin)]
        best = None
        while queue:
            cost, source = heapq.heappop(queue)
            if cost != costs[source]:
                continue
            if source[-1] or region(source) not in self.visited:
                # Prefer a verified pickup, then balance travel and distance to the gem.
                rank = (0, cost, source) if source[-1] else (
                    1, cost + distance(*source[:2], goal), source)
                if best is None or rank < best:
                    best = rank
                if source[-1]:
                    break
                continue
            for dest, frames in self.edges.get(source, {}).items():
                travel = cost + frames
                if travel <= remaining and travel < costs.get(dest, float('inf')):
                    costs[dest] = travel
                    parents[dest] = source
                    heapq.heappush(queue, (travel, dest))
        if best is None:
            return deque()
        route = deque()
        dest = best[2]
        while dest != origin:
            route.appendleft(dest)
            dest = parents[dest]
        return route

    def __call__(self, game, moves, scores):
        greedy = max(range(len(moves)), key=scores.__getitem__)
        if game.has_gem:
            return greedy

        origin = node(game.get_state())
        area = region(origin)
        if area in self.visited:
            self.stalled += 1
        else:
            self.stalled = 0
            self.visited.add(area)
        live = {node(move.state): i for i, move in enumerate(moves)}
        self.edges[origin] = {dest: len(moves[i].actions) for dest, i in live.items()}
        if not self.route and self.stalled >= STALL_MOVES:
            self.route = self.find_frontier(origin, objective(game),
                                            game.max_steps - game.step_count)
            self.stalled = 0
            self.stats['plans'] += bool(self.route)

        if not self.route:
            return greedy
        index = live.get(self.route.popleft())
        if index is None:
            self.route.clear()
            self.stalled = 0
            self.stats['interrupted'] += 1
            return greedy
        if self.route:
            self.stats['routing_moves'] += 1
        else:
            self.stalled = 0
            self.stats['frontiers_reached'] += 1
        if index != greedy and self.first_override is None:
            self.first_override = game.step_count
        return index


def compare(job):
    seed, checkpoints = job
    level = generate_level(seed, PRESETS['large'])
    rows = []
    for initialization in SEEDS:
        checkpoint = checkpoints / f'lookahead_128_s{initialization}.pt'
        control = evaluate_episode(level, checkpoint, 15)
        memory = OutboundMemory()
        assisted = evaluate_episode(level, checkpoint, 15, rank_moves=memory)
        frame = memory.first_override
        if frame is None:
            assert control['actions'] == assisted['actions']
            assert control['choices'] == assisted['choices']
        else:
            assert control['actions'][:frame] == assisted['actions'][:frame]
        rows.append(dict(seed=seed, initialization=initialization, clock=level.max_steps,
                         first_override=frame, memory=memory.stats, control=control,
                         assisted=assisted))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/platform_lookahead_v2'))
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(seed, args.checkpoints) for seed in TEST_SEEDS]
    with (args.out / 'episodes.jsonl').open('x') as log:
        with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
            for count, rows in enumerate(pool.map(compare, jobs), 1):
                for row in rows:
                    print(json.dumps(row), file=log, flush=True)
                if count % 8 == 0:
                    print(f'{count}/{len(jobs)}', flush=True)


if __name__ == '__main__':
    main()
