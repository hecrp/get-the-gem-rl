"""Compare fixed guidance and one replan from a shared missed landing."""
import argparse
import json
from pathlib import Path

import torch

from game.constants import PLAYER_H, PLAYER_W, TILE_SIZE
from pcg import PRESETS, generate_level
from tools.solve_level import solve
from .ppo import Agent
from .subgoals import demo, episode, landmarks


def replan(level, state):
    waypoints = level.metadata.get('waypoints', [])
    x = state.player_x + PLAYER_W / 2
    y = state.player_y + PLAYER_H

    def distance(i):
        row, left, right = waypoints[i]
        horizontal = max(left * TILE_SIZE - x, x - (right + 1) * TILE_SIZE, 0)
        return abs(row * TILE_SIZE - y) + horizontal

    nearby = sorted(range(len(waypoints)), key=distance)[:2]
    starts = [0] if state.gem_collected else list(dict.fromkeys(nearby + [0]))
    total_nodes = 0
    for start in starts:
        sequence, nodes = solve(level, limit=10000, k=4, start_state=state,
                                start_waypoint=start)
        total_nodes += nodes
        if sequence:
            actions = list(sequence[::4])
            targets = landmarks(level, actions, state)
            if targets:
                return actions, targets, total_nodes
    return [], [], total_nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--start-seed', type=int, default=9_100_000)
    parser.add_argument('--maps', type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(2)
    agent = Agent((5, 21, 31), 12, 6)
    agent.load_state_dict(torch.load(args.model, map_location='cpu', weights_only=True)['controller'])
    agent.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as log:
        for seed in range(args.start_seed, args.start_seed + args.maps):
            level = generate_level(seed, PRESETS['large'])
            trace = demo(level)
            if not trace:
                print(json.dumps(dict(seed=seed, status='no_initial_route')), file=log, flush=True)
                continue
            for repeat in range(2):
                misses = []

                def record(state, index, actions):
                    misses.append((state, index, list(actions)))
                    return True

                initial = episode(level, agent, None, 'guided', seed + repeat * 100,
                                  trace[1], on_missed_landing=record)
                row = dict(seed=seed, repeat=repeat, initial=initial)
                if misses:
                    state, index, prefix = misses[0]
                    old_targets = trace[1][index:]
                    actions, targets, nodes = replan(level, state)
                    sample_seed = seed + repeat * 100 + 1_000_000
                    fixed = episode(level, agent, None, 'guided', sample_seed, old_targets, state)
                    revised = episode(level, agent, None, 'guided', sample_seed, targets, state) if targets else fixed
                    row.update(status='replanned' if targets else 'no_recovery_route',
                               missed=old_targets[0], position=[state.player_x, state.player_y],
                               prefix=prefix, nodes=nodes, fixed=fixed, revised=revised,
                               expert_actions=actions, expert_targets=targets)
                else:
                    row['status'] = 'no_missed_landing'
                print(json.dumps(row), file=log, flush=True)
            print(seed, flush=True)


if __name__ == '__main__':
    main()
