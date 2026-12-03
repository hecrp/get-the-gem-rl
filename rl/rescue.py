"""Evaluate at most three simulator-assisted landings under fixed guidance."""
import argparse
import heapq
import itertools
import json
from pathlib import Path

import torch

from game import Game
from pcg import PRESETS, generate_level
from .env import GemEnv
from .ppo import Agent
from .subgoals import centre, demo, land_target_reached, offset, reached

FRAME_SKIP = 4
MAX_RESCUES = 3
MAX_NODES = 1200
MAX_DECISIONS = 32


def rescue_actions(level, snapshot, target, *, nodes=MAX_NODES, decisions=MAX_DECISIONS):
    """Search for a short sequence that reaches the pending landing target."""
    game = Game(level)
    game.load_state(snapshot)
    order = itertools.count()
    frontier = [(0, next(order), snapshot, ())]
    visited = {}

    for _ in range(nodes):
        if not frontier:
            break
        _, _, state, prefix = heapq.heappop(frontier)
        for action in range(6):
            game.load_state(state)
            for _ in range(FRAME_SKIP):
                game.step(action)
                if game.is_done:
                    break
            path = (*prefix, action)
            if game.is_won or (not game.is_done and land_target_reached(game.player, target)):
                return path
            if game.is_done or len(path) >= decisions:
                continue
            player = game.player
            key = (player.x, player.y, player.vx, player.vy, player.grounded, game.has_gem)
            if visited.get(key, decisions) <= len(path):
                continue
            visited[key] = len(path)
            x, y = centre(player)
            priority = abs(x - target[2]) + abs(y - target[3]) + 2 * len(path)
            heapq.heappush(frontier, (priority, next(order), game.save_state(), path))
    return ()


@torch.no_grad()
def play(level, targets, agent, seed, max_rescues):
    env = GemEnv(levels=level, bounded_goal=True, frame_skip=FRAME_SKIP)
    obs, _ = env.reset(seed=seed)
    rng = torch.Generator().manual_seed(seed)
    actions, rescues = [], []
    target_index = 0
    learned_since_rescue = 0
    reached_without_help = 0
    gem_decision = None
    try:
        while not env.game.is_done and target_index < len(targets):
            target = targets[target_index]
            grid = torch.from_numpy(obs['grid'])[None]
            vec = torch.from_numpy(obs['vec'])[None].clone()
            vec[0, 7:9] = torch.as_tensor(offset(env, target)).float()
            probs = agent.actor(agent._features(grid, vec)).softmax(-1)
            action = int(torch.multinomial(probs, 1, generator=rng))
            actions.append(action)
            was_grounded = env.game.player.grounded
            obs, _, _, _, _ = env.step(action)
            learned_since_rescue += 1
            if env.game.has_gem and gem_decision is None:
                gem_decision = len(actions)
            if reached(env, target):
                target_index += 1
                reached_without_help += 1
                continue
            missed = (target[1] == 'land' and not was_grounded and env.game.player.grounded)
            if not missed or env.game.is_done or len(rescues) >= max_rescues:
                continue
            snapshot = env.game.save_state()
            plan = rescue_actions(level, snapshot, target)
            rescues.append(dict(after_decision=len(actions), target_index=target_index,
                                learned_decisions=learned_since_rescue, actions=list(plan)))
            learned_since_rescue = 0
            for rescue_action in plan:
                actions.append(rescue_action)
                obs, _, _, _, _ = env.step(rescue_action)
                if env.game.has_gem and gem_decision is None:
                    gem_decision = len(actions)
                if env.game.is_done or reached(env, target):
                    break
            if plan:
                assert env.game.is_won or reached(env, target)
                target_index += 1
        return dict(win=env.game.is_won, gem=env.game.has_gem, gem_decision=gem_decision,
                    targets=target_index, learned_targets=reached_without_help,
                    learned_after_last_rescue=learned_since_rescue, actions=actions,
                    rescues=rescues)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('runs/subgoals_s1/model.pt'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--start-seed', type=int, default=9_200_000)
    parser.add_argument('--maps', type=int, default=24)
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
            if trace is None:
                print(json.dumps(dict(seed=seed, status='no_initial_route')), file=log, flush=True)
                continue
            for repeat in range(2):
                rng_seed = seed + repeat * 100
                fixed = play(level, trace[1], agent, rng_seed, 0)
                assisted = play(level, trace[1], agent, rng_seed, MAX_RESCUES)
                row = dict(seed=seed, repeat=repeat, status='paired', fixed=fixed, assisted=assisted)
                print(json.dumps(row), file=log, flush=True)
            print(seed, flush=True)


if __name__ == '__main__':
    main()
