"""Train a landing controller and a local target selector from solver replays.

Run with python -m rl.subgoals --out runs/subgoals_s1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from game import Game
from pcg import PRESETS, generate_level
from tools.solve_level import solve
from .env import GemEnv
from .ppo import Agent


def landmarks(level, actions, snapshot=None):
    """Record actual landing positions, pickup and delivery at decision boundaries."""
    game = Game(level)
    if snapshot is not None:
        game.load_state(snapshot)
    targets = []
    for step, action in enumerate(actions, 1):
        landed = False
        for _ in range(4):
            grounded = game.player.grounded
            carrying = game.has_gem
            game.step(action)
            landed |= not grounded and game.player.grounded
            if not carrying and game.has_gem:
                targets.append((step, 'gem', *centre(level.gem)))
                landed = False
            if game.is_done:
                break
        if game.is_won:
            targets.append((step, 'door', *centre(level.exit)))
            return targets
        if game.is_done:
            break
        if landed and (not targets or targets[-1][0] != step):
            targets.append((step, 'land', *centre(game.player)))
    return []


def centre(rect):
    return rect.x + rect.w / 2, rect.y + rect.h / 2


def demo(level):
    sequence, _ = solve(level, k=4, limit=10000)
    if sequence:
        actions = list(sequence[::4])
        targets = landmarks(level, actions)
        if targets:
            return actions, targets


def offset(env, target):
    x, y = centre(env.game.player)
    return np.clip([(target[2]-x)/120, (target[3]-y)/80], -1, 1)


def collect(level, trace, data, snapshot=None):
    env = GemEnv(levels=level, bounded_goal=True)
    obs, _ = env.reset()
    if snapshot is not None:
        env.game.load_state(snapshot)
        env._had_gem = env.game.has_gem
        obs = env._observation()
    actions, targets = trace
    j = 0
    for i, a in enumerate(actions, 1):
        target = targets[j]
        data.append((obs['grid'], obs['vec'], offset(env, target), a))
        obs, _, _, _, _ = env.step(a)
        if i == target[0]:
            j += 1
    assert env.game.is_won
    env.close()


def train(data, source):
    agent = Agent((5, 21, 31), 12, 6)
    agent.load_state_dict(torch.load(source, map_location='cpu', weights_only=True)['model'])
    navigator = nn.Linear(agent.actor.in_features, 2)
    optimizer = torch.optim.Adam([*agent.parameters(), *navigator.parameters()], lr=.0003)
    grids, vecs, goals, actions = [torch.as_tensor(np.stack(col)) for col in zip(*data)]
    for _ in range(6):
        for idx in torch.randperm(len(data)).split(128):
            grid, vec, goal = grids[idx], vecs[idx], goals[idx].float()
            prediction = navigator(agent._features(grid, vec))
            command = vec.clone()
            command[:, 7:9] = goal
            logits = agent.actor(agent._features(grid, command))
            loss = nn.functional.cross_entropy(logits, actions[idx]) + nn.functional.smooth_l1_loss(prediction, goal)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return agent.eval(), navigator.eval()


def visible_target(obs, prediction):
    grid, vec = obs['grid'], obs['vec']
    # Candidate landing centres above non-hazardous exposed solid tiles.
    solid, hazard, _, _, outside = grid
    rows, cols = np.nonzero(solid[2:] & (1-solid[1:-1]) & (1-solid[:-2])
                            & (1-hazard[1:-1]) & (1-hazard[:-2]) & (1-outside[2:]))
    points = np.column_stack(((cols-15+.5-vec[5])*8/120, (rows+2-10-1-vec[6])*8/80))
    goal_channel = 3 if vec[3] else 2
    gy, gx = np.nonzero(grid[goal_channel])
    if len(gy):
        points = np.vstack([points, [(gx.mean()-15+.5-vec[5])*8/120,
                                      (gy.mean()-10+.5-vec[6])*8/80]])
    if not len(points):
        return prediction
    return points[np.argmin(((points-prediction)**2).sum(1))]


def land_target_reached(player, target):
    x, y = centre(player)
    return player.grounded and abs(x - target[2]) <= 8 and abs(y - target[3]) <= 2


def reached(env, target):
    if target[1] == 'land':
        return land_target_reached(env.game.player, target)
    return env.game.has_gem if target[1] == 'gem' else env.game.is_won


@torch.no_grad()
def episode(level, agent, nav, mode, seed, targets=None, snapshot=None, cap=None,
            on_missed_landing=None):
    rng = torch.Generator().manual_seed(seed)
    env = GemEnv(levels=level, bounded_goal=True)
    obs, _ = env.reset(seed=seed)
    if snapshot:
        env.game.load_state(snapshot)
        env._had_gem = env.game.has_gem
        obs = env._observation()
    j = 0
    actions = []
    while not env.game.is_done:
        grid = torch.from_numpy(obs['grid'])[None]
        vec = torch.from_numpy(obs['vec'])[None]
        if mode == 'guided':
            goal = offset(env, targets[j])
        elif mode == 'autonomous':
            prediction = nav(agent._features(grid, vec))[0].numpy()
            goal = visible_target(obs, prediction)
        if mode != 'source':
            vec = vec.clone()
            vec[0, 7:9] = torch.as_tensor(goal).float()
        probs = agent.actor(agent._features(grid, vec)).softmax(-1)
        a = int(torch.multinomial(probs, 1, generator=rng))
        actions.append(a)
        was_grounded = env.game.player.grounded
        obs, _, _, _, _ = env.step(a)
        if (on_missed_landing is not None and targets[j][1] == 'land'
                and not was_grounded and env.game.player.grounded
                and not env.game.is_done and not reached(env, targets[j])):
            if on_missed_landing(env.game.save_state(), j, actions):
                break
        if targets and reached(env, targets[j]):
            j += 1
            if j == len(targets):
                break
        if cap and len(actions) >= cap:
            break
    result = dict(win=env.game.is_won, gem=env.game.has_gem, targets=j, actions=actions)
    env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', default='runs/small_n0_shaped_s1/model.pt')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1)
    torch.set_num_threads(2)
    data, demos = [], {}
    for seed in range(32):
        level = generate_level(seed, PRESETS['large'])
        trace = demo(level)
        if trace:
            collect(level, trace, data)
            demos[seed] = trace
    (args.out/'training.json').write_text(json.dumps(demos))
    print('training', len(demos), len(data), flush=True)
    agent, nav = train(data, args.source)
    torch.save(dict(controller=agent.state_dict(), navigator=nav.state_dict()), args.out/'model.pt')
    source = Agent((5, 21, 31), 12, 6)
    source.load_state_dict(torch.load(args.source, weights_only=True, map_location='cpu')['model'])
    with (args.out/'episodes.jsonl').open('w') as log:
        for preset in ('large', 'small'):
            for seed in range(9000000, 9000012):
                level = generate_level(seed, PRESETS[preset])
                trace = demo(level)
                def record(mode, repeat, result, **extra):
                    print(json.dumps(dict(preset=preset, seed=seed, mode=mode, repeat=repeat,
                                          **result, **extra)), file=log, flush=True)
                if trace:
                    actions, targets = trace
                    record('solver', 0, dict(actions=actions, landmarks=targets, win=True, gem=True))
                    # Probe five isolated landings, starting on the expert trajectory.
                    starts = [(0 if j == 0 else targets[j-1][0], t)
                              for j,t in enumerate(targets) if t[1] == 'land']
                    probe = Game(level)
                    cursor = 0
                    for k in np.linspace(0,len(starts)-1,min(5,len(starts)),dtype=int):
                        start,t = starts[k]
                        for a in actions[cursor:start]:
                            for _ in range(4):
                                probe.step(a)
                        cursor = start
                        record('landing', int(k), episode(level, agent, nav, 'guided', seed+int(k),
                               [t], probe.save_state(), 2*(t[0]-start)+8), target=t, start=start)
                for repeat in range(2):
                    for mode in ('source','autonomous','guided'):
                        if mode == 'guided' and not trace:
                            continue
                        result = episode(level, source if mode=='source' else agent, nav, mode,
                                         seed+repeat*100, trace[1] if mode=='guided' else None)
                        record(mode, repeat, result)
                print(preset, seed, flush=True)


if __name__ == '__main__':
    main()
