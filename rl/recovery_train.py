"""Compare recovery demonstrations with rehearsal of ordinary demonstrations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from game import Game
from pcg import PRESETS, generate_level
from .ppo import Agent
from .recovery import replan
from .subgoals import collect, demo, episode


def snapshot_after(level, actions):
    game = Game(level, seed=0)
    for action in actions:
        for _ in range(4):
            game.step(action)
    return game.save_state()


def fit(agent, examples):
    generator = torch.Generator().manual_seed(1)
    agent.train()
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.0001)
    grids, vecs, goals, actions = [
        torch.as_tensor(np.stack(column)) for column in zip(*examples)
    ]
    vecs[:, 7:9] = goals
    for indices in torch.randperm(len(examples), generator=generator).split(128):
        logits = agent.actor(agent._features(grids[indices], vecs[indices]))
        optimizer.zero_grad()
        cross_entropy(logits, actions[indices]).backward()
        optimizer.step()
    return agent.eval()


def evaluate(agent, pairs, output):
    completed = set()
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            completed.add((row['seed'], row['repeat']))
    with output.open('a') as log:
        for line in pairs.read_text().splitlines():
            row = json.loads(line)
            seed, repeat = row['seed'], row.get('repeat')
            if row['status'] != 'replanned' or (seed, repeat) in completed:
                continue
            level = generate_level(seed, PRESETS['large'])
            state = snapshot_after(level, row['prefix'])
            result = episode(level, agent, None, 'guided', seed + repeat*100 + 1_000_000,
                             row['expert_targets'], state)
            print(json.dumps(dict(seed=seed, repeat=repeat, **result)), file=log, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    weights = torch.load(args.model, map_location='cpu', weights_only=True)['controller']
    agent = Agent((5, 21, 31), 12, 6)
    if args.eval_only:
        for name in ('rehearsal', 'recovery'):
            checkpoint = args.out / f'{name}.pt'
            agent.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
            evaluate(agent.eval(), args.pairs, args.out / f'{name}.jsonl')
        return
    agent.load_state_dict(weights)
    agent.eval()
    ordinary, recovery = [], []
    training = {}
    for seed in range(100, 124):
        level = generate_level(seed, PRESETS['large'])
        trace = demo(level)
        if not trace:
            continue
        collect(level, trace, ordinary)
        # Reconstruct the interrupted state with the exact prefix.
        prefix = episode(level, agent, None, 'guided', seed, trace[1],
                         on_missed_landing=lambda state, index, actions: True)['actions']
        state = snapshot_after(level, prefix)
        if not state.alive or state.timeout or state.won:
            continue
        actions, targets, _ = replan(level, state)
        if targets:
            collect(level, (actions, targets), recovery, snapshot=state)
            training[seed] = dict(prefix=prefix, actions=actions)
    if not recovery:
        raise RuntimeError('No verified recovery demonstrations')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'training.json').write_text(json.dumps(training))
    rng = np.random.default_rng(1)
    n = min(len(ordinary) // 2, len(recovery))
    rehearsal = rng.permutation(len(ordinary))[:2*n]
    common = [ordinary[i] for i in rehearsal[:n]]
    experiments = {
        'rehearsal': common + [ordinary[i] for i in rehearsal[n:]],
        'recovery': common + [recovery[i] for i in rng.permutation(len(recovery))[:n]],
    }
    print(len(training), len(recovery), n, flush=True)
    for name, examples in experiments.items():
        agent.load_state_dict(weights)
        fit(agent, examples)
        torch.save(agent.state_dict(), args.out / f'{name}.pt')
        evaluate(agent, args.pairs, args.out / f'{name}.jsonl')



if __name__ == '__main__':
    main()
