"""Paired learner continuations before pickup and during the return trip."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from game import Game
from game.replay_store import atomic_write_json
from rl.ppo import make_vec_env
from rl.v2_diagnosis import WitnessExplorer, advance, load_agent, load_map


class HandoffExplorer(WitnessExplorer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.edges = []

    def _execute(self, frames):
        ended = super()._execute(frames)
        self.edges.append(len(self.buttons))
        return ended


def inputs(agent, observations, memory):
    grid, vec = (torch.from_numpy(np.stack([o[k] for o in observations])) for k in ('grid', 'vec'))
    z, memory = agent.step_features(grid, vec, memory)
    return agent.actor(z), memory


def diagnose(agent, cfg, level, row, trace, phase):
    frame = row['pickup' if phase == 'return' else 'first_gem']
    idx = int(np.searchsorted(trace['decisions'][:, 0], frame))
    prefix = trace['actions'][:idx]
    oracle = HandoffExplorer(level, game=Game(level, seed=row['seed']))
    vec = make_vec_env([level], 2, cfg)
    observations = [env.reset(seed=row['seed'], options={'level':level})[0] for env in vec.envs]
    memory = agent.initial_memory(2)
    for a in prefix:
        if memory is not None:
            _, memory = inputs(agent, observations, memory)
        observations = [env.step(int(a))[0] for env in vec.envs]
        advance(oracle.game, a)
        oracle._look()
    assert oracle.game.step_count == frame and oracle.game.has_gem == (phase == 'return')
    for env in vec.envs:
        assert env.unwrapped.game.save_state() == oracle.game.save_state()
    scores, _ = inputs(agent, observations, memory)
    np.testing.assert_allclose(scores[0].numpy(), trace['logits'][idx], rtol=2e-5, atol=2e-4)
    ref = oracle.run()
    cutoff = oracle.edges[0] if oracle.edges else 0
    forced = oracle.buttons[:cutoff]
    # Draw fresh, common random numbers after selection on historical failures.
    rng = np.random.default_rng([973, row['seed'], int(phase == 'return')])
    arms = [{}, {}]
    step = 0
    while not all(arms):
        scores, memory = inputs(agent, observations, memory)
        u = rng.random()
        for i, env in enumerate(vec.envs):
            if arms[i]:
                continue
            g = env.unwrapped.game
            probs = scores[i].softmax(0).numpy()
            a = int(min(5, np.searchsorted(np.cumsum(probs, dtype=float), u, side='right')))
            if i and step < cutoff:
                a = forced[step]
            observations[i], _, term, trunc, _ = env.step(a)
            if term or trunc:
                arms[i] = dict(outcome=g.end_reason, pickup=bool(g.has_gem), frame=g.step_count)
        step += 1
    vec.close()
    return dict(seed=row['seed'], layout=row['layout'], phase=phase, frame=frame,
                historical=row['outcome'], control=arms[0], assisted=arms[1],
                forced=forced, direct_win=arms[1]['outcome']=='won' and
                arms[1]['frame'] <= frame+4*cutoff, oracle=ref, oracle_pickup=oracle.game.has_gem)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--count', type=int, default=12, help='cases per phase')
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = json.loads((args.episodes/'config.json').read_text())
    model, panel = map(Path, [settings['model'], settings['panel']])
    assert hashlib.sha256((model/'model.pt').read_bytes()).hexdigest() == settings['model_sha256']
    entries = {m['seed']:m for m in json.loads((panel/'panel.json').read_text())['maps']}
    cfg = argparse.Namespace(**json.loads((model/'config.json').read_text()))
    rows = [json.loads(s) for s in (args.episodes/'episodes.jsonl').read_text().splitlines()]
    vec = make_vec_env([load_map(panel, entries[rows[0]['seed']])], 1, cfg)
    agent = load_agent(model, cfg, vec.single_observation_space)
    vec.close()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for phase in ('return', 'approach'):
        eligible = [r for r in rows if r['outcome'] != 'won' and
                    (r['pickup'] is not None and r['pickup'] < r['frames'] if phase=='return'
                     else r['pickup'] is None and r['first_gem'] is not None)]
        np.random.default_rng(71).shuffle(eligible)
        cases.append([(phase, r) for r in eligible[:args.count]])
    from itertools import zip_longest
    results = []
    for pair in zip_longest(*cases):
        for case in pair:
            if case is None:
                continue
            phase, row = case
            path = args.out/f"{phase}_{row['seed']}.json"
            if not path.exists():
                level = load_map(panel, entries[row['seed']])
                with np.load(args.episodes/row['trace']) as trace:
                    result = diagnose(agent, cfg, level, row, trace, phase)
                atomic_write_json(path, result)
            result = json.loads(path.read_text())
            results.append(result)
            print(phase, row['seed'], result['control']['outcome'], result['assisted']['outcome'],
                  result['oracle']['outcome'], flush=True)
    summary = {}
    for phase in ('return', 'approach'):
        sample = [r for r in results if r['phase']==phase]
        summary[phase] = {k:dict(Counter(r[k]['outcome'] for r in sample))
                          for k in ('control','assisted','oracle')}
    atomic_write_json(args.out/'summary.json', summary)


if __name__ == '__main__':
    main()
