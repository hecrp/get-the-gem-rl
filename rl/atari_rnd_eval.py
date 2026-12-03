"""Evaluate the matched sparse PPO and PPO+RND large-map runs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from game.constants import TILE_SIZE

from .platform_experiment import prepare_worker
from .rollout import load_policy, preset_refs, resolve_ref, run_episodes, verify


START = 10_700_000
MAPS = 48
MAPS_PER_JOB = 8
MODES = ('ppo_s1', 'rnd_s1', 'ppo_s2', 'rnd_s2')
CELL = 4 * TILE_SIZE


def evaluate(job):
    start, runs = job
    refs = preset_refs('large', start, MAPS_PER_JOB)
    levels = [resolve_ref(ref) for ref in refs]
    rows = []
    for mode in MODES:
        policy = load_policy(runs / mode / 'model.pt')
        for greedy in (True, False):
            for episode in run_episodes(policy, refs, greedy=greedy, seed=start, levels=levels):
                trace = verify(episode, policy.frame_skip, record=True)
                cells = {(int(x // CELL), int(y // CELL))
                         for x, y in zip(trace.xy[::2], trace.xy[1::2])}
                rows.append(dict(seed=episode.ref['seed'], mode=mode,
                                 selection='greedy' if greedy else 'sampled',
                                 win=episode.won, pickup=trace.gem_step, end_reason=trace.end_reason,
                                 cells=len(cells), frames=trace.engine_steps,
                                 decisions=len(episode.actions), actions=episode.actions))
    return rows


def summarize(rows):
    index = {(r['seed'], r['mode'], r['selection']): r for r in rows}
    expected = {(s, m, t) for s in range(START, START + MAPS)
                for m in MODES for t in ('greedy', 'sampled')}
    if len(rows) != len(index) or set(index) != expected:
        raise ValueError('Incomplete or duplicated evaluation panel')
    results = {}
    for mode in MODES:
        results[mode] = {}
        for choice in ('greedy', 'sampled'):
            episodes = [index[s, mode, choice] for s in range(START, START + MAPS)]
            results[mode][choice] = dict(
                episodes=len(episodes), pickups=sum(e['pickup'] is not None for e in episodes),
                wins=sum(e['win'] for e in episodes),
                median_cells=median(e['cells'] for e in episodes))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    training, digests = {}, {}
    for mode in MODES:
        directory = args.runs / mode
        status = json.loads((directory / 'status.json').read_text())
        if status['state'] != 'finished':
            raise ValueError(f'{mode} is not finished')
        result = json.loads((directory / 'eval.json').read_text())
        training[mode] = dict(decisions=status['env_steps'],
                              first_gem_decision=result['first_gem_decision'],
                              gem_events=result['train_gem_events'],
                              seconds=result['train_seconds'])
        digests[mode] = sha256((directory / 'model.pt').read_bytes()).hexdigest()
    jobs = [(s, args.runs) for s in range(START, START + MAPS, MAPS_PER_JOB)]
    rows = []
    with (args.runs / 'comparison.jsonl').open('x') as log:
        with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
            for batch in pool.map(evaluate, jobs):
                rows.extend(batch)
                for row in batch:
                    print(json.dumps(row), file=log)
                log.flush()
                print('evaluated', batch[0]['seed'], flush=True)
    for mode, digest in digests.items():
        if sha256((args.runs / mode / 'model.pt').read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'{mode} checkpoint changed during evaluation')
    result = dict(training=training, evaluation=summarize(rows), checkpoint_sha256=digests)
    (args.runs / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
