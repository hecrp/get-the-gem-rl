"""Paired approach ablation with the return policy frozen across the three hybrids."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from game.replay_store import _locked, atomic_write_json
from rl.v2_landing_ranker import episode, worker_init, PARENT, MOVE_BUDGET


MODES = ('parent', 'route_extra', 'approach_local', 'both_route')


def summarize(rows, seeds):
    records = {mode: {} for mode in MODES}
    for row in rows:
        records[row['mode']][row['seed']] = row
    if any(set(group) != set(seeds) for group in records.values()):
        raise ValueError('incomplete panel')
    for s in seeds:
        local = records['approach_local'][s]
        route = records['both_route'][s]
        base = records['route_extra'][s]
        if len({r[s]['hash'] for r in records.values()}) != 1:
            raise AssertionError('maps differ')
        if len({r['first_gem_view'] for r in (local, route, base)}) != 1:
            raise AssertionError('discovery differs before intervention')
        if (local['approach_frame'], local['approach_signature']) != (route['approach_frame'], route['approach_signature']):
            raise AssertionError('unequal histories at intervention')
        if route['approach_frame'] is None:
            if len({(r['frames'], r['outcome'], r['pickup_frame']) for r in (local, route, base)}) != 1:
                raise AssertionError('inactive intervention changed outcome')
    draws = np.random.default_rng(952).integers(len(seeds), size=(8000, len(seeds)))
    arms, comparisons = {}, {}
    for mode, group in records.items():
        arms[mode] = dict(wins=sum(r['outcome'] == 'won' for r in group.values()),
                          pickups=sum(r['gem'] for r in group.values()))
    for other in MODES[:-1]:
        effects = {}
        for metric in ('outcome','gem'):
            delta = np.array([int(records['both_route'][s][metric] == ('won' if metric == 'outcome' else True))
                              - int(records[other][s][metric] == ('won' if metric == 'outcome' else True))
                              for s in seeds])
            effects[metric] = dict(gained=int((delta==1).sum()),lost=int((delta==-1).sum()),
                                   delta_pp=float(100*delta.mean()),
                                   paired_95_pp=(100*np.quantile(delta[draws].mean(1),[.025,.975])).tolist())
        comparisons[other] = effects
    return dict(maps=len(seeds), arms=arms, both_minus=comparisons,
                activated=sum(r['approach_frame'] is not None for r in records['both_route'].values()),
                stuck=sum(r['approach_stuck'] for r in records['both_route'].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    panels = {'v2_huge': list(range(44_100_000, 44_100_128)), 'huge': list(range(45_100_000, 45_100_064))}
    config = dict(panels=panels, modes=list(MODES), allowance=MOVE_BUDGET,
                  parent_sha=hashlib.sha256((PARENT/'model.pt').read_bytes()).hexdigest())
    with _locked(args.out/'.run.lock'):
        path = args.out/'experiment.json'
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError('configuration changed')
        atomic_write_json(path, config)
        summary = {}
        with ProcessPoolExecutor(args.workers, initializer=worker_init) as pool:
            for preset, seeds in panels.items():
                jobs = [(args.out,mode,preset,seed,None) for seed in seeds for mode in MODES]
                rows = []
                for row in pool.map(episode, jobs):
                    rows.append(row)
                    if len(rows) % 40 == 0:
                        print(preset,len(rows),'/',len(jobs),flush=True)
                summary[preset] = summarize(rows,seeds)
                atomic_write_json(args.out/f'{preset}.json',summary[preset])
                print(json.dumps(summary[preset]),flush=True)
        atomic_write_json(args.out/'summary.json',summary)


if __name__ == '__main__':
    main()
