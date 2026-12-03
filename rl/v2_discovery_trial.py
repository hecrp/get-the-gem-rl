"""Matched exploration experiment on two natural v2 panels and a huge retention panel."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from game.replay_store import _locked, atomic_write_json
from rl.v2_exploration import MODES as DISCOVERY_MODES
from rl.v2_landing_ranker import episode, worker_init, MOVE_BUDGET, PARENT


MODES = ('both_route', *DISCOVERY_MODES)
PANELS = {
    'pilot': ('v2_huge', 46_100_000, 96),
    'confirmation': ('v2_huge', 47_100_000, 128),
    'retention': ('huge', 48_100_000, 64),
}


def evaluate(job):
    start = perf_counter()
    row = episode(job)
    return row, perf_counter() - start


def summarize(rows, seeds):
    groups = {mode: {} for mode in MODES}
    for r in rows:
        groups[r['mode']][r['seed']] = r
    arms, flags = {}, {}
    for mode, group in groups.items():
        if set(group) != set(seeds):
            raise ValueError(f'incomplete panel for {mode}')
        records = [group[s] for s in seeds]
        for r in records:
            base = groups['both_route'][r['seed']]
            if r['hash'] != base['hash'] or r['gem'] and not r['gem_seen']:
                raise AssertionError('map or observation mismatch')
            if base['first_gem_view'] == 0:
                if r['discovery_buttons'] or (r['outcome'], r['frames']) != (base['outcome'], base['frames']):
                    raise AssertionError('discovery changed an episode with the gem initially visible')
        flags[mode] = {
            'seen': np.array([r['gem_seen'] for r in records], int),
            'pickup': np.array([r['gem'] for r in records], int),
            'win': np.array([r['outcome'] == 'won' for r in records], int),
        }
        arms[mode] = dict(
            **{metric:int(x.sum()) for metric, x in flags[mode].items()},
            failed_before_sighting=dict(Counter(r['outcome'] for r in records if not r['gem_seen'])),
            route_door=dict(maps=sum(r['layout'].endswith('/route') for r in records),
                            wins=sum(r['outcome']=='won' and r['layout'].endswith('/route') for r in records)),
            discovery_stuck=sum(r['discovery_stuck'] for r in records),
            exhausted=sum(r['discovery_moves'] == MOVE_BUDGET for r in records),
        )
    maps = np.random.default_rng(952).integers(len(seeds), size=(8000,len(seeds)))
    comparisons = {}
    for mode, other in [('safe_explore','both_route'), ('local_explore','both_route'),
                        ('frontier_explore','both_route'), ('local_explore','safe_explore'),
                        ('frontier_explore','local_explore')]:
        effects = {}
        for metric, values in flags[mode].items():
            changes = values - flags[other][metric]
            effects[metric] = dict(gained=int((changes>0).sum()), lost=int((changes<0).sum()),
                                   delta_pp=float(100*changes.mean()),
                                   paired_95_pp=(100*np.quantile(changes[maps].mean(1),[.025,.975])).tolist())
        comparisons[f'{mode}_minus_{other}'] = effects
    return dict(maps=len(seeds), arms=arms, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    manifest = dict(panels=PANELS, modes=MODES, discovery_budget=MOVE_BUDGET, action_seed=233,
                    primary='confirmation: wins, frontier_explore vs both_route',
                    checkpoint=hashlib.sha256((PARENT/'model.pt').read_bytes()).hexdigest())
    with _locked(args.out/'.run.lock'):
        path = args.out/'experiment.json'
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError('incompatible experiment configuration')
        atomic_write_json(path, manifest)
        summary = {}
        with ProcessPoolExecutor(args.workers, initializer=worker_init) as pool:
            for panel,(preset,start,count) in PANELS.items():
                seeds = list(range(start,start+count))
                jobs = [(args.out,mode,preset,seed,None) for seed in seeds for mode in MODES]
                rows = []
                for r, _ in pool.map(evaluate,jobs):
                    rows.append(r)
                    if len(rows) % 40 == 0:
                        print(panel,len(rows),'/',len(jobs),flush=True)
                summary[panel] = summarize(rows,seeds)
                atomic_write_json(args.out/f'{panel}.json',summary[panel])
                print(panel,summary[panel]['arms'],flush=True)
        atomic_write_json(args.out/'summary.json',summary)


if __name__ == '__main__':
    main()
