"""Frozen comparison of one- and two-move planning after gem pickup."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from game.replay_store import _locked, atomic_write_json
from pcg import ALL_PRESETS, LevelDistribution
from rl.v2_diagnosis import layout
from rl.v2_landing_ranker import MOVE_BUDGET, PARENT, episode, worker_init


SOURCE = Path('runs/v2_handoff_20261130/landing')
MODES = ('greedy', 'two_return')


def panels():
    cfg = json.loads((SOURCE / 'confirmation_config.json').read_text())
    source = SOURCE / 'eval/v2_huge/greedy'
    old = [json.loads((source / f'{seed}.json').read_text())
           for seed in range(cfg['start_seed'], cfg['start_seed'] + cfg['maps'])]
    failures = [row for row in old if row['layout'].endswith('/route') and row['outcome'] != 'won']
    if len(failures) != 33:
        raise ValueError('historical panel changed')
    # Independent targeted panel. Only layout is examined during selection.
    route = []
    dist = LevelDistribution(ALL_PRESETS['v2_huge'], 42_100_000)
    index = 0
    while len(route) < 96:
        if layout(dist.get(index)).endswith('/route'):
            route.append(42_100_000 + index)
        index += 1
    return {
        'diagnostic': ('v2_huge', [r['seed'] for r in failures]),
        'natural': ('v2_huge', list(range(41_100_000, 41_100_192))),
        'route': ('v2_huge', route),
        'retention': ('huge', list(range(43_100_000, 43_100_064))),
    }, {r['seed']:r for r in failures}


def compare(rows, seeds, modes=MODES):
    arms = {mode: {} for mode in modes}
    for row in rows:
        if row['mode'] in arms:
            arms[row['mode']][row['seed']] = row
    control, treatment = [[arms[mode][s] for s in seeds] for mode in modes]
    for a, b in zip(control, treatment):
        for field in ('hash', 'layout', 'first_gem_view', 'pickup_frame', 'gem'):
            if a[field] != b[field]:
                raise AssertionError(f"pre-intervention mismatch on {a['seed']}, {field}")
        if a['pickup_frame'] is None and (a['outcome'], a['frames']) != (b['outcome'], b['frames']):
            raise AssertionError('treatment changed an episode without pickup')
    effects = np.array([int(b['outcome'] == 'won') - int(a['outcome'] == 'won')
                        for a, b in zip(control, treatment)])
    rng = np.random.default_rng(524)
    draws = rng.choice(effects, size=(8000, len(seeds)), replace=True).mean(axis=1)
    stats = {}
    for mode, records in zip(modes, (control, treatment)):
        stats[mode] = dict(wins=sum(r['outcome'] == 'won' for r in records),
                           return_choices=sum(r['return_choices'] for r in records),
                           expanded_states=sum(r['expanded_states'] for r in records),
                           after_pickup_failures=dict(Counter(r['outcome'] for r in records
                                                      if r['gem'] and r['outcome'] != 'won')))
    return dict(n=len(seeds), picked_up=sum(r['gem'] for r in control),
                saw_gem_without_pickup=sum(not r['gem'] and r['first_gem_view'] is not None for r in control),
                never_saw_gem=sum(not r['gem'] and r['first_gem_view'] is None for r in control),
                control_losses_with_gem_and_no_return_choice=sum(
                    r['gem'] and r['outcome'] != 'won' and not r['return_choices'] for r in control),
                arms=stats, gained=int((effects == 1).sum()), lost=int((effects == -1).sum()),
                delta_pp=100 * float(effects.mean()),
                paired_95_pp=(100 * np.quantile(draws, [.025, .975])).tolist(),
                changed_choices=sum(r['different_choices'] for r in treatment),
                changed_to_detour=sum(r['detours'] for r in treatment),
                added_search_seconds=sum(r['second_level_seconds'] for r in treatment))



def compare_extensions(rows, seeds):
    local = {r['seed']:r for r in rows if r['mode'] == 'greedy_extra'}
    route = [r for r in rows if r['mode'] == 'route_extra']
    base = {r['seed']:r for r in rows if r['mode'] == 'greedy'}
    for r in route:
        other = local[r['seed']]
        if (r['extension_signature'], r['extension_frame']) != (other['extension_signature'], other['extension_frame']):
            raise AssertionError('extensions started from different histories')
        if r['extension_frame'] is None:
            for field in ('outcome', 'frames'):
                if r[field] != other[field] or r[field] != base[r['seed']][field]:
                    raise AssertionError('inactive extension changed the result')
    return dict(local_vs_base=compare(rows, seeds, ('greedy','greedy_extra')),
                route_vs_base=compare(rows, seeds, ('greedy','route_extra')),
                route_vs_local=compare(rows, seeds, ('greedy_extra','route_extra')),
                activated=sum(r['extension_frame'] is not None for r in route),
                planner_stuck=sum(r['extension_stuck'] for r in route),
                planner_nodes=sum(r['extension_nodes'] for r in route))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--extend-from', type=Path, help='reuse frozen panels for the budget experiment')
    args = p.parse_args()
    if args.workers < 1:
        p.error('workers must be positive')
    with _locked(args.out / '.run.lock'):
        if args.extend_from:
            original = json.loads((args.extend_from / 'experiment.json').read_text())
            groups = original['panels']
            historical = {s:json.loads((SOURCE / f'eval/v2_huge/greedy/{s}.json').read_text())
                          for s in groups['diagnostic'][1]}
            modes = ('greedy', 'greedy_extra', 'route_extra')
        else:
            groups, historical = panels()
            modes = MODES
        manifest = dict(panels=groups, parent_sha=hashlib.sha256((PARENT / 'model.pt').read_bytes()).hexdigest(),
                        modes=modes, moves_per_phase=MOVE_BUDGET, action_seed=233,
                        primary='natural', mechanism='route', retention='huge')
        path = args.out / 'experiment.json'
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError('panel or configuration changed')
        atomic_write_json(path, manifest)
        result = {}
        with ProcessPoolExecutor(args.workers, initializer=worker_init) as pool:
            for group, (preset, seeds) in groups.items():
                jobs = [(args.out, mode, preset, seed, None) for seed in seeds for mode in modes]
                rows = []
                for row in pool.map(episode, jobs):
                    rows.append(row)
                    if group == 'diagnostic' and row['mode'] == 'greedy':
                        for field in ('hash', 'outcome', 'gem', 'frames', 'moves'):
                            if row[field] != historical[row['seed']][field]:
                                raise ValueError(f"historical replay mismatch at {row['seed']} in {field}")
                    if len(rows) % 32 == 0:
                        print(group, len(rows), '/', len(jobs), flush=True)
                result[group] = compare_extensions(rows, seeds) if args.extend_from else compare(rows, seeds)
                atomic_write_json(args.out / f'{group}.json', result[group])
                print(group, json.dumps(result[group]), flush=True)
        atomic_write_json(args.out / 'summary.json', result)


if __name__ == '__main__':
    main()
