"""Compare local-observation PPO checkpoints and the hybrid on identical fresh maps."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

from .platform_experiment import prepare_worker
from .platform_global_map import evaluate_level
from .platform_waypoint_learning import LearnedRoute, Ledges
from .rollout import load_policy, preset_refs, resolve_ref, run_episodes, verify


PRESETS = ('tiny', 'small', 'large')
START = 10_600_000
MAPS = 32
POLICIES = ('ff_s1', 'gru_s1', 'ff_s2', 'gru_s2')


def compare(job):
    preset, start, local, frozen, hybrid = job
    refs = preset_refs(preset, start, 8)
    levels = [resolve_ref(ref) for ref in refs]
    rows = []
    for name in POLICIES:
        policy = load_policy(local / name / 'model.pt')
        policy.config.update(distance_shaping=0., gem_reward=0.)
        for greedy in (True, False):
            for ep in run_episodes(policy, refs, greedy=greedy, levels=levels, seed=start):
                traj = verify(ep, policy.frame_skip)
                rows.append(dict(preset=preset, seed=ep.ref['seed'], mode=name,
                                 selection='greedy' if greedy else 'sampled',
                                 win=ep.won, pickup=traj.gem_step, frames=traj.engine_steps,
                                 decisions=len(ep.actions), actions=ep.actions))
    for ref, level in zip(refs, levels):
        ledges = Ledges(level)
        for seed in (1, 2, 3):
            name = f'hybrid_s{seed}'
            selector = LearnedRoute(ledges, hybrid / f'waypoint_s{seed}.pt')
            row, = evaluate_level(ref['seed'], level,
                                  {name: ('guided', frozen / f'guided_s{seed}.pt')},
                                  waypoint_selector=selector)
            rows.append(dict(preset=preset, seed=ref['seed'], mode=name, selection='greedy',
                             win=row['win'], pickup=row['pickup'], frames=len(row['actions']),
                             decisions=len(row['choices']), actions=row['actions'],
                             simulated_frames=row['simulated_frames']))
    return rows


def summarize(rows):
    summary = {}
    for preset in PRESETS:
        results = {}
        per_preset = [row for row in rows if row['preset'] == preset]
        expected = {(seed, mode, selection) for seed in range(START, START + MAPS)
                    for mode in POLICIES for selection in ('greedy', 'sampled')}
        expected.update((seed, f'hybrid_s{s}', 'greedy')
                        for seed in range(START, START + MAPS) for s in (1, 2, 3))
        seen = {(r['seed'], r['mode'], r['selection']) for r in per_preset}
        if len(per_preset) != len(expected) or seen != expected:
            raise ValueError(f'Incomplete or duplicated evaluation panel for {preset}')
        for variant in ('ff', 'gru', 'hybrid'):
            for selection in ('greedy', 'sampled'):
                episodes = [r for r in per_preset if r['mode'].startswith(f'{variant}_')
                            and r['selection'] == selection]
                if not episodes:
                    continue
                pickups = [r['pickup'] for r in episodes if r['pickup'] is not None]
                results[f'{variant}_{selection}'] = dict(
                    episodes=len(episodes), wins=sum(r['win'] for r in episodes),
                    pickups=len(pickups), median_pickup_frame=median(pickups) if pickups else None,
                    wins_by_initialization=[
                        sum(r['win'] for r in episodes if r['mode'] == f'{variant}_s{s}')
                        for s in ((1, 2, 3) if variant == 'hybrid' else (1, 2))])
        comparison = {}
        for selection in ('greedy', 'sampled'):
            records = {(r['seed'], r['mode']): r for r in per_preset if r['selection'] == selection}
            pairs = [(records[seed, f'ff_s{s}'], records[seed, f'gru_s{s}'])
                     for seed in range(START, START + MAPS) for s in (1, 2)]
            comparison[selection] = dict(
                gains=sum(b['win'] and not a['win'] for a, b in pairs),
                losses=sum(a['win'] and not b['win'] for a, b in pairs))
        results['gru_vs_ff'] = comparison
        summary[preset] = results
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--frozen', type=Path,
                        default=Path('runs/platform_global_transfer_v1/checkpoints'))
    parser.add_argument('--hybrid', type=Path, default=Path('runs/platform_waypoint_planning_v2'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    jobs = [(p, s, args.runs, args.frozen, args.hybrid)
            for p in PRESETS for s in range(START, START + MAPS, 8)]
    rows = []
    with (args.runs / 'comparison.jsonl').open('x') as log:
        with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
            for batch in pool.map(compare, jobs):
                rows.extend(batch)
                for row in batch:
                    print(json.dumps(row), file=log)
                log.flush()
                print('evaluated', batch[0]['preset'], batch[0]['seed'], flush=True)
    (args.runs / 'comparison.json').write_text(json.dumps(summarize(rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
