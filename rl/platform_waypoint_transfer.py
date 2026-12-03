"""Evaluate the original and relative-cost waypoint policies on every preset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from pcg import GENERATOR_VERSION, PRESETS
from .platform_experiment import MOVE_LIMIT, prepare_worker
from .platform_global_map import SEEDS
from .platform_waypoint_planning import evaluate, summarize_panel


TEST_SEEDS = range(10_500_000, 10_500_048)
VARIANTS = ('learned', 'relative')


def checkpoint_digests(args):
    paths = [args.frozen / f'guided_s{s}.pt' for s in SEEDS]
    paths += [root / f'waypoint_s{s}.pt' for root in (args.baseline, args.relative)
              for s in SEEDS]
    return {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', type=Path,
                        default=Path('runs/platform_global_transfer_v1/checkpoints'))
    parser.add_argument('--baseline', type=Path, default=Path('runs/platform_waypoint_learning_v1'))
    parser.add_argument('--relative', type=Path, default=Path('runs/platform_waypoint_planning_v2'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    digests = checkpoint_digests(args)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(sha256=digests, generator=GENERATOR_VERSION, selection='greedy',
                    initializations=SEEDS, seed_start=TEST_SEEDS.start,
                    seed_stop_exclusive=TEST_SEEDS.stop, max_maneuvers=MOVE_LIMIT,
                    presets={name: asdict(config) for name, config in PRESETS.items()})
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    jobs = [(seed, args.frozen, args.baseline, args.relative) for seed in TEST_SEEDS]
    summary = {}
    with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
        for preset in PRESETS:
            episodes = []
            run = partial(evaluate, preset=preset, variants=VARIANTS)
            with (args.out / f'{preset}.jsonl').open('x') as log:
                for i, rows in enumerate(pool.map(run, jobs), 1):
                    for row in rows:
                        print(json.dumps(row), file=log)
                    log.flush()
                    episodes.extend(rows)
                    if i % 8 == 0:
                        print(preset, i, flush=True)
            summary[preset] = summarize_panel(episodes, TEST_SEEDS, variants=VARIANTS)
    if checkpoint_digests(args) != digests:
        raise RuntimeError('A checkpoint changed during evaluation')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
