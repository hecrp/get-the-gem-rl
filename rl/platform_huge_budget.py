"""Extend the frozen global-map losses on huge levels to 720 maneuvers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

from .platform_experiment import MOVE_LIMIT, prepare_worker
from .platform_global_map import evaluate


def extend(job):
    original, source = job
    name, seed = original['mode'], original['seed']
    result, = evaluate((seed, {name: ('map', source / 'checkpoints' / f'{name}.pt')}),
                       preset='huge', max_moves=2 * MOVE_LIMIT)
    assert result['actions'][:len(original['actions'])] == original['actions']
    assert json.loads(json.dumps(result['choices'][:MOVE_LIMIT])) == original['choices']
    return dict(original_simulated_frames=original['simulated_frames'],
                original_pickup=original['pickup'], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/platform_global_transfer_v1'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    with (args.source / 'huge.jsonl').open() as log:
        jobs = [(row, args.source) for row in map(json.loads, log)
                if row['mode'].startswith('map_') and not row['win']]
    if not jobs or any(len(row['choices']) != MOVE_LIMIT for row, _ in jobs):
        raise ValueError('Expected frozen map losses at the original maneuver limit')
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
        with (args.out / 'episodes.jsonl').open('x') as log:
            for i, row in enumerate(pool.map(extend, jobs), 1):
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                if i % 8 == 0 or i == len(jobs):
                    print('extended', i, '/', len(jobs), flush=True)
    winning_moves = [len(row['choices']) for row in rows if row['win']]
    summary = dict(losses=len(rows), recovered_wins=len(winning_moves),
                   new_pickups=sum(row['gem'] and row['original_pickup'] is None for row in rows),
                   median_winning_maneuvers=median(winning_moves) if winning_moves else None,
                   additional_simulated_frames=sum(r['simulated_frames'] -
                                                   r['original_simulated_frames'] for r in rows))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
