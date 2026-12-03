"""Retrospectively extend imitation losses under the standard engine clock."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from pcg import PRESETS, generate_level
from .platform_experiment import MOVE_LIMIT, prepare_worker
from .platform_lookahead import evaluate_episode

EXTENDED_LIMIT = 2 * MOVE_LIMIT


def extend(job):
    original, checkpoint = job
    seed = original['seed']
    level = generate_level(seed, PRESETS['large'])
    result = evaluate_episode(level, checkpoint, 15, max_moves=EXTENDED_LIMIT)
    assert result['actions'][:len(original['actions'])] == original['actions']
    assert json.loads(json.dumps(result['choices'][:MOVE_LIMIT])) == original['choices']
    return dict(seed=seed, mode=original['mode'], clock=level.max_steps,
                original_frames=len(original['actions']), original_pickup=original['pickup'],
                original_simulated_frames=original['simulated_frames'], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--test', type=Path, default=Path('runs/platform_ppo_stages_v1/test.jsonl'))
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/platform_lookahead_v2'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    jobs = []
    with args.test.open() as source:
        for line in source:
            row = json.loads(line)
            if not row['mode'].startswith('parent_') or row['win']:
                continue
            if len(row['choices']) != MOVE_LIMIT or row['timeout']:
                raise ValueError('Expected imitation losses at the maneuver limit')
            initialization = row['mode'].removeprefix('parent_')
            jobs.append((row, args.checkpoints / f'lookahead_128_{initialization}.pt'))
    if not jobs:
        raise ValueError('No imitation losses in the supplied test log')
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'episodes.jsonl').open('x') as log:
        with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
            for count, row in enumerate(pool.map(extend, jobs), 1):
                print(json.dumps(row), file=log, flush=True)
                if count % 8 == 0 or count == len(jobs):
                    print(f'{count}/{len(jobs)}', flush=True)


if __name__ == '__main__':
    main()
