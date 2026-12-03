"""Compare one and two rounds of correction data with paired initializations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import torch

from pcg import PRESETS, generate_level
from .platform_experiment import MOVE_LIMIT, TRAIN_SEEDS, evaluate, load, prepare_worker
from .platform_policy import fit, play

TEST_SEEDS = range(9_500_000, 9_500_048)
INITIALIZATIONS = (1, 2, 3)


def collect(job):
    seed, first, second = job
    level = generate_level(seed, PRESETS['large'])
    expert, round_one, round_two = [], [], []
    play(level, 'waypoints', examples=expert, max_moves=MOVE_LIMIT)
    play(level, 'learned', load(first), corrections=round_one, max_moves=MOVE_LIMIT)
    play(level, 'learned', load(second), corrections=round_two, max_moves=MOVE_LIMIT)
    return seed, [[(features.tolist(), label) for features, label in data]
                  for data in (expert, round_one, round_two)]


def train(output, expert, first, second):
    rng = random.Random(1)
    half = min(len(expert) // 2, len(first), 2 * len(second))
    ordinary = rng.sample(expert, half * 2)
    old = rng.sample(first, half)
    replaced = half // 2
    shared = ordinary[:half]
    datasets = {
        'expert': ordinary,
        'round1': shared + old,
        'round2': shared + old[replaced:] + rng.sample(second, replaced),
    }
    sizes = dict(expert=len(expert), first_round=len(first), second_round=len(second),
                 per_model=2*half, replaced=replaced)
    (output / 'dataset.json').write_text(json.dumps(sizes, indent=2) + '\n')
    print(sizes, flush=True)
    paths = {}
    for arm, data in datasets.items():
        tensors = [(torch.tensor(matrix, dtype=torch.float32), label) for matrix, label in data]
        for seed in INITIALIZATIONS:
            order = random.Random(seed).sample(tensors, len(tensors))
            torch.manual_seed(seed)
            name = f'{arm}_s{seed}'
            paths[name] = output / f'{name}.pt'
            torch.save(fit(order).state_dict(), paths[name])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--first', type=Path, default=Path('runs/platform_v1/model.pt'))
    parser.add_argument('--second', type=Path, default=Path('runs/platform_v2/corrections.pt'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    prepare_worker()
    args.out.mkdir(parents=True, exist_ok=False)
    pools = [[], [], []]
    jobs = [(seed, args.first, args.second) for seed in TRAIN_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker) as workers:
        with (args.out / 'training.jsonl').open('x') as log:
            for seed, data in workers.map(collect, jobs, chunksize=2):
                for pool, examples in zip(pools, data):
                    pool.extend(examples)
                print(json.dumps(dict(seed=seed, counts=[len(examples) for examples in data])),
                      file=log, flush=True)
                if (seed - TRAIN_SEEDS.start + 1) % 16 == 0:
                    print('collected through', seed, flush=True)
        paths = train(args.out, *pools)
        with (args.out / 'episodes.jsonl').open('x') as log:
            for rows in workers.map(evaluate, [(seed, paths) for seed in TEST_SEEDS]):
                for row in rows:
                    print(json.dumps(row), file=log, flush=True)
                if (rows[0]['seed'] - TEST_SEEDS.start + 1) % 8 == 0:
                    print('evaluated through', rows[0]['seed'], flush=True)


if __name__ == '__main__':
    main()
