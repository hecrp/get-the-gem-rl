"""Compare return memory, more expert routes, and labels from learner rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import torch

from pcg import PRESETS, generate_level
from .platform_policy import fit, make_model, play

MOVE_LIMIT = 360
TRAIN_SEEDS = range(200, 328)
TEST_SEEDS = range(9_400_000, 9_400_048)


def prepare_worker():
    torch.set_num_threads(1)


def load(path):
    model = make_model()
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval()


def collect(job):
    seed, checkpoint = job
    level = generate_level(seed, PRESETS['large'])
    ordinary, corrected = [], []
    teacher = play(level, 'waypoints', examples=ordinary, max_moves=MOVE_LIMIT)
    student = play(level, 'learned', load(checkpoint), max_moves=MOVE_LIMIT, corrections=corrected)
    info = dict(seed=seed, teacher_win=teacher['win'], student_win=student['win'],
                teacher_gem=teacher['gem'], student_gem=student['gem'],
                teacher_examples=len(ordinary), corrected_examples=len(corrected))
    # Small lists are cheaper to serialize than individual tensor storages.
    return info, [(x.tolist(), i) for x, i in ordinary], [(x.tolist(), i) for x, i in corrected]


def evaluate(job):
    seed, paths = job
    level = generate_level(seed, PRESETS['large'])
    rows = []
    for name, checkpoint in paths.items():
        mode = 'waypoints' if checkpoint is None else 'learned'
        model = None if checkpoint is None else load(checkpoint)
        result = play(level, mode, model, max_moves=MOVE_LIMIT, memory=name == 'return_memory')
        rows.append(dict(seed=seed, mode=name, clock=level.max_steps, **result))
    return rows


def train(output, ordinary, corrected):
    rng = random.Random(1)
    count = min(len(ordinary) // 2, len(corrected))
    selected = rng.sample(ordinary, count * 2)
    datasets = {
        'more_expert': selected,
        'corrections': selected[:count] + rng.sample(corrected, count),
    }
    print(f'labels: teacher {len(ordinary)}, corrections {len(corrected)}, per model {count*2}',
          flush=True)
    for name, data in datasets.items():
        rng.shuffle(data)
        torch.manual_seed(1)
        model = fit([(torch.tensor(matrix, dtype=torch.float32), label) for matrix, label in data])
        torch.save(model.state_dict(), output / f'{name}.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/platform_v1/model.pt'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    prepare_worker()
    args.out.mkdir(parents=True, exist_ok=False)
    paths = {'original': args.checkpoint, 'return_memory': args.checkpoint, 'waypoints': None}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker) as pool:
        ordinary, corrected = [], []
        with (args.out / 'training.jsonl').open('w') as log:
            jobs = [(seed, args.checkpoint) for seed in TRAIN_SEEDS]
            for info, expert, corrections in pool.map(collect, jobs, chunksize=2):
                print(json.dumps(info), file=log, flush=True)
                ordinary += expert
                corrected += corrections
                if (info['seed'] - TRAIN_SEEDS.start + 1) % 16 == 0:
                    print('collected through', info['seed'], flush=True)
        train(args.out, ordinary, corrected)
        paths.update({name: args.out / f'{name}.pt' for name in ('more_expert', 'corrections')})
        with (args.out / 'episodes.jsonl').open('w') as log:
            for rows in pool.map(evaluate, [(seed, paths) for seed in TEST_SEEDS]):
                for row in rows:
                    print(json.dumps(row), file=log, flush=True)
                if (rows[0]['seed'] - TEST_SEEDS.start + 1) % 8 == 0:
                    print('evaluated through', rows[0]['seed'], flush=True)


if __name__ == '__main__':
    main()
