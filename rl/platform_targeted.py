"""Compare periodically sampled expert corrections with loop-triggered labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import torch

from pcg import PRESETS, generate_level
from .platform_corrections import INITIALIZATIONS
from .platform_experiment import MOVE_LIMIT, TRAIN_SEEDS, evaluate, load, prepare_worker
from .platform_policy import fit, play, position_key

TEST_SEEDS = range(9_600_000, 9_600_048)
LOOP_WINDOW = 24
MAX_REPLACEMENTS = 1_200


def cell(state):
    return position_key(state.player_x, state.player_y, state.gem_collected)


class LoopLabels:
    def __init__(self):
        self.last_seen = {}
        self.labeled = set()
        self.periodic = []
        self.targeted = []

    def __call__(self, step, waypoint, start, moves, picked, matrix, label):
        origin = cell(start)
        edge = waypoint, origin, cell(moves[picked].state)
        option = waypoint, origin, cell(moves[label].state)
        if edge != option and step - self.last_seen.get(option, -LOOP_WINDOW - 1) > LOOP_WINDOW:
            if step % 4 == 0:
                self.periodic.append((matrix, label))
            recent = step - self.last_seen.get(edge, -LOOP_WINDOW - 1) <= LOOP_WINDOW
            if recent and edge not in self.labeled:
                self.targeted.append((matrix, label))
                self.labeled.add(edge)
        self.last_seen[edge] = step


def collect(job):
    seed, checkpoint = job
    level = generate_level(seed, PRESETS['large'])
    expert = []
    play(level, 'waypoints', examples=expert, max_moves=MOVE_LIMIT)
    labels = LoopLabels()
    learner = play(level, 'learned', load(checkpoint), max_moves=MOVE_LIMIT,
                   correction_observer=labels)
    info = dict(seed=seed, learner_won=learner['win'], learner_gem=learner['gem'])
    return info, [[(matrix.tolist(), label) for matrix, label in bucket]
                  for bucket in (expert, labels.periodic, labels.targeted)]


def train(out, expert, periodic, targeted):
    rng = random.Random(1)
    n = min(len(periodic), len(targeted), len(expert) // 8, MAX_REPLACEMENTS)
    if not n:
        raise RuntimeError('No eligible correction labels')
    control = list(expert)
    rng.shuffle(control)
    base = control[:-n]
    datasets = {'expert': control, 'periodic': base + rng.sample(periodic, n),
                'targeted': base + rng.sample(targeted, n)}
    config = dict(expert=len(expert), periodic=len(periodic), targeted=len(targeted),
                  per_model=len(expert), replaced=n)
    (out / 'dataset.json').write_text(json.dumps(config, indent=2) + '\n')
    print(config, flush=True)
    paths = {}
    for name, data in datasets.items():
        data = [(torch.tensor(matrix, dtype=torch.float32), label) for matrix, label in data]
        for seed in INITIALIZATIONS:
            order = random.Random(seed).sample(data, len(data))
            torch.manual_seed(seed)
            run = f'{name}_s{seed}'
            paths[run] = out / f'{run}.pt'
            torch.save(fit(order).state_dict(), paths[run])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/platform_v3/expert_s3.pt'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    prepare_worker()
    args.out.mkdir(parents=True, exist_ok=False)
    pools = [[], [], []]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker) as workers:
        with (args.out / 'training.jsonl').open('x') as log:
            for info, data in workers.map(collect, [(seed, args.checkpoint) for seed in TRAIN_SEEDS],
                                          chunksize=2):
                for group, records in zip(pools, data):
                    group.extend(records)
                print(json.dumps(dict(info, counts=[len(records) for records in data])),
                      file=log, flush=True)
                if (info['seed'] - TRAIN_SEEDS.start + 1) % 16 == 0:
                    print('collected through', info['seed'], flush=True)
        paths = train(args.out, *pools)
        with (args.out / 'episodes.jsonl').open('x') as log:
            for rows in workers.map(evaluate, [(seed, paths) for seed in TEST_SEEDS]):
                for row in rows:
                    print(json.dumps(row), file=log, flush=True)
                if (rows[0]['seed'] - TEST_SEEDS.start + 1) % 8 == 0:
                    print('evaluated through', rows[0]['seed'], flush=True)


if __name__ == '__main__':
    main()
