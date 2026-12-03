"""Compare dataset size and second-maneuver features under matched optimization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from game import Game
from game.constants import TILE_SIZE
from pcg import PRESETS, generate_level
from .platform_experiment import MOVE_LIMIT, prepare_worker
from .platform_policy import candidates, fit, make_model, play, position_key

TRAIN_SEEDS = range(200, 712)
TEST_SEEDS = range(9_700_000, 9_700_128)
UPDATES = 900
SEEDS = (1, 2, 3)


class Continuations:
    def __init__(self, level, effort):
        self.scratch = Game(level)
        self.effort = effort
        self.cache = {}
        self.max_steps = level.max_steps

    def __call__(self, game, moves, visits):
        rows = []
        for move in moves:
            state = move.state
            if state.won:
                rows.append((0., 0., 0.))
                continue
            # A probe schedule contains at most 119 frames. Larger remaining budgets
            # leave the same candidate geometry and terminal outcomes.
            remaining = min(119, self.max_steps - state.step_count)
            key = (*move.position, state.velocity_y, state.gem_collected, remaining)
            if key not in self.cache:
                options = candidates(self.scratch, state, probes=True, effort=self.effort)
                destinations = [(option.position[1], position_key(
                    *option.position, option.state.gem_collected), option.state.won) for option in options]
                self.cache[key] = destinations
            options = self.cache[key]
            y = move.position[1]
            exits = [other_y for other_y, _, _ in options if abs(other_y - y) >= TILE_SIZE]
            gain = max((y - other_y for other_y in exits), default=0)
            unvisited = any(won or not visits[cell] for _, cell, won in options)
            rows.append((float(bool(exits)), max(0, gain)/64, float(unvisited)))
        return torch.tensor(rows, dtype=torch.float32)


def collect(seed):
    level = generate_level(seed, PRESETS['large'])
    examples, frames = [], [0]
    teacher = play(level, 'waypoints', examples=examples, max_moves=MOVE_LIMIT,
                   extra_features=Continuations(level, frames))
    return (dict(seed=seed, win=teacher['win'], examples=len(examples), simulated_frames=frames[0]),
            [(x.tolist(), label) for x, label in examples])


def train(out, data):
    paths = {}
    for count in (128, 512):
        for lookahead in (False, True):
            inputs = 15 if lookahead else 12
            matrix = [(torch.tensor(rows, dtype=torch.float32)[:, :inputs].contiguous(), label)
                      for rows, label in data[count]]
            for seed in SEEDS:
                order = random.Random(seed).sample(matrix, len(matrix))
                torch.manual_seed(seed)
                model = fit(order, updates=UPDATES)
                name = f'{"lookahead" if lookahead else "local"}_{count}_s{seed}'
                paths[name] = (out / f'{name}.pt', inputs)
                torch.save(model.state_dict(), paths[name][0])
                print('trained', name, flush=True)
    return paths


def evaluate_episode(level, checkpoint, inputs, *, max_moves=MOVE_LIMIT, **play_options):
    model = make_model(inputs)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    cost = [0]
    start = perf_counter()
    extra = Continuations(level, cost) if inputs == 15 else None
    result = play(level, 'learned', model.eval(), max_moves=max_moves,
                  extra_features=extra, effort=cost, **play_options)
    elapsed = perf_counter() - start
    return dict(pickup=verify_episode(level, result), seconds=elapsed,
                simulated_frames=cost[0], **result)


def verify_episode(level, result):
    # Verify the saved action trace and count the exact pickup frame.
    game = Game(level, seed=0)
    pickup = None
    frame = 0
    for choice in result['choices']:
        end = frame + choice['frames']
        for action in result['actions'][frame:end]:
            assert not game.is_done
            game.step(action)
            frame += 1
            if pickup is None and game.has_gem:
                pickup = frame
        assert (game.player.x, game.player.y) == tuple(choice['position'])
    assert frame == len(result['actions'])
    assert (game.is_won, game.has_gem, game.is_timeout) == (
        result['win'], result['gem'], result['timeout'])
    return pickup


def evaluate(job):
    seed, paths = job
    level = generate_level(seed, PRESETS['large'])
    return [dict(seed=seed, mode=name, **evaluate_episode(level, checkpoint, inputs))
            for name, (checkpoint, inputs) in paths.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    prepare_worker()
    args.out.mkdir(parents=True, exist_ok=False)
    all_examples = []
    datasets = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker) as workers:
        with (args.out / 'training.jsonl').open('x') as log:
            for info, examples in workers.map(collect, TRAIN_SEEDS, chunksize=2):
                print(json.dumps(info), file=log, flush=True)
                all_examples.extend(examples)
                count = info['seed'] - TRAIN_SEEDS.start + 1
                if count in (128, 512):
                    datasets[count] = list(all_examples)
                if count % 32 == 0:
                    print('collected', count, flush=True)
        paths = train(args.out, datasets)
        with (args.out / 'episodes.jsonl').open('x') as log:
            for i, rows in enumerate(workers.map(evaluate, [(seed, paths) for seed in TEST_SEEDS]), 1):
                for row in rows:
                    print(json.dumps(row), file=log, flush=True)
                if i % 8 == 0:
                    print('evaluated', i, flush=True)


if __name__ == '__main__':
    main()
