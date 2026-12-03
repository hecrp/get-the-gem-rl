"""Extend the landing PPO pilot and select one shared budget on validation maps."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .platform_ppo import SEEDS, evaluate, prepare_worker, train

STAGES = (60000, 90000, 120000)


def panel(pool, path, seeds, actors):
    wins = Counter()
    with path.open('x') as log:
        for index, rows in enumerate(pool.map(evaluate, [(s, actors) for s in seeds]), 1):
            for row in rows:
                wins[row['mode']] += int(row['win'])
                print(json.dumps(row), file=log, flush=True)
            if index % 16 == 0:
                print(path.stem, index, flush=True)
    return wins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('runs/platform_ppo_v1'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    prepare_worker()
    args.out.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.pilot / 'config.json').read_text())
    actors = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker) as pool:
        for seed in SEEDS:
            history = list(map(json.loads, (args.pilot/f'train_s{seed}.jsonl').read_text().splitlines()))
            pilot = args.pilot/f'ppo_s{seed}.pt'
            train(pool, seed, pilot, config['temperature'], args.out,
                  initial_moves=sum(row['moves'] for row in history),
                  first_map=max(row['seed'] for row in history)+1, target=STAGES[-1], milestones=STAGES)
            actors[f'30000_s{seed}'] = pilot, 15
            for stage in STAGES:
                actors[f'{stage}_s{seed}'] = args.out/f'actor_{stage}_s{seed}.pt', 15
        wins = panel(pool, args.out/'validation.jsonl', range(8_600_000,8_600_032), actors)
        totals = {stage: sum(wins[f'{stage}_s{s}'] for s in SEEDS) for stage in (30000,*STAGES)}
        chosen = max(totals, key=lambda stage: (totals[stage], -stage))
        print('validation', totals, 'selected', chosen, flush=True)
        (args.out/'selection.json').write_text(json.dumps(dict(totals=totals, selected=chosen)))
        test = {}
        for seed in SEEDS:
            test[f'parent_s{seed}'] = Path(config['source'])/f'lookahead_128_s{seed}.pt', 15
            for stage in {30000,chosen}:
                test[f'{stage}_s{seed}'] = actors[f'{stage}_s{seed}']
        panel(pool, args.out/'test.jsonl', range(9_900_000,9_900_128), test)


if __name__ == '__main__':
    main()
