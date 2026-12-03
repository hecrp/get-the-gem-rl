"""Summarize matched checkpoints on independent maps; resample both maps and training seeds."""
import argparse
import json
from pathlib import Path

import numpy as np

from rl.v2_diagnosis import write_json


def read_panel(folder):
    rows = [json.loads(line) for line in (folder / 'episodes.jsonl').read_text().splitlines()]
    keys = [(r['seed'], r['hash'], r['layout']) for r in rows]
    if len(set(keys)) != len(keys) or len(rows) != json.loads((folder/'summary.json').read_text())['all']['n']:
        raise ValueError(f'incomplete or duplicate episodes in {folder}')
    wins = np.asarray([r['outcome'] == 'won' for r in rows], dtype=int)
    phases = dict(maps=len(rows), wins=int(wins.sum()),
                  pickups=sum(r['pickup'] is not None for r in rows),
                  seen_without_pickup=sum(r['first_gem'] is not None and r['pickup'] is None for r in rows),
                  timeout_with_gem=sum(r['outcome'] == 'timeout' and r['pickup'] is not None for r in rows))
    return keys, wins, phases


def summarize(root, variant, seeds):
    result = {}
    for preset in ('v2_huge', 'huge'):
        folder = root / 'comparison' / preset
        keys, _, parent_phases = read_panel(folder / 'parent')
        changes, pairs = [], []
        for seed in seeds:
            control_keys, control, control_phases = read_panel(folder / f'control_s{seed}')
            trial_keys, trial, trial_phases = read_panel(folder / f'{variant}_s{seed}')
            if control_keys != keys or trial_keys != keys:
                raise ValueError('panels differ between arms')
            changes.append(trial - control)
            pairs.append(dict(seed=seed, control=control_phases, treatment=trial_phases,
                              gained=int(((trial == 1) & (control == 0)).sum()),
                              lost=int(((trial == 0) & (control == 1)).sum())))
        changes = np.stack(changes)
        rng = np.random.default_rng(449)
        n = len(keys)
        draw_seeds = rng.integers(len(seeds), size=(5000, len(seeds), 1))
        draw_maps = rng.integers(n, size=(5000, 1, n))
        draws = changes[draw_seeds, draw_maps].mean(axis=(1, 2))
        result[preset] = dict(maps=n, parent=parent_phases, pairs=pairs,
                              delta_pp=float(100*changes.mean()),
                              paired_bootstrap_95_pp=(100*np.quantile(draws, [.025, .975])).tolist())
        if preset == 'v2_huge':
            door = np.array([layout.split('/')[-1] for _, _, layout in keys])
            result[preset]['by_door'] = {
                placement: dict(maps=int((door == placement).sum()),
                                delta_pp=float(100*changes[:, door == placement].mean()))
                for placement in sorted(set(door))}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--variant', default='clock')
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 12, 13])
    args = parser.parse_args()
    write_json(args.root / f'comparison_{args.variant}.json', summarize(args.root, args.variant, args.seeds))
