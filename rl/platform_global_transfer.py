"""Freeze the large-map imitation checkpoints and evaluate them across presets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from pcg import GENERATOR_VERSION, PRESETS
from .platform_experiment import MOVE_LIMIT, prepare_worker
from .platform_global_map import SEEDS, VARIANTS, evaluate, summarize


TRANSFER_PRESETS = ('wide', 'tall', 'huge')
TRANSFER_SEEDS = range(10_200_000, 10_200_048)


def freeze(source, out):
    directory = out / 'checkpoints'
    directory.mkdir()
    paths, hashes = {}, {}
    for variant in VARIANTS:
        for seed in SEEDS:
            name = f'{variant}_s{seed}'
            path = directory / f'{name}.pt'
            data = (source / path.name).read_bytes()
            path.write_bytes(data)
            path.chmod(0o444)
            hashes[name] = sha256(data).hexdigest()
            paths[name] = variant, path
    manifest = dict(source=str(source), sha256=hashes, generator=GENERATOR_VERSION,
                    presets={p: asdict(PRESETS[p]) for p in TRANSFER_PRESETS},
                    seed_start=TRANSFER_SEEDS.start, seed_stop_exclusive=TRANSFER_SEEDS.stop,
                    initializations=SEEDS, max_maneuvers=MOVE_LIMIT, selection='greedy')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return paths, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/platform_global_map_v1'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    paths, hashes = freeze(args.source, args.out)
    jobs = [(seed, paths) for seed in TRANSFER_SEEDS]
    summary = {}
    with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
        for preset in TRANSFER_PRESETS:
            episodes = []
            with (args.out / f'{preset}.jsonl').open('x') as log:
                for i, rows in enumerate(pool.map(partial(evaluate, preset=preset), jobs), 1):
                    for row in rows:
                        print(json.dumps(row), file=log)
                    log.flush()
                    episodes.extend(rows)
                    if i % 8 == 0:
                        print(preset, i, flush=True)
            summary[preset] = summarize(episodes, TRANSFER_SEEDS)
    for name, (_, path) in paths.items():
        if sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise RuntimeError(f'Frozen checkpoint changed: {name}')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
