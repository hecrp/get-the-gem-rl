"""Pre-generated levels on disk, served as an ordinary ``LevelDistribution``.

Generating a ``v2_huge`` level takes about two seconds, and training on
unbounded seeds generates one at every reset: hours over a long run. A cache
holds the levels of a seed range ``[start_seed, start_seed + count)``, generated
once in parallel, as zlib-compressed JSON (about 2 KB per huge level).
``CachedLevelDistribution`` draws exactly the seeds, levels and ``LevelRef``\\ s
that ``LevelDistribution`` would for the same config, start seed and size; it
only skips the generation. Seeds outside the cache are generated as usual.

    python -m pcg.level_cache build --preset v2_huge --start-seed 2000000 \\
        --count 20000 --workers 12 --out runs/level_cache/v2_huge_2000000_20000.levels
"""
from __future__ import annotations

import argparse
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game import Level

from . import ALL_PRESETS, LevelDistribution, pcg_ref

MAGIC = b'GTG-LEVEL-CACHE 1\n'


def _provenance(config, preset):
    """The config part of a level's ref (everything but the seed)."""
    ref = pcg_ref(0, config, preset)
    ref.pop('seed', None)
    return ref


def read_header(path):
    with open(path, 'rb') as fh:
        if fh.readline() != MAGIC:
            raise ValueError(f'{path}: not a level cache')
        return json.loads(fh.readline())


class CachedLevelDistribution(LevelDistribution):
    def __init__(self, config, start_seed: int = 0, num_levels: int = 0, *, path,
                 cache_size: int = 256, preset: str | None = None):
        super().__init__(config, start_seed, num_levels, cache_size, preset=preset)
        self.cache_path = str(path)
        with open(path, 'rb') as fh:
            if fh.readline() != MAGIC:
                raise ValueError(f'{path}: not a level cache')
            header = json.loads(fh.readline())
            self._blob = fh.read()
        if header['provenance'] != json.loads(json.dumps(_provenance(config, self.preset))):
            raise ValueError(f'{path}: built for another generator config or version')
        self._first = header['start_seed']
        self._offsets = header['offsets']
        if num_levels and not (self._first <= start_seed and
                               start_seed + num_levels <= self._first + len(self._offsets) - 1):
            raise ValueError(f'{path}: holds seeds [{self._first}, {self._first + len(self._offsets) - 1}), '
                             f'not [{start_seed}, {start_seed + num_levels})')

    def _generate(self, seed: int):
        i = seed - self._first
        if 0 <= i < len(self._offsets) - 1:
            raw = zlib.decompress(self._blob[self._offsets[i]:self._offsets[i + 1]])
            return Level.from_dict(json.loads(raw))
        return super()._generate(seed)


def _one(job):
    preset, seed = job
    level = LevelDistribution(ALL_PRESETS[preset], seed).get(0)
    return zlib.compress(json.dumps(level.to_dict(), separators=(',', ':')).encode(), 6)


def build(preset, start_seed, count, out, workers=8):
    config = ALL_PRESETS[preset]
    blobs = []
    with ProcessPoolExecutor(workers) as pool:
        for i, blob in enumerate(pool.map(_one, [(preset, start_seed + k) for k in range(count)],
                                          chunksize=8)):
            blobs.append(blob)
            if (i + 1) % 500 == 0:
                print(f'{i + 1}/{count} levels', flush=True)
    offsets = [0]
    for b in blobs:
        offsets.append(offsets[-1] + len(b))
    header = dict(preset=preset, start_seed=start_seed, count=count, offsets=offsets,
                  provenance=_provenance(config, preset))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    with open(tmp, 'wb') as fh:
        fh.write(MAGIC)
        fh.write(json.dumps(header).encode() + b'\n')
        for b in blobs:
            fh.write(b)
    tmp.rename(out)
    print(f'wrote {count} levels, {offsets[-1] / 1e6:.1f} MB, to {out}', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--preset', required=True)
    b.add_argument('--start-seed', type=int, required=True)
    b.add_argument('--count', type=int, required=True)
    b.add_argument('--workers', type=int, default=8)
    b.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    build(a.preset, a.start_seed, a.count, a.out, a.workers)


if __name__ == '__main__':
    main()
