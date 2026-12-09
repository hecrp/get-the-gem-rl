"""Ghosts for the race: the network plays each map of the human pool once.

A ghost is not a video: it is the network's decisions on a map, the same
episode as its ``rl.expert_iteration evaluate --respawn start`` row (sampled at
temperature 1 with ``np.random.default_rng([233, seed])``). Each one is checked
by re-simulating the decisions with the engine alone
(``game.replay.simulate(respawn='start')``); one that does not match is written
with ``verified: false`` and never served.

    python -m rl.ghosts --model runs/ppo_rooms_start_20261208/ft_s12 --model-id ft_s12 \\
        --panel rooms_mv_8_hard:77000000:200 rooms_mv_8:77000000:200 --workers 6 --out runs/race

Under ``--out``: ``models.json`` (the registry of ghost networks),
``levels/<sha256>.json``, ``ghosts/<model_id>/<preset>_<seed>.json`` and
``unbuildable.jsonl``. A file already written is not computed again. Building a
hard map takes tens of seconds, which is why the pool is prepared beforehand.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path

from game.level import Level, canonical_json, level_hash
from game.replay import simulate
from game.replay_store import append_jsonl, atomic_write_json, atomic_write_text, read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
LABELS = {'ft_s12': 'Ronda 2 s12 + 10M con reinicio'}
TRAINED_ROOMS = 8                       # longer chains are out of distribution
ID_RE = re.compile(r'^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}$')


def _now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _commit() -> str | None:
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def model_folder(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def register(out: Path, model_id: str, model: str | None) -> str:
    """The folder of ``model_id`` from ``models.json``, adding it if new. The
    registry is the user's to edit; an entry is never overwritten."""
    registry = out / 'models.json'
    data = read_json(registry) if registry.exists() else {'default': model_id, 'models': []}
    if not isinstance(data, dict) or not isinstance(data.get('models'), list):
        raise SystemExit(f'{registry}: expected {{"default": ..., "models": [...]}}')
    entry = next((m for m in data['models'] if m.get('id') == model_id), None)
    if entry is None:
        if model is None:
            raise SystemExit(f'{model_id} is not in {registry}: pass --model')
        entry = {'id': model_id, 'label': LABELS.get(model_id, model_id), 'path': str(model),
                 'added': date.today().isoformat()}
        data['models'].append(entry)
        atomic_write_json(registry, data)
    elif model is not None and model_folder(model).resolve() != model_folder(entry['path']).resolve():
        raise SystemExit(f'{model_id} is registered as {entry["path"]}, not {model}: '
                         'give the other network its own --model-id')
    folder = model_folder(entry['path'])
    if not (folder / 'model.pt').exists() or not (folder / 'config.json').exists():
        raise SystemExit(f'{folder}: expected model.pt and config.json')
    return str(folder)


def cached_levels(out: Path) -> dict:
    """``{(preset, seed): sha256 hex}`` of the levels already on disk."""
    index = {}
    for path in (out / 'levels').glob('*.json'):
        data = read_json(path)
        if isinstance(data, dict) and 'preset' in data and 'seed' in data:
            index[data['preset'], data['seed']] = path.stem
    return index


def load_level(out: Path, hexdigest: str) -> Level | None:
    """The cached level, or None if missing or its content does not match its name."""
    data = read_json(out / 'levels' / f'{hexdigest}.json')
    if not isinstance(data, dict):
        return None
    data = {k: v for k, v in data.items() if k not in ('preset', 'seed')}
    try:
        level = Level.from_dict(data)
    except ValueError:
        return None
    return level if level_hash(level) == 'sha256:' + hexdigest else None


def store_level(out: Path, level: Level, preset: str, seed: int) -> str:
    digest = level_hash(level)
    path = out / 'levels' / f'{digest.split(":", 1)[1]}.json'
    if load_level(out, path.stem) is None:
        atomic_write_text(path, canonical_json(dict(level.to_dict(), preset=preset, seed=seed,
                                                    max_steps=level.max_steps)))
    return digest


def check_episode(level: Level, row: dict) -> list[str]:
    """Fields of an episode row (with ``actions``) that the engine alone does
    not reproduce; empty when the re-simulation matches."""
    t = simulate(level, row['actions'], frame_skip=row['frame_skip'], respawn='start', record=False)
    got = {'outcome': t.result, 'frames': t.engine_steps, 'deaths': t.deaths,
           'gem_frame': t.gem_step, 'room_frames': list(t.room_frames)}
    return [f'{k}: episode {row.get(k)!r}, re-simulation {v!r}'
            for k, v in got.items() if row.get(k) != v]


def ghost_map(job) -> dict:
    """Build (or load) one map, let the network play it and write its ghost."""
    from pcg.rooms import GenerationError
    from rl.expert_iteration import evaluate_episode
    from rl.ladder import level_for
    folder, model_id, preset, seed, out, hexdigest, commit = job
    out = Path(out)
    start = time.time()
    level = load_level(out, hexdigest) if hexdigest else None
    if level is None:
        try:
            level = level_for(preset, seed)
        except GenerationError as e:
            return {'preset': preset, 'seed': seed, 'unbuildable': str(e)}
    build_s = time.time() - start
    digest = store_level(out, level, preset, seed)
    row = evaluate_episode((folder, preset, seed, None, 1.0, 'start', 1.0, None, True), level=level)
    errors = check_episode(level, row)
    ghost = {'schema': SCHEMA, 'model_id': model_id, 'preset': preset, 'seed': seed,
             'level_hash': digest, 'frame_skip': row['frame_skip'], 'respawn': 'start',
             'actions': row['actions'], 'outcome': row['outcome'], 'frames': row['frames'],
             'deaths': row['deaths'], 'gem_frame': row['gem_frame'],
             'room_frames': row['room_frames'], 'rooms': row.get('rooms'),
             'verified': not errors, 'git_commit': commit, 'created_at': _now()}
    if (row.get('rooms') or 0) > TRAINED_ROOMS:
        ghost['ood'] = True
    atomic_write_json(out / 'ghosts' / model_id / f'{preset}_{seed}.json', ghost, indent=None)
    return {'preset': preset, 'seed': seed, 'outcome': row['outcome'], 'frames': row['frames'],
            'deaths': row['deaths'], 'verified': not errors, 'errors': errors,
            'build_s': round(build_s, 1), 'seconds': round(time.time() - start, 1)}


def panels(args) -> list[tuple[str, int, int]]:
    from pcg import ALL_PRESETS
    if args.panel:
        if args.presets:
            raise SystemExit('--panel and --presets are exclusive')
        specs = [spec.split(':') for spec in args.panel]
        if any(len(s) != 3 for s in specs):
            raise SystemExit('--panel: expected PRESET:START_SEED:COUNT')
        out = [(p, int(s), int(n)) for p, s, n in specs]
    elif args.presets:
        out = [(p, args.start_seed, args.num) for p in args.presets.split(',') if p]
    else:
        raise SystemExit('give --panel or --presets')
    unknown = sorted({p for p, _, _ in out} - set(ALL_PRESETS))
    if unknown:
        raise SystemExit(f'unknown presets: {", ".join(unknown)}')
    return out


def run(args) -> dict:
    if not ID_RE.match(args.model_id) or '..' in args.model_id:
        raise SystemExit('--model-id: letters, digits, "_", "-" and "."')
    wanted = panels(args)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    folder = register(out, args.model_id, args.model)
    levels = cached_levels(out)
    records, _ = read_jsonl(out / 'unbuildable.jsonl')
    unbuildable = {(r.get('preset'), r.get('seed')) for r in records}
    commit = _commit()
    jobs, skipped = [], 0
    for preset, start, count in wanted:
        for seed in range(start, start + count):
            if (preset, seed) in unbuildable or \
                    (out / 'ghosts' / args.model_id / f'{preset}_{seed}.json').exists():
                skipped += 1
                continue
            jobs.append((folder, args.model_id, preset, seed, str(out),
                         levels.get((preset, seed)), commit))
    summary = {'maps': len(jobs), 'already_done': skipped, 'verified': 0, 'unverified': 0,
               'unbuildable': 0, 'failed': 0}
    print(f'{len(jobs)} maps to play, {skipped} already done', flush=True)

    def record(row):
        if 'unbuildable' in row:
            summary['unbuildable'] += 1
            append_jsonl(out / 'unbuildable.jsonl',
                         [{'preset': row['preset'], 'seed': row['seed'],
                           'error': row['unbuildable'], 'at': _now()}])
        else:
            summary['verified' if row['verified'] else 'unverified'] += 1
            if not row['verified']:
                print(f'NOT VERIFIED {row["preset"]} {row["seed"]}: {"; ".join(row["errors"])}',
                      file=sys.stderr, flush=True)
        print(json.dumps(row), flush=True)

    if args.workers <= 1:
        for job in jobs:
            record(ghost_map(job))
    elif jobs:
        pool = ProcessPoolExecutor(args.workers)
        try:
            futures = {pool.submit(ghost_map, job): job for job in jobs}
            for future in as_completed(futures):
                try:
                    record(future.result())
                except Exception as exc:                # one bad map does not stop the pool
                    summary['failed'] += 1
                    preset, seed = futures[future][2:4]
                    print(f'FAILED {preset} {seed}: {exc!r}', file=sys.stderr, flush=True)
        except BaseException:                            # stopped: leave no worker behind
            pool.shutdown(wait=False, cancel_futures=True)
            for child in multiprocessing.active_children():
                child.terminate()
            raise
        pool.shutdown()
    print(json.dumps(summary), flush=True)
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', help='run folder (config.json + model.pt); optional for a '
                                    'model id already in models.json')
    ap.add_argument('--model-id', required=True)
    ap.add_argument('--panel', nargs='+', help='PRESET:START_SEED:COUNT')
    ap.add_argument('--presets', help='comma-separated presets, with --start-seed and --num')
    ap.add_argument('--start-seed', type=int, default=77_000_000)
    ap.add_argument('--num', type=int, default=20)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', default=str(ROOT / 'runs' / 'race'))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    summary = run(args)
    return 1 if summary['failed'] or summary['unverified'] else 0


if __name__ == '__main__':
    sys.exit(main())
