"""The race against the network: the map pool, the live game and its records.

The human plays a room-chain map on the server's engine over a WebSocket, one
engine step per tick at 60 Hz, while the browser draws the network's episode on
the same map as a ghost (``rl.ghosts``, computed beforehand: this process never
imports torch). A death restarts the level against the same clock
(``game.rules.restart_keep_clock``) and the score is the number of engine
frames, so lag never changes it. Every race is re-simulated from its actions
before it is saved as verified.

Everything lives under ``<runs>/race/``: ``models.json``, ``levels/``,
``ghosts/<model>/``, ``human/<player>/`` and ``rows/<player>/``.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import re
import secrets
import subprocess
import threading
import time
import unicodedata
from collections import OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response

from game import Game
from game.actions import keys_to_action
from game.camera import viewport
from game.level import Level, level_hash
from game.replay import _flags, rle_encode, simulate
from game.replay_store import (_locked, append_jsonl, atomic_write_json, read_json, read_jsonl,
                               store_level)
from game.rules import RoomTimes, restart_keep_clock, room_of

from .stats import sign_test, summary, wilson
from .store import RACE_DIR

log = logging.getLogger(__name__)

PRESET_ORDER = ('rooms_mv_4', 'rooms_mv_8', 'rooms_mv_8_hard', 'rooms_var_8', 'rooms_8_max',
                'rooms_15_max')
MIX = PRESET_ORDER[:5]                          # the rotation of "Mezcla"
MODES = ('sample', 'free', 'repeat')
POOL_SEEDS = range(77_000_000, 78_000_000)      # the human pool: never trained or chosen on
TRAIN_SEEDS = range(3_000_000, 3_008_000)
LOW_POOL = 10                                   # unplayed maps below which the UI warns
FPS = 60
DT = 1.0 / FPS
ID_RE = re.compile(r'^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}$')
RACE_ID_RE = re.compile(r'^\d{8}-\d{4}-\d{4,}$')
PLAYER_RE = re.compile(r'^[^\W_][\w-]{0,31}$')
MAX_MESSAGE = 4096
ROOT = Path(__file__).resolve().parents[1]


def _now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def git_commit() -> str | None:
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


class RaceError(ValueError):
    def __init__(self, detail: str, code: str = 'invalid_request', status: int = 422):
        super().__init__(detail)
        self.detail, self.code, self.status = detail, code, status


def player_name(name) -> str:
    """The stored form of a player's name (NFC, lower case: it is a folder)."""
    if isinstance(name, str):
        name = unicodedata.normalize('NFC', name.strip()).lower()
        if PLAYER_RE.match(name):
            return name
    raise RaceError('player: 1 to 32 letters, digits, "_" or "-", starting with a letter or digit')


def seed_range(seed: int) -> str:
    if seed in POOL_SEEDS:
        return 'pool'
    if 76_000_000 <= seed < 77_000_000:
        return 'fresh_eval'
    if 70_000_000 <= seed < 76_000_000:
        return 'dev_panel'
    return 'train' if seed in TRAIN_SEEDS else 'other'


def head_to_head(result: str, frames, ghost_outcome: str, ghost_frames) -> tuple:
    """``(winner, delta_frames)``: if only one wins, that one; if both win, the
    fewer frames (``'tie'`` when equal); if neither, ``'both_timeout'``. Both
    are ``None`` for a race that was not finished. ``delta_frames`` is human
    minus ghost, only when both won."""
    if result not in ('won', 'timeout'):
        return None, None
    human, ghost = result == 'won', ghost_outcome == 'won'
    if human and ghost:
        delta = frames - ghost_frames
        return ('human' if delta < 0 else 'ghost' if delta > 0 else 'tie'), delta
    if human or ghost:
        return ('human' if human else 'ghost'), None
    return 'both_timeout', None


def _rle(values) -> list:
    out: list = []
    for v in values:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


# -- the pool: levels and ghosts prepared by rl.ghosts --------------------------

class Pool:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.RLock()
        self._files: dict = {}                      # ghost path -> (stat, ghost or None)
        self._levels: OrderedDict = OrderedDict()   # hex -> Level
        self._trajectories: OrderedDict = OrderedDict()
        self.rejected: set = set()                  # (model_id, preset, seed) that failed a check

    def registry(self) -> dict:
        data = read_json(self.root / 'models.json')
        if not isinstance(data, dict) or not isinstance(data.get('models'), list):
            return {'default': None, 'models': []}
        models = [m for m in data['models']
                  if isinstance(m, dict) and ID_RE.match(str(m.get('id', '')))]
        default = data.get('default')
        if default not in [m['id'] for m in models]:
            default = models[0]['id'] if models else None
        return {'default': default, 'models': models}

    def model(self, model_id) -> dict:
        registry = self.registry()
        model_id = model_id or registry['default']
        for m in registry['models']:
            if m['id'] == model_id:
                return m
        raise RaceError(f'model {model_id!r} is not in runs/race/models.json', 'unknown_model', 404)

    def all_ghosts(self, model_id: str) -> dict:
        """``{(preset, seed): ghost}`` of every ghost file of a model, verified or not."""
        out = {}
        folder = self.root / 'ghosts' / model_id
        try:
            paths = list(folder.glob('*.json'))
        except OSError:
            paths = []
        for path in paths:
            try:
                st = path.stat()
            except OSError:
                continue
            key = (st.st_mtime_ns, st.st_size)
            hit = self._files.get(path)
            if hit is None or hit[0] != key:
                g = read_json(path)
                ok = (isinstance(g, dict) and path.stem == f'{g.get("preset")}_{g.get("seed")}'
                      and isinstance(g.get('seed'), int) and isinstance(g.get('actions'), list)
                      and str(g.get('level_hash', '')).startswith('sha256:'))
                hit = self._files[path] = (key, g if ok else None)
            if hit[1] is not None:
                out[hit[1]['preset'], hit[1]['seed']] = hit[1]
        return out

    def ghosts(self, model_id: str) -> dict:
        """The playable maps of a model: verified ghost and cached level."""
        out = {}
        for (preset, seed), g in self.all_ghosts(model_id).items():
            if (g.get('verified') is True and seed not in TRAIN_SEEDS
                    and (model_id, preset, seed) not in self.rejected
                    and self._level_path(g['level_hash']).exists()):
                out[preset, seed] = g
        return out

    def _level_path(self, digest: str) -> Path:
        hexdigest = digest.split(':', 1)[-1]
        if not re.fullmatch(r'[0-9a-f]{64}', hexdigest):
            hexdigest = 'invalid'
        return self.root / 'levels' / f'{hexdigest}.json'

    def reject(self, model_id: str, ghost: dict, why: str):
        key = (model_id, ghost['preset'], ghost['seed'])
        with self.lock:
            if key in self.rejected:
                return
            self.rejected.add(key)
        log.warning('race: not serving %s %s %s: %s', *key, why)
        append_jsonl(self.root / 'rejected.jsonl',
                     [{'model_id': model_id, 'preset': ghost['preset'], 'seed': ghost['seed'],
                       'why': why, 'at': _now()}])

    def level(self, model_id: str, ghost: dict) -> Level | None:
        """The ghost's map, only if the cached level still has the ghost's hash."""
        digest = ghost['level_hash']
        with self.lock:
            level = self._levels.get(digest)
        if level is not None:
            return level
        data = read_json(self._level_path(digest))
        try:
            data = {k: v for k, v in data.items() if k not in ('preset', 'seed')}
            level = Level.from_dict(data)
        except (AttributeError, ValueError) as exc:
            self.reject(model_id, ghost, f'level unreadable: {exc}')
            return None
        if level_hash(level) != digest:
            self.reject(model_id, ghost, 'level hash does not match the ghost')
            return None
        with self.lock:
            self._levels[digest] = level
            while len(self._levels) > 64:
                self._levels.popitem(last=False)
        return level

    def trajectory(self, model_id: str, ghost: dict, level: Level) -> dict | None:
        """The ghost's per-frame trajectory, re-simulated with the engine (and
        checked against the ghost file once more)."""
        key = (model_id, ghost['preset'], ghost['seed'], ghost['level_hash'])
        with self.lock:
            hit = self._trajectories.get(key)
        if hit is not None:
            return hit
        t = simulate(level, ghost['actions'], frame_skip=ghost['frame_skip'], respawn='start')
        if (t.result, t.engine_steps, t.deaths) != (ghost['outcome'], ghost['frames'],
                                                    ghost['deaths']):
            self.reject(model_id, ghost, f're-simulation gives {t.result} at {t.engine_steps} '
                                         f'frames with {t.deaths} deaths')
            return None
        rooms, current = [], 1
        w, h = 12, 16
        for i, flags in enumerate(t.flags):
            if not flags & 4:                       # a dead player stays in its room
                r = room_of(level, t.xy[2 * i] + w / 2, t.xy[2 * i + 1] + h / 2)
                current = 1 if r is None else r + 1
            rooms.append(current)
        body = {'engine_steps': t.engine_steps, 'frame_skip': ghost['frame_skip'],
                'world': [level.width, level.height], 'level_hash': ghost['level_hash'],
                'result': t.result, 'end_reason': t.end_reason, 'xy': list(t.xy),
                'flags': list(t.flags), 'events': list(t.events), 'room': _rle(rooms)}
        with self.lock:
            self._trajectories[key] = body
            while len(self._trajectories) > 32:
                self._trajectories.popitem(last=False)
        return body


# -- human races ----------------------------------------------------------------

class Records:
    """One JSON file per race plus a line in the player's ``index.jsonl``. A
    race is first written as abandoned when it starts, so it counts as an
    attempt even if the server dies; the last line of a race wins."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.RLock()
        self._index: dict = {}                      # player -> (stat, records)

    def players(self) -> list[str]:
        try:
            return sorted(p.name for p in (self.root / 'human').iterdir() if p.is_dir())
        except OSError:
            return []

    def of(self, player: str) -> list[dict]:
        """The player's races without actions, oldest first."""
        path = self.root / 'human' / player / 'index.jsonl'
        try:
            st = path.stat()
        except OSError:
            return []
        key = (st.st_mtime_ns, st.st_size)
        with self.lock:
            hit = self._index.get(player)
            if hit is None or hit[0] != key:
                lines, _ = read_jsonl(path)
                latest = {r['race_id']: r for r in lines if 'race_id' in r}
                hit = self._index[player] = (key, sorted(latest.values(),
                                                         key=lambda r: _order(r['race_id'])))
            return hit[1]

    def query(self, player='', mode='', model_id='', preset='', result='',
              first_only=False) -> list[dict]:
        out = []
        for name in ([player_name(player)] if player else self.players()):
            out += self.of(name)
        return [r for r in sorted(out, key=lambda r: _order(r['race_id']))
                if (not mode or r.get('mode') == mode)
                and (not model_id or (r.get('ghost') or {}).get('model_id') == model_id)
                and (not preset or r.get('preset') == preset)
                and (not result or r.get('result') == result)
                and (not first_only or r.get('attempt') == 1 or r.get('result') == 'skipped')]

    def attempts(self, player: str) -> dict:
        """``{(preset, seed): times started}``; a skipped map is there with 0."""
        out: dict = {}
        for r in self.of(player):
            key = (r.get('preset'), r.get('seed'))
            out[key] = out.get(key, 0) + (r.get('result') != 'skipped')
        return out

    def new_id(self) -> str:
        path = self.root / 'race.seq'
        with self.lock, _locked(self.root / 'race.lock'):
            try:
                n = int(path.read_text().strip())
            except (OSError, ValueError):
                n = 1
            path.write_text(f'{n + 1}\n')
        return f'{datetime.now():%Y%m%d-%H%M}-{n:04d}'

    def save(self, record: dict):
        folder = self.root / 'human' / record['player']
        atomic_write_json(folder / f'{record["race_id"]}.json', record, indent=None)
        with self.lock:
            append_jsonl(folder / 'index.jsonl',
                         [{k: v for k, v in record.items() if k != 'actions'}])
            self._index.pop(record['player'], None)

    def get(self, race_id: str) -> dict | None:
        if not RACE_ID_RE.match(race_id):
            return None
        for name in self.players():
            record = read_json(self.root / 'human' / name / f'{race_id}.json')
            if record is not None:
                return record
        return None

    def write_row(self, record: dict, rooms_reached: int):
        """A first attempt as an evaluation row, readable by the Research page."""
        atomic_write_json(
            self.root / 'rows' / record['player'] / f'{record["preset"]}_{record["seed"]}.json',
            {'seed': record['seed'], 'preset': record['preset'], 'hash': record['level_hash'],
             'outcome': record['result'], 'frames': record['frames'], 'deaths': record['deaths'],
             'rooms': record['rooms'], 'rooms_reached': rooms_reached,
             'gem': record['gem_frame'] is not None, 'gem_frame': record['gem_frame'],
             'race_id': record['race_id']}, indent=None)


def _order(race_id: str) -> int:
    return int(race_id.rsplit('-', 1)[1])


# -- one game -------------------------------------------------------------------

class Session:
    """The authoritative game of one race, advanced one engine frame at a time."""

    def __init__(self, level: Level):
        self.level = level
        self.game = Game(level)
        self.actions: list[int] = []
        self.deaths = 0
        self.gem_frame = None
        self.rooms = RoomTimes(self.game)

    @property
    def done(self) -> bool:
        return self.game.is_won or self.game.is_timeout

    def snapshot(self) -> dict:
        p = self.game.player
        view = viewport(self.level, p.x, p.y)
        return {'step': self.game.step_count, 'x': p.x, 'y': p.y, 'flags': _flags(self.game),
                'deaths': self.deaths, 'room': (self.rooms.room or 0) + 1,
                'cam': [int(view.x), int(view.y)]}

    def step(self, left: bool, right: bool, jump: bool) -> dict:
        action = keys_to_action(left, right, jump)
        game = self.game
        game.step(action)
        self.actions.append(int(action))
        if self.gem_frame is None and game.has_gem:
            self.gem_frame = game.step_count
        entered = self.rooms.observe(game)
        died = game.is_dead
        if died:
            self.deaths += 1
        frame = self.snapshot()
        if entered is not None:
            frame['split'] = {'room': entered + 1, 'frame': game.step_count}
        if died:
            frame['died'] = True
            restart_keep_clock(game)            # after the snapshot: show where it died
        return frame

    def finish(self) -> dict:
        """Result fields, checked by re-simulating the actions with the engine."""
        game = self.game
        result = 'won' if game.is_won else 'timeout' if game.is_timeout else 'abandoned'
        rle = rle_encode(self.actions)
        t = simulate(self.level, rle, frame_skip=1, respawn='start', record=False)
        expected = 'incomplete' if result == 'abandoned' else result
        verified = (t.result, t.engine_steps, t.deaths, list(t.room_frames), t.gem_step) == (
            expected, game.step_count, self.deaths, self.rooms.frames, self.gem_frame)
        if not verified:
            log.error('race: the re-simulation does not match the game played (this is a bug): '
                      'played %s %s frames %s deaths, got %s %s %s', result, game.step_count,
                      self.deaths, t.result, t.engine_steps, t.deaths)
        return {'result': result, 'frames': None if result == 'abandoned' else game.step_count,
                'steps': game.step_count, 'deaths': self.deaths, 'gem_frame': self.gem_frame,
                'room_frames': self.rooms.frames, 'actions': rle, 'frame_skip': 1,
                'verified': verified}


def _percentile(values, q):
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 3)


# -- statistics -----------------------------------------------------------------

def _preset_stats(records: list[dict]) -> dict:
    """Aggregates of one group of races (races and skips of one preset)."""
    skipped = [r for r in records if r['result'] == 'skipped']
    played = [r for r in records if r['result'] != 'skipped']
    unverified = [r for r in played if r.get('verified') is False]
    played = [r for r in played if r.get('verified') is not False]
    done = [r for r in played if r['result'] in ('won', 'timeout')]
    n = len(done)
    wins = [r['frames'] for r in done if r['result'] == 'won']
    ghost_wins = [r['ghost']['frames'] for r in done if r['ghost']['outcome'] == 'won']
    h2h = {k: sum(r['head_to_head'] == k for r in done)
           for k in ('human', 'ghost', 'tie', 'both_timeout')}
    deltas = [r['delta_frames'] for r in done if r.get('delta_frames') is not None]
    faster, slower = sum(d < 0 for d in deltas), sum(d > 0 for d in deltas)
    return {'maps': len({(r['preset'], r['seed']) for r in played}), 'races': len(played),
            'finished': n, 'abandoned': sum(r['result'] == 'abandoned' for r in played),
            'skipped': len(skipped), 'unverified': len(unverified),
            'human': wilson(len(wins), n), 'ghost': wilson(len(ghost_wins), n),
            'human_frames': summary(wins), 'ghost_frames': summary(ghost_wins),
            'h2h': {'wins': h2h['human'], 'losses': h2h['ghost'],
                    'ties': h2h['tie'] + h2h['both_timeout'], 'both_timeout': h2h['both_timeout'],
                    'p': sign_test(h2h['human'], h2h['ghost'])},
            'delta': {**summary(deltas), 'faster': faster, 'slower': slower,
                      'p': sign_test(faster, slower)}}


def race_stats(records: list[dict], repeats: list[dict]) -> dict:
    """§111.4: per preset and pooled aggregates of ``records`` (already
    filtered), and the learning curve over ``repeats`` (every attempt of the
    same player and ghost, whatever the filters on mode and attempt)."""
    order = {p: i for i, p in enumerate(PRESET_ORDER)}
    presets = sorted({r['preset'] for r in records}, key=lambda p: (order.get(p, 99), p))
    maps: dict = {}
    for r in repeats:
        if r['result'] != 'skipped' and r.get('verified') is not False:
            maps.setdefault((r['player'], r['preset'], r['seed']), []).append(r)
    maps = {k: sorted(v, key=lambda r: r['attempt']) for k, v in maps.items() if len(v) > 1}
    by_attempt: dict = {}
    for races in maps.values():
        for r in races:
            by_attempt.setdefault(r['attempt'], []).append(r)
    return {
        'presets': [{'preset': p, **_preset_stats([r for r in records if r['preset'] == p])}
                    for p in presets],
        'total': _preset_stats(records),
        'deltas': [r['delta_frames'] for r in records
                   if r.get('delta_frames') is not None and r.get('verified') is not False],
        'learning': {
            'maps': [{'player': k[0], 'preset': k[1], 'seed': k[2],
                      'ghost_frames': (v[0]['ghost']['frames']
                                       if v[0]['ghost']['outcome'] == 'won' else None),
                      'points': [{'attempt': r['attempt'], 'result': r['result'],
                                  'frames': r['frames']} for r in v]}
                     for k, v in sorted(maps.items())],
            'by_attempt': [{'attempt': a, 'n': len(v),
                            'wins': sum(r['result'] == 'won' for r in v),
                            'frames': summary([r['frames'] for r in v if r['result'] == 'won'])}
                           for a, v in sorted(by_attempt.items())]}}


CSV_COLUMNS = ('race_id', 'player', 'mode', 'preset', 'seed', 'seed_range', 'level_hash',
               'attempt', 'result', 'frames', 'seconds', 'deaths', 'ghost_model', 'ghost_outcome',
               'ghost_frames', 'ghost_deaths', 'head_to_head', 'delta_frames', 'verified',
               'late_steps', 'rtt_ms_p95', 'started_at', 'ended_at', 'room_frames')


def to_csv(records: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(CSV_COLUMNS)
    for r in records:
        ghost = r.get('ghost') or {}
        row = dict(r, ghost_model=ghost.get('model_id'), ghost_outcome=ghost.get('outcome'),
                   ghost_frames=ghost.get('frames'), ghost_deaths=ghost.get('deaths'),
                   seconds=None if r.get('frames') is None else round(r['frames'] / FPS, 3),
                   room_frames=' '.join('' if f is None else str(f)
                                        for f in r.get('room_frames') or []))
        writer.writerow(['' if row.get(c) is None else row.get(c) for c in CSV_COLUMNS])
    return out.getvalue()


# -- the service ----------------------------------------------------------------

class Race:
    def __init__(self, store, *, countdown_s: float = 1.0, lockstep: bool = False,
                 max_sessions: int = 2, idle_s: float = 5.0):
        """``lockstep`` is for tests: one frame per keys message instead of the
        60 Hz clock. Clients cannot ask for it."""
        self.store = store
        self.root = Path(store.runs_dir) / RACE_DIR
        self.pool = Pool(self.root)
        self.records = Records(self.root)
        self.countdown_s, self.lockstep = countdown_s, lockstep
        self.max_sessions, self.idle_s = max_sessions, idle_s
        self.active = 0
        self.commit = git_commit()

    # -- pool -------------------------------------------------------------------

    def models(self) -> dict:
        registry = self.pool.registry()
        out = []
        for m in registry['models']:
            counts: dict = {}
            playable = self.pool.ghosts(m['id'])
            for preset, _ in playable:
                counts[preset] = counts.get(preset, 0) + 1
            unverified = sum(g.get('verified') is not True
                             for g in self.pool.all_ghosts(m['id']).values())
            out.append({**m, 'ghosts': counts, 'unverified': unverified})
        return {'default': registry['default'], 'models': out,
                'presets': list(PRESET_ORDER), 'mix': list(MIX)}

    def pool_view(self, model_id, preset='', player='') -> dict:
        model = self.pool.model(model_id)
        player = player_name(player) if player else ''
        playable = self.pool.ghosts(model['id'])
        attempts = self.records.attempts(player) if player else {}
        presets = {}
        for p in sorted({k[0] for k in playable}, key=_preset_key):
            seeds = [s for q, s in playable if q == p]
            sample = [s for s in seeds if s in POOL_SEEDS]
            unplayed = sum((p, s) not in attempts for s in sample)
            presets[p] = {'playable': len(seeds), 'pool': len(sample), 'unplayed': unplayed,
                          'played': sum((p, s) in attempts for s in seeds),
                          'top': max(sample, default=None), 'low': unplayed < LOW_POOL}
        out = {'model_id': model['id'], 'presets': presets, 'low_threshold': LOW_POOL}
        if preset:
            maps = []
            for (p, seed), g in sorted(self.pool.all_ghosts(model['id']).items()):
                if p != preset:
                    continue
                ok = (p, seed) in playable
                maps.append({'seed': seed, 'range': seed_range(seed), 'playable': ok,
                             'reason': None if ok else 'unverified' if not g.get('verified')
                             else 'training seed' if seed in TRAIN_SEEDS else 'level rejected',
                             'seen': (p, seed) in attempts,
                             'attempts': attempts.get((p, seed), 0)})
            records, _ = read_jsonl(self.root / 'unbuildable.jsonl')
            maps += [{'seed': r['seed'], 'range': seed_range(r['seed']), 'playable': False,
                      'reason': 'unbuildable', 'seen': False, 'attempts': 0}
                     for r in records if r.get('preset') == preset]
            out['maps'] = sorted(maps, key=lambda m: m['seed'])
        return out

    def next_map(self, player: str, preset: str, model_id: str) -> tuple[str, int] | None:
        """The next map of "Muestreo": the lowest pool seed this player has
        neither played nor skipped. ``'mix'`` takes the preset with the fewest
        sampled maps so far, in the fixed order."""
        player = player_name(player)
        playable = self.pool.ghosts(self.pool.model(model_id)['id'])
        attempts = self.records.attempts(player)

        def first(p):
            for seed in sorted(s for q, s in playable if q == p and s in POOL_SEEDS):
                if (p, seed) not in attempts:
                    ghost = playable[p, seed]
                    if self.pool.level(ghost['model_id'], ghost) is not None:
                        return p, seed
            return None

        if preset != 'mix':
            return first(preset)
        sampled: dict = {}
        for r in self.records.of(player):
            if r.get('mode') == 'sample':
                sampled[r['preset']] = sampled.get(r['preset'], 0) + 1
        for p in sorted(MIX, key=lambda p: (sampled.get(p, 0), MIX.index(p))):
            found = first(p)
            if found:
                return found
        return None

    def skip(self, player, preset, seed, model_id) -> dict:
        player = player_name(player)
        model = self.pool.model(model_id)
        if type(seed) is not int or self.next_map(player, preset, model['id']) != (preset, seed):
            raise RaceError('only the next map of "Muestreo" can be skipped', 'not_next', 409)
        ghost = self.pool.ghosts(model['id'])[preset, seed]
        record = {**self._base(player, 'sample', ghost, None), 'result': 'skipped',
                  'frames': None, 'deaths': None, 'head_to_head': None, 'delta_frames': None,
                  'verified': None, 'ended_at': _now()}
        self.records.save(record)
        return record

    def _base(self, player, mode, ghost, attempt) -> dict:
        return {'schema': 1, 'race_id': self.records.new_id(), 'player': player, 'mode': mode,
                'preset': ghost['preset'], 'seed': ghost['seed'],
                'seed_range': seed_range(ghost['seed']), 'level_hash': ghost['level_hash'],
                'rooms': ghost.get('rooms'),
                'ghost': {'model_id': ghost['model_id'], 'outcome': ghost['outcome'],
                          'frames': ghost['frames'], 'deaths': ghost['deaths'],
                          'room_frames': ghost.get('room_frames')},
                'attempt': attempt, 'app': {'git_commit': self.commit}, 'started_at': _now()}

    # -- replays of the player page ------------------------------------------------

    def _replay(self, run, n, level_digest, env, actions, outcome, source, policy) -> dict | None:
        level = self.store.level_by_hash(level_digest)
        if level is None:
            return None
        return {'schema': 1, 'n': n, 'id': f'{run}/{n}', 'run': run, 'created': None,
                'source': source, 'policy': policy, 'split': 'race',
                'level': {'ref': {'kind': 'custom', 'hash': level_digest}, 'hash': level_digest,
                          'name': level.name, 'width': level.width, 'height': level.height},
                'env': dict(env, max_steps=level.max_steps, physics=None, respawn='start'),
                'actions': actions, 'outcome': outcome, 'tags': ['race']}

    def human_replay(self, race_id: str) -> dict | None:
        r = self.records.get(race_id)
        if r is None or r.get('actions') is None:
            return None
        done = r['result'] in ('won', 'timeout')
        outcome = {'result': r['result'] if done else 'incomplete',
                   'end_reason': r['result'] if done else None, 'engine_steps': r['steps'],
                   'env_steps': r['steps'], 'gem_step': r['gem_frame'],
                   'win_step': r['frames'] if r['result'] == 'won' else None, 'death_xy': None,
                   'deaths': r['deaths']}
        return self._replay('_race', race_id, r['level_hash'], {'frame_skip': 1}, r['actions'],
                            outcome, {'kind': 'human', 'player': r['player']}, 'human')

    def ghost_replay(self, name: str) -> dict | None:
        """``name`` is ``<model_id>~<preset>~<seed>``."""
        parts = name.split('~')
        if len(parts) != 3 or not ID_RE.match(parts[0]) or not parts[2].isdigit():
            return None
        g = self.pool.all_ghosts(parts[0]).get((parts[1], int(parts[2])))
        if g is None:
            return None
        level = self.pool.level(parts[0], g)
        if level is None:
            return None
        store_level(self.store.runs_dir, level)
        won = g['outcome'] == 'won'
        outcome = {'result': g['outcome'], 'end_reason': g['outcome'], 'engine_steps': g['frames'],
                   'env_steps': sum(n for _, n in g['actions']), 'gem_step': g['gem_frame'],
                   'win_step': g['frames'] if won else None, 'death_xy': None,
                   'deaths': g['deaths']}
        return self._replay('_ghost', name, g['level_hash'], {'frame_skip': g['frame_skip']},
                            g['actions'], outcome, {'kind': 'ghost', 'model_id': parts[0]},
                            'sampled')

    # -- the session -----------------------------------------------------------

    def _check_start(self, msg: dict):
        """``(player, mode, model, ghost)`` for a start message, or ``RaceError``."""
        player = player_name(msg.get('player'))
        mode = msg.get('mode')
        if mode not in MODES:
            raise RaceError(f'mode: expected one of {", ".join(MODES)}')
        model = self.pool.model(msg.get('model_id'))
        preset, seed = msg.get('preset'), msg.get('seed')
        ghost = (self.pool.ghosts(model['id']).get((preset, seed))
                 if isinstance(preset, str) and type(seed) is int else None)
        if ghost is None:
            raise RaceError(f'{preset} {seed} is not in the pool of {model["id"]}', 'not_in_pool',
                            404)
        if mode == 'sample' and self.next_map(player, preset, model['id']) != (preset, seed):
            raise RaceError('"Muestreo" serves maps in order: this is not the next one',
                            'not_next', 409)
        if mode == 'repeat' and (preset, seed) not in self.records.attempts(player):
            raise RaceError('"Repetir" is for maps already played or skipped', 'not_played', 409)
        return player, mode, model, ghost

    def prepare(self, msg: dict):
        """Everything a race needs before it counts: level, ghost and payloads."""
        player, mode, model, ghost = self._check_start(msg)
        level = self.pool.level(model['id'], ghost)
        traj = None if level is None else self.pool.trajectory(model['id'], ghost, level)
        if traj is None:
            raise RaceError('this map failed its check and is not served', 'map_rejected', 409)
        store_level(self.store.runs_dir, level)             # for the replay of this race
        ref = {'kind': 'custom', 'hash': ghost['level_hash']}
        return level, model, ghost, self.store.level_payload(level, ref, False), traj

    def begin(self, msg: dict, level, model, ghost) -> dict:
        """Count the attempt and write the race as abandoned until it ends."""
        player, mode, _, _ = self._check_start(msg)      # again: no await since
        attempt = self.records.attempts(player).get((ghost['preset'], ghost['seed']), 0) + 1
        client = msg.get('client') if isinstance(msg.get('client'), dict) else {}
        record = {**self._base(player, mode, ghost, attempt), 'mix': msg.get('mix') is True,
                  'result': 'abandoned', 'frames': None, 'steps': 0, 'deaths': 0,
                  'gem_frame': None, 'room_frames': None, 'actions': [], 'frame_skip': 1,
                  'head_to_head': None, 'delta_frames': None, 'verified': None,
                  'late_steps': 0, 'rtt_ms_p95': None,
                  'client': {k: str(v)[:200] for k, v in client.items() if k in ('ua', 'keys')},
                  'ended_at': None}
        self.records.save(record)
        return record

    def end(self, record: dict, session: Session, link: dict) -> dict:
        record.update(session.finish())
        ghost = record['ghost']
        record['head_to_head'], record['delta_frames'] = head_to_head(
            record['result'], record['frames'], ghost['outcome'], ghost['frames'])
        record.update(link, ended_at=_now())
        self.records.save(record)
        if record['attempt'] == 1 and record['result'] != 'abandoned' and record['verified']:
            self.records.write_row(record, session.rooms.reached)
        return record

    async def play(self, ws: WebSocket):
        """One race over one WebSocket (the caller has checked its origin)."""
        send_lock = asyncio.Lock()

        async def send(obj):
            async with send_lock:
                await ws.send_text(json.dumps(obj, separators=(',', ':')))

        try:
            raw = await asyncio.wait_for(ws.receive_text(), timeout=30)
            msg = json.loads(raw) if len(raw) <= MAX_MESSAGE else None
            if not isinstance(msg, dict) or msg.get('type') != 'start':
                raise RaceError('expected a start message')
            level, model, ghost, payload, traj = await asyncio.to_thread(self.prepare, msg)
            record = self.begin(msg, level, model, ghost)
        except RaceError as exc:
            await send({'type': 'error', 'code': exc.code, 'detail': exc.detail})
            await ws.close()
            return
        except (WebSocketDisconnect, asyncio.TimeoutError, ValueError, KeyError):
            await _close(ws)
            return

        session = Session(level)
        inbox = _Inbox(self.lockstep)
        late = 0
        ticks: deque = deque(maxlen=20_000)
        reader = asyncio.create_task(inbox.read(ws, send))
        try:
            await send({'type': 'ready', 'race_id': record['race_id'], 'attempt': record['attempt'],
                        'preset': ghost['preset'], 'seed': ghost['seed'],
                        'seed_range': record['seed_range'], 'level': payload,
                        'ghost': {'model_id': model['id'], 'label': model.get('label', model['id']),
                                  'ood': bool(ghost.get('ood')), 'trajectory': traj,
                                  'room_frames': ghost['room_frames'],
                                  'outcome': ghost['outcome'], 'frames': ghost['frames'],
                                  'deaths': ghost['deaths']},
                        'frame': session.snapshot()})
            for n in (3, 2, 1):
                if inbox.stop:
                    break
                await send({'type': 'countdown', 'n': n})
                await inbox.sleep(self.countdown_s)
            inbox.touch()
            loop = asyncio.get_running_loop()
            due = loop.time()
            while not session.done and not inbox.stop:
                if self.lockstep:
                    keys = await inbox.next_keys()
                    if keys is None:
                        break
                else:
                    now = loop.time()
                    if now < due:
                        await asyncio.sleep(due - now)
                        continue
                    if now - due >= DT:
                        # Behind schedule: no frame is skipped and none is
                        # rushed to catch up; the clock of the game is its frames.
                        late += int((now - due) / DT)
                        due = now
                    if time.monotonic() - inbox.heard > self.idle_s:
                        break                       # a frozen or hidden tab
                    keys = inbox.keys
                    due += DT
                t0 = time.perf_counter()
                frame = session.step(*keys[:3])
                await send({'type': 'frame', 'keys_seq': keys[3], **frame})
                ticks.append((time.perf_counter() - t0) * 1000)
        except (WebSocketDisconnect, RuntimeError, OSError):
            inbox.stop = True
        finally:
            reader.cancel()
            link = {'late_steps': late, 'rtt_ms_p95': inbox.rtt.get('p95'),
                    'rtt_ms_p50': inbox.rtt.get('p50'),
                    'tick_ms': {'p50': _percentile(ticks, 0.5), 'p95': _percentile(ticks, 0.95),
                                'max': _percentile(ticks, 1.0)}}
            record = self.end(record, session, link)
        try:                                    # nobody to tell if it disconnected
            await send({'type': 'end', **{k: record[k] for k in (
                'result', 'frames', 'deaths', 'head_to_head', 'delta_frames', 'verified',
                'race_id', 'room_frames', 'late_steps', 'attempt', 'steps')}})
        except (WebSocketDisconnect, RuntimeError, OSError):
            pass
        await _close(ws)


async def _close(ws: WebSocket):
    try:
        await ws.close()
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass


class _Inbox:
    """What the client has said so far: the held keys, aborts and round trips."""

    def __init__(self, lockstep: bool):
        self.keys = (False, False, False, 0)
        self.stop = False                   # abort or disconnect
        self.aborted = False
        self.rtt: dict = {}
        self.heard = time.monotonic()
        self.stopped = asyncio.Event()
        self.queue: asyncio.Queue | None = asyncio.Queue() if lockstep else None

    def touch(self):
        self.heard = time.monotonic()

    def _end(self):
        self.stop = True
        self.stopped.set()
        if self.queue is not None:
            self.queue.put_nowait(None)

    async def read(self, ws: WebSocket, send):
        try:
            while True:
                raw = await ws.receive_text()
                if len(raw) > MAX_MESSAGE:
                    continue
                try:
                    msg = json.loads(raw)
                    kind = msg.get('type')
                except (ValueError, AttributeError):
                    continue
                self.touch()
                if kind == 'keys':
                    seq = msg.get('seq')
                    self.keys = (msg.get('left') is True, msg.get('right') is True,
                                 msg.get('jump') is True, seq if type(seq) is int else 0)
                    rtt = msg.get('rtt')
                    if isinstance(rtt, dict):
                        self.rtt = {k: v for k, v in rtt.items()
                                    if k in ('p50', 'p95') and isinstance(v, (int, float))}
                    if self.queue is not None:
                        self.queue.put_nowait(self.keys)
                elif kind == 'ping':
                    await send({'type': 'pong', 't': msg.get('t')})
                elif kind == 'abort':
                    self.aborted = True
                    self._end()
        except (WebSocketDisconnect, RuntimeError, OSError, KeyError):
            self._end()

    async def next_keys(self):
        return None if self.stop and self.queue.empty() else await self.queue.get()

    async def sleep(self, seconds: float):
        try:
            await asyncio.wait_for(self.stopped.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass


def _preset_key(p):
    return (PRESET_ORDER.index(p) if p in PRESET_ORDER else len(PRESET_ORDER), p)


# -- routes ---------------------------------------------------------------------

def attach(app, race: Race, token: str, host_ok):
    """Mount ``/api/race/*``. HTTP writes are guarded by the app's middleware;
    the WebSocket is checked here (loopback Host, same Origin and the token,
    which browsers can only send as a subprotocol)."""

    @app.exception_handler(RaceError)
    async def _race_error(request, exc: RaceError):
        return JSONResponse({'error': exc.code, 'detail': exc.detail}, status_code=exc.status)

    @app.get('/api/race/models')
    async def models():
        return await asyncio.to_thread(race.models)

    @app.get('/api/race/pool')
    async def pool(model_id: str = '', preset: str = '', player: str = ''):
        return await asyncio.to_thread(race.pool_view, model_id, preset, player)

    @app.get('/api/race/next')
    async def next_map(player: str, preset: str = 'mix', model_id: str = ''):
        model = race.pool.model(model_id)
        found = await asyncio.to_thread(race.next_map, player, preset, model['id'])
        return {'model_id': model['id'],
                'map': None if found is None else {'preset': found[0], 'seed': found[1]}}

    @app.post('/api/race/skip')
    async def skip(request: Request):
        try:
            body = json.loads(await request.body() or b'{}')
            args = [body[k] for k in ('player', 'preset', 'seed', 'model_id')]
        except (ValueError, KeyError, TypeError):
            raise RaceError('body: {player, preset, seed, model_id}')
        return race.skip(*args)

    def filtered(player, mode, model_id, preset, result, first_only):
        return race.records.query(player=player, mode=mode, model_id=model_id, preset=preset,
                                  result=result, first_only=first_only)

    @app.get('/api/race/races')
    async def races(player: str = '', mode: str = '', model_id: str = '', preset: str = '',
                    result: str = '', first_only: bool = False):
        return {'races': filtered(player, mode, model_id, preset, result, first_only),
                'players': race.records.players()}

    @app.get('/api/race/stats')
    async def stats(player: str = '', mode: str = '', model_id: str = '', first_only: bool = True):
        records = filtered(player, mode, model_id, '', '', first_only)
        repeats = filtered(player, '', model_id, '', '', False)
        return {'filters': {'player': player, 'mode': mode, 'model_id': model_id,
                            'first_only': first_only},
                'players': race.records.players(), **race_stats(records, repeats)}

    @app.get('/api/race/export.csv')
    async def export_csv(player: str = '', mode: str = '', model_id: str = '', preset: str = '',
                         result: str = '', first_only: bool = False):
        body = to_csv(filtered(player, mode, model_id, preset, result, first_only))
        return Response(body, media_type='text/csv; charset=utf-8', headers={
            'Content-Disposition': 'attachment; filename="race.csv"'})

    @app.get('/api/race/export.json')
    async def export_json(player: str = '', mode: str = '', model_id: str = '', preset: str = '',
                          result: str = '', first_only: bool = False):
        records = [race.records.get(r['race_id']) or r
                   for r in filtered(player, mode, model_id, preset, result, first_only)]
        return Response(json.dumps({'races': records}), media_type='application/json', headers={
            'Content-Disposition': 'attachment; filename="race.json"'})

    def find(race_id: str) -> dict:
        record = race.records.get(race_id)
        if record is None:
            raise RaceError(f'race {race_id} not found', 'not_found', 404)
        return record

    @app.get('/api/race/races/{race_id}')
    async def one(race_id: str):
        return find(race_id)

    @app.get('/api/race/races/{race_id}/trajectory')
    async def trajectory(request: Request, race_id: str, cam: str = 'none'):
        if cam not in ('none', 'follow'):
            raise RaceError('cam: none or follow')
        find(race_id)
        rec = race.human_replay(race_id)
        if rec is None:
            raise RaceError('no trajectory for this race', 'not_found', 404)
        body, _ = await asyncio.to_thread(race.store.trajectory, rec, cam)
        gz = 'gzip' in request.headers.get('accept-encoding', '')
        if not gz:
            import gzip
            body = gzip.decompress(body)
        return Response(body, media_type='application/json',
                        headers={'Content-Encoding': 'gzip'} if gz else {})

    @app.websocket('/api/race/play')
    async def play(ws: WebSocket):
        host = ws.headers.get('host')
        offered = ws.scope.get('subprotocols') or []
        given = ws.headers.get('x-dashboard-token') or next(
            (p[len('token.'):] for p in offered if p.startswith('token.')), '')
        if (not host_ok(host) or ws.headers.get('origin') != f'http://{host}'
                or not secrets.compare_digest(given.encode(), token.encode())):
            await ws.close(code=1008)
            return
        await ws.accept(subprotocol='gtg' if 'gtg' in offered else None)
        if race.active >= race.max_sessions:
            await ws.send_text(json.dumps({
                'type': 'error', 'code': 'busy',
                'detail': f'already {race.active} races running: close the other tabs'}))
            await _close(ws)
            return
        race.active += 1
        try:
            await race.play(ws)
        finally:
            race.active -= 1
