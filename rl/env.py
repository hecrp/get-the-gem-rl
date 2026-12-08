"""Gymnasium environment over ``game.Game``.

This is the RL layer the engine was designed for: rewards, observations,
frame skipping and level sampling all live here, and ``game/`` and ``pcg/``
are used unchanged. ``terminated = won or dead``; ``truncated = timeout``.
With ``respawn="room"`` a death in a room-chain level (``pcg.rooms``) is not
terminal: the player is put back at the entry of the room it died in.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game import Game, Level
from game.collision import overlaps
from game.entities import Rect
from game.constants import FROM_LEVEL, SCREEN_HEIGHT, SCREEN_WIDTH, TILE_SIZE
from game.game import _probe_grounded

ROOT = Path(__file__).resolve().parents[1]
BUILTIN_LEVELS = tuple(ROOT / 'levels' / f'level_{i:03d}.json' for i in range(1, 10))

# Grid observation channels.
SOLID, HAZARD, GEM, DOOR, OUTSIDE = range(5)
GRID_CHANNELS = ('solid', 'hazard', 'gem', 'door', 'outside')
COARSE_CELL_SIZE = 4 * TILE_SIZE
# Mover channels (mover_view): enemies and lifts now, and MOVER_SOON steps
# later, which shows which way each one moves (game.entities.Mover).
MOVER_CHANNELS = ('enemy', 'lift', 'enemy_soon', 'lift_soon')
MOVER_SOON = 16
# Enemy look-ahead (enemy_ahead, on top of mover_view): enemies ENEMY_AHEAD
# steps later, enough to time a jump that lands where one patrols (a jump to
# a ledge lasts about 20 to 36 steps).
ENEMY_AHEAD = (8, 32)


def grid_shape(coarse_view=False, size=(31, 21), mover_view=False, enemy_ahead=False):
    return (len(GRID_CHANNELS) * (2 if coarse_view else 1) + len(MOVER_CHANNELS) * mover_view
            + len(ENEMY_AHEAD) * enemy_ahead, size[1], size[0])


# Vector observation layout (all float32).
VEC_FIELDS = (
    'vx',              # velocity_x / move_speed, in [-1, 1]
    'vy',              # velocity_y / max_fall_speed, in [-1.125, 1]
    'grounded',        # 0/1
    'has_gem',         # 0/1
    'needs_door',      # 0/1: win_condition == "exit_with_gem"
    'cell_x',          # player-centre offset inside its tile, [0, 1)
    'cell_y',
    'gem_dx',          # gem centre - player centre, in screens (240 px / 160 px)
    'gem_dy',
    'door_dx',         # door centre - player centre, in screens; 0 without a door
    'door_dy',
    'time_left',       # (max_steps - step_count) / max_steps; 1 without a limit
)
GOAL_FIELDS = slice(7, 11)
MAX_SCREENS = 8.0      # 1920 / 240 = 1280 / 160: the largest world, in screens


def _load_level(source) -> Level:
    if isinstance(source, Level):
        return source
    if isinstance(source, int) and not isinstance(source, bool):
        if not 1 <= source <= len(BUILTIN_LEVELS):
            raise ValueError(f'level: built-in levels are 1..{len(BUILTIN_LEVELS)}')
        return Level.from_json(BUILTIN_LEVELS[source - 1])
    if isinstance(source, (str, Path)):
        return Level.from_json(source)
    raise TypeError(f'level: expected Level, int or path, got {source!r}')


def _level_source(levels):
    """Normalise ``levels`` to ``sample(np_random) -> (Level, hint)``.

    Accepts one level (``Level``, built-in number, path), a sequence of them,
    or any source exposing ``sample(rng)`` such as ``pcg.LevelDistribution``
    and ``pcg.LevelPack``. ``hint`` is what ``level_ref`` needs to describe
    where the level came from: the source's ``last_ref`` dict, or the original
    number/path/``Level``. The RNG draws are exactly those of the level choice.
    """
    if hasattr(levels, 'sample'):
        def sample(rng):
            level = levels.sample(rng)
            ref = getattr(levels, 'last_ref', None)
            return level, (dict(ref) if isinstance(ref, dict) else level)
        return sample
    if isinstance(levels, (list, tuple)):
        if not levels:
            raise ValueError('levels: empty sequence')
        loaded = tuple((_load_level(s), s) for s in levels)
        if len(loaded) == 1:
            return lambda rng: loaded[0]
        return lambda rng: loaded[int(rng.integers(len(loaded)))]
    pair = (_load_level(levels), levels)
    return lambda rng: pair


def _level_sampler(levels):
    """``sample(np_random) -> Level`` (kept for callers of the old helper)."""
    sample = _level_source(levels)
    return lambda rng: sample(rng)[0]


def _copy_ref(ref):
    """A fresh copy per call (Gymnasium forbids infos that share objects);
    refs are flat except for the pcg ``config`` dict."""
    if ref is None:
        return None
    out = dict(ref)
    config = out.get('config')
    if isinstance(config, dict):
        out['config'] = dict(config)
    return out


_BUILTIN_BY_HASH: dict[str, int] | None = None


def _builtin_by_hash() -> dict[str, int]:
    global _BUILTIN_BY_HASH
    if _BUILTIN_BY_HASH is None:
        from game.level import level_hash
        _BUILTIN_BY_HASH = {level_hash(Level.from_json(p)): i
                            for i, p in enumerate(BUILTIN_LEVELS, 1)}
    return _BUILTIN_BY_HASH


def level_ref(hint, level: Level) -> dict:
    """JSON-native provenance of ``level`` (``LevelRef``).

    ``{"kind": "builtin", "n": k}`` for built-in numbers, their paths or an
    equal ``Level``; ``{"kind": "pcg", ...}`` for a ``Level`` that carries
    current-generator metadata; otherwise ``{"kind": "custom", "hash": ...}``,
    resolvable only through a level store. ``hint`` may already be a ref dict.
    """
    if isinstance(hint, dict):
        return hint
    if isinstance(hint, int) and not isinstance(hint, bool):
        return {'kind': 'builtin', 'n': hint}
    if isinstance(hint, (str, Path)):
        path = Path(hint).resolve()
        for i, builtin in enumerate(BUILTIN_LEVELS, 1):
            if path == builtin.resolve():
                return {'kind': 'builtin', 'n': i}
    from game.level import level_hash
    digest = level_hash(level)
    n = _builtin_by_hash().get(digest)
    if n is not None:
        return {'kind': 'builtin', 'n': n}
    gen = level._metadata.get('generator')
    if isinstance(gen, dict) and 'seed' in gen and isinstance(gen.get('config'), dict):
        from pcg import GENERATOR_VERSION, GenConfig, pcg_ref
        if gen.get('version') == GENERATOR_VERSION and level.name == (
                f'gen-v{GENERATOR_VERSION}-{gen["seed"]}'):
            try:
                return pcg_ref(gen['seed'], GenConfig(**gen['config']))
            except (TypeError, ValueError):
                pass
    return {'kind': 'custom', 'hash': digest}


def room_of(level: Level, x: float, y: float) -> int | None:
    """Index of the room (``metadata["rooms"]`` of a ``pcg.rooms`` level) that
    contains the point ``(x, y)`` in px, else the nearest one; None if the
    level has no rooms."""
    meta = level._metadata
    if (meta.get('generator') or {}).get('kind') != 'pcg_rooms':
        return None                     # v2 levels have an unrelated "rooms" entry
    rooms = meta['rooms']
    best, best_d = 0, math.inf
    for i, room in enumerate(rooms):
        c0, r0, w, h = room['box']
        x0, y0, x1, y1 = c0 * TILE_SIZE, r0 * TILE_SIZE, (c0 + w) * TILE_SIZE, (r0 + h) * TILE_SIZE
        if x0 <= x < x1 and y0 <= y < y1:
            return i
        d = math.hypot(x - min(max(x, x0), x1), y - min(max(y, y0), y1))
        if d < best_d:
            best, best_d = i, d
    return best


def respawn_in_room(game: Game) -> bool:
    """Checkpoint rule of room-chain levels: put a dead player back, alive and
    at rest, at the entry of the room it died in. The clock, the gem and the
    exit keep their state. False (nothing changed) if the level has no rooms."""
    p = game.player
    i = room_of(game.level, p.x + p.w / 2, p.y + p.h / 2)
    if i is None:
        return False
    x, feet = game.level._metadata['rooms'][i]['entry']
    p.x, p.y, p.vx, p.vy, p.alive = float(x), float(feet - p.h), 0.0, 0.0, True
    p.grounded = _probe_grounded(p, game.level)
    return True


def respawn_at_start(game: Game) -> bool:
    """Restart rule: put a dead player back at the level's spawn, alive and
    at rest, with the gem back in place and the exit closed. Only the clock
    (``step_count``, which also drives the movers) keeps running."""
    snapshot = game.save_state()
    game.reset()
    game.load_state(replace(game.save_state(), step_count=snapshot.step_count,
                            rng_state=snapshot.rng_state))
    return True


def _rasterize(level: Level, pad_x: int, pad_y: int, cell_size: int) -> np.ndarray:
    """Static tile channels of ``level`` with a ``pad`` border, shape (C, H, W).

    A tile is marked when a rectangle overlaps it with positive area (strict
    AABB, matching the engine). Outside the world: sides are solid, the top is
    open, the bottom is a fall; all three carry the ``outside`` channel.
    """
    cols, rows = math.ceil(level.width / cell_size), math.ceil(level.height / cell_size)
    grid = np.zeros((len(GRID_CHANNELS), rows + 2 * pad_y, cols + 2 * pad_x), np.uint8)

    def fill(channel, rects):
        for r in rects:
            c0 = math.floor(r.x / cell_size)
            c1 = math.ceil((r.x + r.w) / cell_size)
            r0 = math.floor(r.y / cell_size)
            r1 = math.ceil((r.y + r.h) / cell_size)
            grid[channel, pad_y + r0:pad_y + r1, pad_x + c0:pad_x + c1] = 1

    fill(SOLID, level.platforms)
    fill(HAZARD, level.hazards)
    fill(GEM, (level.gem,))
    if level.exit is not None:
        fill(DOOR, (level.exit,))
    grid[OUTSIDE] = 1
    # A coarse cell straddling a world edge includes outside space.
    right = pad_x + level.width // cell_size
    bottom = pad_y + level.height // cell_size
    grid[OUTSIDE, pad_y:bottom, pad_x:right] = 0
    grid[SOLID, :, :pad_x] = 1
    grid[SOLID, :, right:] = 1
    return grid


class GemEnv(gym.Env):
    """Get the Gem as a Gymnasium environment.

    Parameters
    ----------
    levels:
        A ``Level``, a built-in level number (1-9), a path, a sequence of
        those, or a level source with ``sample(rng)`` (``pcg.LevelDistribution``,
        ``pcg.LevelPack``). A new level is drawn from ``self.np_random`` on
        every ``reset``; ``reset(options={"level": ...})`` overrides it.
    obs_mode:
        ``"grid"``: ``{"grid": (5, rows, cols) uint8, "vec": (12,) float32}``,
        an egocentric tile crop centred on the player plus kinematic/goal
        features. ``"pixels"``: ``{"pixels": (H, W, 3) uint8, "vec": ...}``
        from the pygame renderer.
    grid_size:
        ``(cols, rows)`` of the grid crop, both odd so the player is centred.
        The default (31, 21) is slightly more than one screen.
    coarse_view:
        Append five more grid channels. Each cell covers a world-aligned
        block of 4 × 4 tiles, marked if any tile contains that feature.
    mover_view:
        Append ``MOVER_CHANNELS`` (after the coarse view): the tiles of the
        local crop covered by an enemy or a lift now and ``MOVER_SOON`` engine
        steps later. All zero on levels without movers.
    enemy_ahead:
        With ``mover_view``, append one more channel per ``ENEMY_AHEAD``: the
        tiles covered by an enemy that many engine steps later.
    view:
        Pixel view for ``obs_mode="pixels"``: ``"follow"`` (240x160 window on
        the player, partial) or ``"full_small"`` (whole world on a 480x320
        canvas downscaled to 240x160; worlds must fit in 480x320).
    goal_vector:
        If False, the gem/door offsets in ``vec`` are zeroed: the agent must
        find them by looking. The vector keeps its shape.
    bounded_goal:
        Scale gem and door offsets independently in screen coordinates so each
        pair lies in [-1, 1] while preserving its direction.
    frame_skip:
        Engine steps per ``env.step`` (the action is held). Rewards are summed
        and the repeat stops at a terminal step.
    win_reward, gem_reward, death_penalty, step_penalty:
        Reward = ``win_reward`` on victory, ``+ gem_reward`` once when the gem
        is picked up in an ``exit_with_gem`` level (in ``gem`` levels the
        pickup *is* the win), ``- death_penalty`` on death, ``- step_penalty``
        per engine step. Default: sparse, +1 for winning only.
    distance_shaping:
        Scale of the shaping reward per decision. The potential is the
        negative remaining straight-line distance via the gem to the goal,
        measured in screens. Zero disables shaping.
    shaping_gamma:
        None preserves the original distance difference. A discount in [0, 1]
        uses gamma * phi(next) - phi(current), with zero next potential on
        termination. Truncations keep the final observation's potential.
    terminal_clock:
        Report expiry of the engine clock as termination. The default reports
        truncation for compatibility with previous experiments.
    respawn:
        None (a death ends the episode) or ``"room"``: in room-chain levels a
        death costs ``death_penalty`` and puts the player back at the entry
        of its room (``respawn_in_room``) against the same clock;
        ``info["respawned"]`` marks that step. Levels without rooms are
        unaffected. ``"start"``: a death puts the player back at the spawn
        with the gem in place (``respawn_at_start``) against the same clock,
        on any level; the gem's reward is paid once per episode.
    max_steps:
        Engine-step limit, as in ``Game`` (default: the level's own, else 1800).
    """

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 60}

    def __init__(self, levels=1, *, obs_mode='grid', grid_size=(31, 21),
                 view='follow', goal_vector=True, frame_skip=4,
                 win_reward=1.0, gem_reward=0.0, death_penalty=0.0,
                 step_penalty=0.0, distance_shaping=0.0, max_steps=FROM_LEVEL,
                 shaping_gamma=None, coarse_view=False, bounded_goal=False, render_mode=None,
                 level_cache_size=64, terminal_clock=False, respawn=None, mover_view=False,
                 enemy_ahead=False):
        if obs_mode not in ('grid', 'pixels'):
            raise ValueError("obs_mode: expected 'grid' or 'pixels'")
        if coarse_view and obs_mode != 'grid':
            raise ValueError("coarse_view requires grid observations")
        if mover_view and obs_mode != 'grid':
            raise ValueError("mover_view requires grid observations")
        if enemy_ahead and not mover_view:
            raise ValueError("enemy_ahead requires mover_view")
        self.mover_view = mover_view
        self.enemy_ahead = enemy_ahead
        cols, rows = grid_size
        if cols < 1 or rows < 1 or cols % 2 == 0 or rows % 2 == 0:
            raise ValueError('grid_size: expected two positive odd integers')
        if type(frame_skip) is not int or frame_skip < 1:
            raise ValueError('frame_skip: expected a positive integer')
        if render_mode not in (None, 'rgb_array'):
            raise ValueError("render_mode: expected None or 'rgb_array'")
        if view not in ('follow', 'full_small'):
            raise ValueError("view: expected 'follow' or 'full_small'")
        if respawn not in (None, 'room', 'start'):
            raise ValueError("respawn: expected None, 'room' or 'start'")

        self._levels = levels
        self._sample_level = _level_source(levels)
        self.obs_mode = obs_mode
        self.grid_size = (cols, rows)
        self._cell_sizes = (TILE_SIZE, COARSE_CELL_SIZE) if coarse_view else (TILE_SIZE,)
        self.view = view
        self.bounded_goal = bounded_goal
        self.goal_vector = goal_vector
        self.frame_skip = frame_skip
        self.win_reward = float(win_reward)
        self.gem_reward = float(gem_reward)
        self.death_penalty = float(death_penalty)
        self.step_penalty = float(step_penalty)
        self.distance_shaping = float(distance_shaping)
        if shaping_gamma is not None and not 0 <= shaping_gamma <= 1:
            raise ValueError('shaping_gamma must be None or in [0, 1]')
        self.shaping_gamma = shaping_gamma
        self.render_mode = render_mode
        self._max_steps = max_steps
        self.terminal_clock = terminal_clock
        self.respawn = respawn
        self._pad = (cols // 2, rows // 2)
        self._grids: OrderedDict[int, tuple[Level, tuple[np.ndarray, ...]]] = OrderedDict()
        self._grid_cache_size = level_cache_size
        self._refs: OrderedDict[int, tuple[Level, dict]] = OrderedDict()
        self._level_ref: dict | None = None
        self._obs_renderer = None
        self._human_renderer = None
        self.game: Game | None = None
        self._curriculum_progress = None

        vec_space = spaces.Box(-MAX_SCREENS, MAX_SCREENS, (len(VEC_FIELDS),), np.float32)
        if obs_mode == 'grid':
            image = spaces.Box(0, 1, grid_shape(coarse_view, self.grid_size, mover_view, enemy_ahead), np.uint8)
            self.observation_space = spaces.Dict({'grid': image, 'vec': vec_space})
        else:
            image = spaces.Box(0, 255, (SCREEN_HEIGHT, SCREEN_WIDTH, 3), np.uint8)
            self.observation_space = spaces.Dict({'pixels': image, 'vec': vec_space})
        self.action_space = spaces.Discrete(6)

    # -- level bookkeeping -------------------------------------------------

    def _static_grids(self, level: Level) -> tuple[np.ndarray, ...]:
        key = id(level)
        hit = self._grids.get(key)
        if hit is not None and hit[0] is level:
            self._grids.move_to_end(key)
            return hit[1]
        grids = tuple(_rasterize(level, *self._pad, size) for size in self._cell_sizes)
        self._grids[key] = (level, grids)
        if len(self._grids) > self._grid_cache_size:
            self._grids.popitem(last=False)
        return grids

    def _ref_for(self, level: Level, hint) -> dict:
        """``level_ref`` with a per-``Level`` cache (hashing is not free)."""
        if isinstance(hint, dict):
            return hint
        if isinstance(hint, int) and not isinstance(hint, bool):
            return {'kind': 'builtin', 'n': hint}
        key = id(level)
        hit = self._refs.get(key)
        if hit is not None and hit[0] is level:
            self._refs.move_to_end(key)
            return hit[1]
        ref = level_ref(hint, level)
        self._refs[key] = (level, ref)
        if len(self._refs) > self._grid_cache_size:
            self._refs.popitem(last=False)
        return ref

    @property
    def level(self) -> Level:
        return self.game.level

    @property
    def level_ref(self) -> dict | None:
        """``LevelRef`` of the current level (also ``info["level_ref"]``)."""
        return self._level_ref

    # -- gymnasium API -----------------------------------------------------

    def set_level_weights(self, weights):
        """Sampling weights for a level source that takes them (``rl.plr``);
        a no-op for any other source."""
        if hasattr(self._levels, 'set_weights'):
            self._levels.set_weights(weights)

    def set_curriculum_progress(self, progress):
        """Schedule future training resets. None uses the standard spawn."""
        if progress is not None and not 0 <= progress <= 1:
            raise ValueError('curriculum progress must be in [0, 1]')
        self._curriculum_progress = progress

    def _curriculum_start(self):
        level = self.level
        if not level._metadata.get('generator'):
            return
        # Exclude the gem ledge. Start with the last two approach ledges,
        # then expand the eligible suffix to the whole outward route.
        route = level._metadata.get('waypoints', ())[:-1]
        if not route or self.np_random.random() < 0.5:
            return
        span = min(len(route), 2 + math.ceil(self._curriculum_progress * len(route)))
        p = self.game.player
        for index in self.np_random.permutation(span):
            row, first, last = route[-1 - int(index)]
            x = (first + last + 1) * TILE_SIZE / 2 - p.w / 2
            y = row * TILE_SIZE - p.h
            rect = Rect(x, y, p.w, p.h)
            if not (0 <= x <= level.width - p.w and 0 <= y <= level.height - p.h):
                continue
            if not any(s.y == y + p.h and x < s.x + s.w and x + p.w > s.x
                       for s in level.platforms):
                continue
            if overlaps(rect, level.gem) or any(overlaps(rect, obstacle)
                                                for obstacle in (*level.platforms, *level.hazards)):
                continue
            p.x, p.y, p.grounded = x, y, True
            return

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if 'level' in options:
            hint = options['level']
            level = _load_level(hint)
        else:
            level, hint = self._sample_level(self.np_random)
        self._level_ref = self._ref_for(level, hint)
        if self.game is None:
            self.game = Game(level, seed=seed, max_steps=self._max_steps)
        else:
            self.game.reset(seed=seed, level=level)
        if self._curriculum_progress is not None:
            self._curriculum_start()
        self._static = self._static_grids(level)
        self._had_gem = False
        return self._observation(), self._info(gem_event=False)

    def step(self, action):
        if self.game is None:
            raise RuntimeError('step() called before reset()')
        if not self.action_space.contains(action):
            raise ValueError(f'action: expected an integer in [0, 6), got {action!r}')
        game = self.game
        reward = 0.0
        phi_before = self.potential() if self.distance_shaping else 0.0
        gem_event = False
        engine_steps = 0
        for _ in range(self.frame_skip):
            result = game.step(int(action))
            engine_steps += 1
            reward -= self.step_penalty
            if result.state.gem_collected and not self._had_gem:
                self._had_gem = gem_event = True
                if self.level.win_condition == 'exit_with_gem':
                    reward += self.gem_reward
            if result.done:
                break
        if result.won:
            reward += self.win_reward
        elif result.dead:
            reward -= self.death_penalty
        respawned = bool(result.dead and (self.respawn == 'room' and respawn_in_room(game)
                                          or self.respawn == 'start' and respawn_at_start(game)))
        dead = result.dead and not respawned
        terminated = result.won or dead or (result.timeout and self.terminal_clock)
        if self.distance_shaping:
            if self.shaping_gamma is None:
                next_term = self.potential()
            else:
                next_term = 0.0 if terminated else self.shaping_gamma * self.potential()
            reward += self.distance_shaping * (next_term - phi_before)
        info = self._info(gem_event=gem_event)
        info['engine_steps'] = engine_steps
        info['respawned'] = respawned
        return self._observation(), reward, terminated, result.timeout and not terminated, info

    def potential(self) -> float:
        """Minus the straight-line length, in screens, of the route still to
        run: to the gem (and from it to the door) or, carrying it, to the door."""
        level = self.level
        px, py = self._player_centre()

        def dist(ax, ay, bx, by):
            return math.hypot((bx - ax) / SCREEN_WIDTH, (by - ay) / SCREEN_HEIGHT)

        g = level.gem
        gx, gy = g.x + g.w / 2, g.y + g.h / 2
        e = level.exit
        needs_door = level.win_condition == 'exit_with_gem'
        if needs_door:
            ex, ey = e.x + e.w / 2, e.y + e.h / 2
            if self.game.has_gem:
                return -dist(px, py, ex, ey)
            return -(dist(px, py, gx, gy) + dist(gx, gy, ex, ey))
        return -dist(px, py, gx, gy)

    def render(self):
        if self.render_mode != 'rgb_array':
            return None
        if self._human_renderer is None:
            from rendering import PygameRenderer, ViewConfig, ViewMode
            self._human_renderer = PygameRenderer(
                headless=True, view=ViewConfig(mode=ViewMode.FULL, canvas_size=None))
        return self._human_renderer.render_rgb(self.game)

    def close(self):
        for r in (self._obs_renderer, self._human_renderer):
            if r is not None:
                r.close()
        self._obs_renderer = self._human_renderer = None

    # -- observations ------------------------------------------------------

    def _observation(self):
        vec = self._vector()
        if self.obs_mode == 'grid':
            return {'grid': self._grid(), 'vec': vec}
        return {'pixels': self._pixels(), 'vec': vec}

    def _player_centre(self):
        p = self.game.player
        return p.x + p.w / 2, p.y + p.h / 2

    def _grid(self) -> np.ndarray:
        centre = self._player_centre()
        local = self._crop(self._static[0], TILE_SIZE, *centre)
        parts = [local]
        if len(self._static) > 1:
            parts.append(self._crop(self._static[1], COARSE_CELL_SIZE, *centre))
        if self.mover_view:
            parts.append(self._mover_crop(*centre))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _mover_crop(self, px, py) -> np.ndarray:
        """``MOVER_CHANNELS`` (and the ``ENEMY_AHEAD`` channels) aligned with
        the local crop (see ``_crop``)."""
        cols, rows = self.grid_size
        pad_x, pad_y = self._pad
        ahead = ENEMY_AHEAD if self.enemy_ahead else ()
        out = np.zeros((len(MOVER_CHANNELS) + len(ahead), rows, cols), np.uint8)
        pc, pr = int(px // TILE_SIZE), int(py // TILE_SIZE)
        t = self.game.step_count
        for m in self.level.movers:
            base = 0 if m.kind == 'enemy' else 1
            times = ((base, t), (base + 2, t + MOVER_SOON))
            if base == 0:
                times += tuple((len(MOVER_CHANNELS) + i, t + d) for i, d in enumerate(ahead))
            for ch, when in times:
                x, y = m.at(when)
                c0, c1 = int(x // TILE_SIZE), int(-(-(x + m.w) // TILE_SIZE)) - 1
                r0, r1 = int(y // TILE_SIZE), int(-(-(y + m.h) // TILE_SIZE)) - 1
                c0, c1 = max(c0 + pad_x - pc, 0), min(c1 + pad_x - pc, cols - 1)
                r0, r1 = max(r0 + pad_y - pr, 0), min(r1 + pad_y - pr, rows - 1)
                if c0 <= c1 and r0 <= r1:
                    out[ch, r0:r1 + 1, c0:c1 + 1] = 1
        return out

    def _crop(self, static, cell_size, px, py):
        cols, rows = self.grid_size
        pad_x, pad_y = self._pad
        # (pr, pc): the world tile under the player centre. The static grid is
        # padded by (pad_y, pad_x), so a crop centred on that tile starts at
        # padded row pr and padded column pc; world tile (wr, wc) lands at crop
        # (wr + pad_y - pr, wc + pad_x - pc).
        pc = int(px // cell_size)
        pr = int(py // cell_size)
        height = static.shape[1]
        if 0 <= pr and pr + rows <= height:
            crop = static[:, pr:pr + rows, pc:pc + cols].copy()
        else:
            # Above the open top or falling below the world: rows beyond the
            # padding are open and outside.
            crop = np.zeros((len(GRID_CHANNELS), rows, cols), np.uint8)
            crop[OUTSIDE] = 1
            world_cols = self.level.width // cell_size
            left, right = pad_x - pc, pad_x - pc + world_cols
            crop[SOLID, :, :max(left, 0)] = 1         # the side walls extend
            crop[SOLID, :, max(right, 0):] = 1        # at every height
            lo, hi = max(pr, 0), min(pr + rows, height)
            if lo < hi:
                crop[:, lo - pr:hi - pr] = static[:, lo:hi, pc:pc + cols]
        if self.game.has_gem:
            crop[GEM].fill(0)
        return crop

    def _pixels(self) -> np.ndarray:
        if self._obs_renderer is None:
            from rendering import PygameRenderer, ViewConfig, ViewMode
            view = (ViewConfig(mode=ViewMode.FOLLOW) if self.view == 'follow' else
                    ViewConfig(mode=ViewMode.FULL, canvas_size=(480, 320), downscale=2))
            self._obs_renderer = PygameRenderer(headless=True, view=view)
        return self._obs_renderer.render_rgb(self.game)

    def _vector(self) -> np.ndarray:
        game, level = self.game, self.level
        p, phys = game.player, game.physics
        px, py = self._player_centre()
        g = level.gem
        vec = np.zeros(len(VEC_FIELDS), np.float32)
        vec[0] = p.vx / phys.move_speed
        vec[1] = p.vy / phys.max_fall_speed
        vec[2] = p.grounded
        vec[3] = game.has_gem
        vec[4] = level.win_condition == 'exit_with_gem'
        vec[5] = (px % TILE_SIZE) / TILE_SIZE
        vec[6] = (py % TILE_SIZE) / TILE_SIZE
        if not game.has_gem:
            vec[7] = (g.x + g.w / 2 - px) / SCREEN_WIDTH
            vec[8] = (g.y + g.h / 2 - py) / SCREEN_HEIGHT
        e = level.exit
        if e is not None:
            vec[9] = (e.x + e.w / 2 - px) / SCREEN_WIDTH
            vec[10] = (e.y + e.h / 2 - py) / SCREEN_HEIGHT
        if self.bounded_goal:
            for offset in (vec[7:9], vec[9:11]):
                offset /= max(1.0, abs(offset[0]), abs(offset[1]))
        if not self.goal_vector:
            vec[GOAL_FIELDS] = 0.0
        if game.max_steps is not None:
            vec[11] = (game.max_steps - game.step_count) / game.max_steps
        else:
            vec[11] = 1.0
        # Goal offsets are already within +-8 screens; this also bounds the
        # velocity ratios under unusual custom physics.
        return np.clip(vec, -MAX_SCREENS, MAX_SCREENS, out=vec)

    def _info(self, gem_event: bool) -> dict:
        game = self.game
        return {
            'level_name': self.level.name,
            'step_count': game.step_count,
            'has_gem': game.has_gem,
            'gem_collected_event': gem_event,
            'is_success': game.is_won,
            'level_ref': _copy_ref(self._level_ref),
            'respawned': False,
        }
