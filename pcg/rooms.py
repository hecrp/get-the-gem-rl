"""Room-chain levels: a level made of screen-sized rooms in a line.

A ``generator_v2`` level is one big space with rooms only as a virtual grid,
so a player can wander anywhere and get lost. Here every room is enclosed by
walls and has exactly one way in and one way out, and the rooms form a chain
that goes right or up (a staircase of rooms, as in many platformers). The
challenge sits inside each room: a climb of reversible ledges from the room's
floor to its exit, with spikes and distractor ledges by ``hazards`` and
``difficulty``. The gem is at the top of the last room.

    room i ──exit──► room i+1 ──exit──► ... ──► last room (gem)

Exits:

* ``right``: a doorway in the shared wall, its sill ``k`` tiles above the
  floor. A porch ledge leads to it on each side.
* ``up``: a hole in the ceiling. A ledge under it is within a jump of the
  floor of the room above, and the ceiling over that ledge is cut back.

Rooms of varying size (``min_w``/``min_h``): every room still owns one
screen-sized cell of the grid (``room_w`` x ``room_h``, the camera's view),
but its walls enclose a smaller box inside it, drawn per room. The rest of
the cell is solid rock, which ``metadata["dark"]`` marks for the renderers to
paint black. A ``right`` exit then becomes a short corridor through the rock
from one box to the next; an ``up`` exit needs the two boxes to touch, so the
lower room sits at the top of its cell and the upper one at the bottom.

The floor of every room is solid (spikes aside), and every ledge in a room can
be left by walking off it, so a living player can always get back to the floor
and climb again: no living state is unwinnable. The world is enclosed, so a
death is always a hazard, never a fall. Each room's metadata gives its box and
its entry point, which a checkpoint rule can use to respawn the player there.

Ledges are placed with the same measured jump table as v1 and v2 (see
``JumpTable``). Each room is then checked by simulating the engine: a
best-first search over whole decisions must get from the room's entry into
the next room (or to the gem). A room that fails is rebuilt from its next
substream, so a level is always winnable when it is returned.

    from pcg.rooms import RoomsConfig
    level = RoomsConfig(rooms=6).generate(seed=3)
"""
from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass, replace

from game import Game, Level
from game.actions import Action
from game.constants import MAX_WORLD_H, MAX_WORLD_W, TILE_SIZE
from game.entities import Mover
from game.physics import PhysicsConfig

from .jump_table import JumpTable, build_jump_table
from .rng import substream

ROOMS_VERSION = 1
REF_KIND = 'pcg_rooms'
EMPTY, SOLID, SPIKE = 0, 1, 2
DOOR_H = 3            # doorway height in tiles (the player is 2 tiles tall)
HOLE_W = 4            # width of a ceiling hole
UP_RISE = 4           # floor of the room above, in tiles above the ledge under the hole
MIN_W, MIN_H = 18, 12  # smallest room box: a climb, a ceiling hole that overlaps the next room
UP_ENTRY_W = 24       # smallest box of a room entered through a hole in its floor
BOX_TRIES = 6         # redraws of the next room's box before a room of varying size fails
ENEMY = (8, 8)        # enemy size in px
LIFT = (24, 6)        # lift size in px (3 tiles wide)
MOVER_PERIOD = 384    # every mover's round trip divides it (see _place_movers)


class GenFail(Exception):
    """Internal: one attempt could not lay out a room."""


class GenerationError(Exception):
    """No valid level within ``max_attempts``."""


@dataclass(frozen=True)
class RoomsConfig:
    rooms: int = 6                  # rooms in the chain, the last one holds the gem
    room_w: int = 30                # room size in tiles, walls included (30x20 = one screen)
    room_h: int = 20
    difficulty: float = 0.5         # take-off windows, ledge widths, doorway heights
    hazards: float = 0.3            # spikes on ledges and on the floor; 0 = none
    up: float = 0.5                 # probability that the next room is above, not to the right
    distractors: bool = True        # dead-end ledges off the climb
    win_condition: str = 'gem'      # 'exit_with_gem' adds a door beside the gem
    max_attempts: int = 12
    room_tries: int = 8             # rebuilds of one room before the attempt fails
    name: str = 'rooms'
    clock: float = 1.0              # multiplies the estimated step limit (layout unchanged)
    min_w: int | None = None        # rooms of varying size: each room's box is drawn in
    min_h: int | None = None        # [min_w, room_w] x [min_h, room_h] inside its cell
    enemies: float = 0.0            # patrolling enemies on the floor and on climb ledges; 0 = none
    lifts: float = 0.0              # chance of a lift beside each room's exit ledge; 0 = none

    def __post_init__(self):
        if self.room_w < 20 or self.room_h < 16:
            raise ValueError('room size: expected at least 20x16 tiles')
        if (self.min_w is None) != (self.min_h is None):
            raise ValueError('min_w, min_h: set both or neither')
        if self.min_w is not None and not (MIN_W <= self.min_w <= self.room_w
                                           and MIN_H <= self.min_h <= self.room_h):
            raise ValueError(f'min_w, min_h: expected {MIN_W}..room_w and {MIN_H}..room_h')
        if not all(0 <= v <= 1 for v in (self.difficulty, self.hazards, self.up,
                                         self.enemies, self.lifts)):
            raise ValueError('difficulty, hazards, up, enemies, lifts: expected values in [0, 1]')
        if self.win_condition not in ('gem', 'exit_with_gem'):
            raise ValueError('win_condition: expected gem or exit_with_gem')
        if not self.clock > 0:
            raise ValueError('clock: expected a positive factor')
        max_w = MAX_WORLD_W // (self.room_w * TILE_SIZE)
        max_h = MAX_WORLD_H // (self.room_h * TILE_SIZE)
        if not 1 <= self.rooms <= max_w + max_h - 1:
            raise ValueError(f'rooms: {self.room_w}x{self.room_h} rooms fit at most '
                             f'{max_w + max_h - 1} in a chain within the world size limit')

    def to_dict(self) -> dict:
        out = asdict(self)
        for key, default in (('clock', 1.0), ('min_w', None), ('min_h', None),
                             ('enemies', 0.0), ('lifts', 0.0)):
            if out[key] == default:     # keeps the refs and hashes of earlier levels
                del out[key]
        return out

    def generate(self, seed: int, physics: PhysicsConfig | None = None) -> Level:
        table = build_jump_table(physics)
        for attempt in range(self.max_attempts):
            try:
                return _generate_once(seed, attempt, self, table)
            except GenFail:
                continue
        raise GenerationError(f'seed {seed}: no valid level after {self.max_attempts} attempts')

    def ref(self, seed: int, preset: str | None = None) -> dict:
        return {'kind': REF_KIND, 'preset': preset, 'seed': seed, 'config': self.to_dict(),
                'generator_version': ROOMS_VERSION}


@dataclass(frozen=True)
class RoomsSpace:
    """A distribution of room-chain configs: each seed draws its own number of
    rooms, difficulty and hazards (uniform, from a substream of the seed), so
    one preset mixes short and long chains. The other knobs are fixed."""
    rooms: tuple = (1, 8)
    difficulty: tuple = (0.5, 0.5)
    hazards: tuple = (0.3, 0.3)
    up: float = 0.5
    clock: float = 1.0
    win_condition: str = 'gem'
    name: str = 'rooms_space'
    min_w: int | None = None
    min_h: int | None = None
    enemies: tuple = (0.0, 0.0)
    lifts: tuple = (0.0, 0.0)

    def __post_init__(self):
        for lo, hi in (self.rooms, self.difficulty, self.hazards, self.enemies, self.lifts):
            if lo > hi:
                raise ValueError('ranges: expected (lo, hi) with lo <= hi')
        self.draw(0)                    # validates the extremes through RoomsConfig
        RoomsConfig(rooms=self.rooms[1], clock=self.clock, win_condition=self.win_condition,
                    min_w=self.min_w, min_h=self.min_h)

    def draw(self, seed: int) -> RoomsConfig:
        rng = substream(seed, 0, 'space')
        return RoomsConfig(rooms=rng.rint(*self.rooms), difficulty=_q(rng, *self.difficulty),
                           hazards=_q(rng, *self.hazards), up=self.up, clock=self.clock,
                           win_condition=self.win_condition, name=self.name,
                           min_w=self.min_w, min_h=self.min_h,
                           enemies=_q(rng, *self.enemies) if self.enemies[1] else 0.0,
                           lifts=_q(rng, *self.lifts) if self.lifts[1] else 0.0)

    def to_dict(self) -> dict:
        out = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}
        for key, default in (('min_w', None), ('min_h', None), ('enemies', [0.0, 0.0]),
                             ('lifts', [0.0, 0.0])):
            if out[key] == default:     # keeps the refs of earlier spaces
                del out[key]
        return out

    def generate(self, seed: int, physics: PhysicsConfig | None = None) -> Level:
        """A seed whose drawn chain cannot be built falls back to one room fewer,
        down to one, so a training range has a level for every seed."""
        cfg = self.draw(seed)
        while True:
            try:
                return cfg.generate(seed, physics)
            except GenerationError:
                if cfg.rooms == 1:
                    raise
                cfg = replace(cfg, rooms=cfg.rooms - 1)

    def ref(self, seed: int, preset: str | None = None) -> dict:
        return {'kind': REF_KIND, 'preset': preset, 'seed': seed,
                'config': {'type': 'space', **self.to_dict()}, 'generator_version': ROOMS_VERSION}


def _q(rng, lo: float, hi: float, step: float = 0.05) -> float:
    n = round((hi - lo) / step)
    return round(lo + step * rng.rint(0, n), 4)


def resolve_ref_rooms(ref: dict) -> Level:
    if ref.get('kind') != REF_KIND or ref.get('generator_version') != ROOMS_VERSION:
        raise ValueError(f'not a rooms v{ROOMS_VERSION} ref: {ref!r}')
    config = dict(ref['config'])
    if config.pop('type', 'config') == 'space':
        config = {k: tuple(v) if isinstance(v, list) else v for k, v in config.items()}
        return RoomsSpace(**config).generate(ref['seed'])
    return RoomsConfig(**config).generate(ref['seed'])


@dataclass
class Ledge:
    r: int
    c0: int
    c1: int

    @property
    def mid(self) -> int:
        return (self.c0 + self.c1) // 2


@dataclass
class Room:
    gx: int
    gy: int
    c0: int = 0                     # top-left tile of the room box (walls included)
    r0: int = 0
    w: int = 0                      # box size in tiles, walls included
    h: int = 0
    cx: int = 0                     # top-left tile of the room's screen cell
    cy: int = 0
    entry: tuple = ()               # (col, row) of the tile the player stands in on arrival
    exit: str = 'goal'              # 'right', 'up' or 'goal'
    target: Ledge | None = None     # the ledge the climb must reach (porch, ledge under the hole)
    keep: tuple = ()                # floor columns kept free of spikes


# -- reachability by simulation -------------------------------------------------

L_, R_, J_, LJ, RJ, N_ = (Action.LEFT, Action.RIGHT, Action.JUMP, Action.LEFT_JUMP,
                          Action.RIGHT_JUMP, Action.NOOP)


def _schedules():
    out = []
    for walk, jump in ((L_, LJ), (R_, RJ)):
        for n in (1, 2, 4, 8):
            out.append((walk,) * n)
        for lead in (0, 1, 2, 3):
            for coast in (0, 1, 2, 3, 5, 8, 12):
                out.append((walk,) * lead + (jump,) + (walk,) * coast)
        out.append((jump, N_, N_, (L_ if walk == R_ else R_)))
    out.append((J_,))
    return out


SCHEDULES = _schedules()


def reachable(level: Level, goal_box=None, node_limit: int = 600, frame_skip: int = 4,
              exact: bool = True) -> bool:
    """Whether a player starting at the level's spawn can stand inside
    ``goal_box`` (``(x0, y0, x1, y1)`` in pixels, the player's centre) or take the gem,
    by whole decisions: best-first by distance to the box (the gem when
    ``goal_box`` is ``None``). Landings are deduplicated per pixel, or per
    tile with ``exact=False``: faster, never wrong when it says yes, but it
    can miss a route, because two landings on one tile can differ in which
    jumps they allow."""
    sim = Game(level, max_steps=None)
    sim.reset()
    if goal_box is None:
        g = level.gem
        goal_box = (g.x, g.y, g.x + g.w, g.y + g.h)
    gx0, gy0, gx1, gy1 = goal_box

    def done(p):
        cx, cy = p.x + p.w / 2, p.y + p.h / 2
        return gx0 <= cx <= gx1 and gy0 <= cy <= gy1

    def dist(p):
        cx, cy = p.x + p.w / 2, p.y + p.h / 2
        return max(gx0 - cx, 0, cx - gx1) + max(gy0 - cy, 0, cy - gy1)

    start = sim.save_state()
    unit = 1 if exact else TILE_SIZE
    # With movers, a landing is also told apart by the quarter of the movers'
    # common period it happens in (waiting for an enemy to pass is a route).
    period = math.lcm(*(m.period() or 1 for m in level.movers)) if level.movers else 0

    def key(p, t):
        k = (round(p.x / unit), round(p.y / unit))
        return k + ((t % period) * 4 // period,) if period else k

    seen = {key(sim.player, 0)}
    heap, k = [(dist(sim.player), 0, start)], 1
    expanded = 0
    while heap and expanded < node_limit:
        _, _, state = heapq.heappop(heap)
        expanded += 1
        for schedule in SCHEDULES:
            sim.load_state(state)
            p = sim.player
            airborne = False
            for i in range(len(schedule) + 40):
                a = schedule[i] if i < len(schedule) else N_
                for _ in range(frame_skip):
                    sim.step(a)
                    if sim.is_done:
                        break
                    airborne |= not p.grounded
                    if p.grounded and done(p):
                        return True
                if sim.is_done:
                    if sim.is_won:
                        return True
                    break
                if p.grounded and (airborne or i + 1 >= len(schedule)):
                    break
            if sim.is_done or not p.grounded:
                continue
            kk = key(p, sim.step_count)
            if kk in seen:
                continue
            seen.add(kk)
            heapq.heappush(heap, (dist(p), k, sim.save_state()))
            k += 1
    return False


# -- movers -------------------------------------------------------------------------

def _place_movers(rng, cfg: RoomsConfig, room: Room, path: list, grid) -> list[Mover]:
    """Enemies and a lift for one built room (its spikes already in ``grid``).

    * Enemies patrol a stretch of floor or the top of a climb ledge, never the
      exit ledge and never near the room's entry, so a player who has just
      arrived can always wait there safely.
    * A lift rises and falls beside a climb ledge (the exit ledge if there is
      room), its top stop level with it: a shortcut, never a requirement (a
      one-way platform cannot block).

    Every round trip divides ``MOVER_PERIOD`` steps, so a player arriving at
    any time can wait at the entry until the movers are where the simulated
    check (which starts at step 0) saw them. Speeds of 1/2 or 1 px and ends on
    whole pixels keep every position exact."""
    T, D = TILE_SIZE, cfg.difficulty
    r_top, r_bot, c_lo, c_hi = room.r0 + 1, room.r0 + room.h - 2, room.c0 + 1, room.c0 + room.w - 2
    fl = r_bot + 1
    ec, er = room.entry
    k0, k1 = room.keep

    def safe(c0, c1, r0, r1):
        """The tile box stays clear of the entry and of the kept floor."""
        near_entry = c0 <= ec + 5 and c1 >= ec - 4 and r0 <= er + 1 and r1 >= er - 3
        return not near_entry and not (r1 >= fl - 2 and c0 <= k1 + 1 and c1 >= k0 - 1)

    def lengths(span, speed):
        """Patrol lengths in tiles that fit ``span`` and divide the period."""
        return [n for n in (2, 3, 4, 6, 8, 12)
                if n <= span and MOVER_PERIOD % round(2 * n * T / speed) == 0]

    def patrol(kind, c0, c1, y, w, h, speed):
        """A mover along tiles ``c0..c1`` (inclusive) at height ``y`` px."""
        ns = lengths(c1 - c0 + 1 - w // T, speed)
        if not ns:
            return None
        n = rng.choice(ns)
        x0 = (c0 + rng.rint(0, c1 - c0 + 1 - w // T - n)) * T
        steps = round(2 * n * T / speed)
        return Mover(kind, x0, y, x0 + n * T, y, w, h, speed, rng.rint(0, steps - 1) * speed)

    out = []
    cap = 1 + round(2 * cfg.enemies)
    if cfg.enemies > 0:
        slots = []
        # floor stretches: solid floor, nothing in the two rows above
        runs, c = [], c_lo
        while c <= c_hi:
            if grid[fl][c] and not grid[fl - 1][c] and not grid[fl - 2][c] and safe(c, c, fl - 1, fl - 1):
                c1 = c
                while (c1 + 1 <= c_hi and grid[fl][c1 + 1] and not grid[fl - 1][c1 + 1]
                       and not grid[fl - 2][c1 + 1] and safe(c1 + 1, c1 + 1, fl - 1, fl - 1)):
                    c1 += 1
                if c1 - c + 1 >= 4:
                    runs.append((c, c1))
                c = c1 + 1
            else:
                c += 1
        for c0, c1 in runs:
            if rng.chance(cfg.enemies):
                slots.append((c0, c1, (fl - 1) * T))
        # climb ledges, the take-off floor and the exit ledge excluded
        for l in path[1:-1]:
            if (l.c1 - l.c0 + 1 >= 5 and safe(l.c0, l.c1, l.r - 1, l.r - 1)
                    and not any(grid[l.r - 1][c] for c in range(l.c0, l.c1 + 1))
                    and rng.chance(0.5 * cfg.enemies)):
                slots.append((l.c0, l.c1, (l.r - 1) * T))
        rng.shuffle(slots)
        for c0, c1, y in slots[:cap]:
            speed = 1.0 if rng.chance(D) else 0.5
            m = patrol('enemy', c0, c1, y + T - ENEMY[1], *ENEMY, speed)
            if m:
                out.append(m)
    if cfg.lifts > 0 and len(path) > 1 and rng.chance(cfg.lifts):
        # beside the exit ledge first, then beside the other climb ledges, top down
        speed, lw = 0.5, LIFT[0] // T
        spots = []
        for l in sorted(path[1:], key=lambda l: (l is not path[-1], l.r)):
            sides = [1, -1]
            rng.shuffle(sides)
            spots += [(l, side, rng.rint(1, 2)) for side in sides]
        for t, side, gap in spots:
            lc0 = t.c1 + 1 + gap if side > 0 else t.c0 - gap - lw
            ns = [n for n in lengths(fl - 2 - t.r, speed) if n >= 3]
            if lc0 < c_lo or lc0 + lw - 1 > c_hi or not ns:
                continue
            n = max(ns)
            box = (lc0, lc0 + lw - 1, t.r - 3, t.r + n)
            if not safe(*box) or any(grid[r][c] for r in range(box[2], box[3] + 1)
                                     for c in range(box[0], box[1] + 1)):
                continue
            steps = round(2 * n * T / speed)
            out.append(Mover('lift', lc0 * T, t.r * T, lc0 * T, (t.r + n) * T, *LIFT, speed,
                             rng.rint(0, steps - 1) * speed))
            break
    return out


def _wait(movers) -> int:
    """Steps until the movers of a room repeat (0 without movers)."""
    return math.lcm(*(m.period() for m in movers)) if movers else 0


# -- the generator --------------------------------------------------------------

def _chain(rng, cfg: RoomsConfig) -> list[Room]:
    max_w = MAX_WORLD_W // (cfg.room_w * TILE_SIZE)
    max_h = MAX_WORLD_H // (cfg.room_h * TILE_SIZE)
    steps, x, y = [], 0, 0
    for _ in range(cfg.rooms - 1):
        can_up, can_right = -y + 1 < max_h, x + 1 < max_w
        go_up = can_up and (not can_right or rng.chance(cfg.up))
        steps.append('up' if go_up else 'right')
        x, y = (x, y - 1) if go_up else (x + 1, y)
    rooms, x, y = [Room(0, 0)], 0, 0
    for s in steps:
        x, y = (x, y - 1) if s == 'up' else (x + 1, y)
        rooms.append(Room(x, y))
    top = min(r.gy for r in rooms)
    for room, s in zip(rooms, steps + ['goal']):
        room.gy -= top
        room.cx, room.cy = room.gx * cfg.room_w, room.gy * cfg.room_h
        room.c0, room.r0, room.w, room.h = room.cx, room.cy, cfg.room_w, cfg.room_h
        room.exit = s
    return rooms


def _draw_box(rng, room: Room, prev: Room | None, cfg: RoomsConfig) -> bool:
    """Draw ``room``'s box inside its cell so that the way in from ``prev`` can
    be built: an ``up`` link needs the boxes to touch (lower room at the top of
    its cell, upper room at the bottom) with enough shared columns for the
    hole; a ``right`` link needs a doorway row that fits both rooms. False if
    no draw fits."""
    CW, CH = cfg.room_w, cfg.room_h
    enter_up = prev is not None and prev.exit == 'up'
    enter_door = prev is not None and prev.exit == 'right'
    exit_up = room.exit == 'up'
    for _ in range(16):
        # a room entered from below loses ~13 floor columns to the hole and its landing
        w = rng.rint(max(cfg.min_w, UP_ENTRY_W) if enter_up else cfg.min_w, CW)
        h = CH if enter_up and exit_up else rng.rint(cfg.min_h, CH)
        if enter_up:
            rows = [room.cy + CH - h]                       # touches the room below
        elif exit_up:
            rows = [room.cy]                                # touches the room above
        else:
            rows = list(range(room.cy, room.cy + CH - h + 1))
        if enter_door:
            rows = [r for r in rows if _door_rows(prev, r, h, 0.0)]
        cols = list(range(room.cx, room.cx + CW - w + 1))
        if enter_up:
            cols = [c for c in cols if _hole_cols(prev.c0, prev.w, c, w)]
        if rows and cols:
            room.w, room.h, room.r0, room.c0 = w, h, rng.choice(rows), rng.choice(cols)
            return True
    return False


def _hole_cols(a_c0, a_w, b_c0, b_w) -> range:
    """Columns where a ceiling hole may start: inside the lower box with the
    margins of the fixed-size layout, and with room on the upper box's floor
    for the landing beside it."""
    return range(max(a_c0 + 6, b_c0 + 6), min(a_c0 + a_w - 7 - HOLE_W, b_c0 + b_w - 7 - HOLE_W) + 1)


def _door_rows(a: Room, b_r0: int, b_h: int, difficulty: float) -> range:
    """Rows ``y`` (the doorway's sill, the porch row in ``b``) for a doorway
    from ``a`` to a box at ``b_r0`` of height ``b_h``: ``k = floor - y`` tiles
    above ``a``'s floor as in the fixed-size layout, and inside ``b`` with
    headroom over the porch."""
    fa, fb = a.r0 + a.h - 1, b_r0 + b_h - 1
    k_hi = a.h - 6
    k_lo = max(3, round(3 + (k_hi - 3) * difficulty * 0.5))
    return range(max(fa - k_hi, fb - (b_h - 6)), min(fa - k_lo, fb) + 1)


def _generate_once(seed: int, attempt: int, cfg: RoomsConfig, table: JumpTable) -> Level:
    RW, RH, D, HZ = cfg.room_w, cfg.room_h, cfg.difficulty, cfg.hazards   # RW x RH: the cell
    window = table.window
    rng = substream(seed, attempt, 'layout')
    rooms = _chain(rng, cfg)
    C = (max(r.gx for r in rooms) + 1) * RW
    R = (max(r.gy for r in rooms) + 1) * RH
    grid = [bytearray([SOLID]) * C for _ in range(R)]
    reserved = [bytearray(C) for _ in range(R)]

    def interior(room):
        return room.r0 + 1, room.r0 + room.h - 2, room.c0 + 1, room.c0 + room.w - 2

    def carve(room):
        r0, r1, c0, c1 = interior(room)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                grid[r][c] = EMPTY

    variable = cfg.min_w is not None
    if variable:                        # boxes are drawn room by room in stage 2
        if not _draw_box(substream(seed, attempt, 'box0'), rooms[0], None, cfg):
            raise GenFail('room 0: no box')
        carve(rooms[0])
    else:
        for room in rooms:
            carve(room)

    def reserve(r0, r1, c0, c1, journal=None):
        for r in range(max(r0, 0), min(r1, R - 1) + 1):
            for c in range(max(c0, 0), min(c1, C - 1) + 1):
                if not reserved[r][c]:
                    reserved[r][c] = 1
                    if journal is not None:
                        journal.append((r, c))

    # ---- stage 1: transitions (doorways, ceiling holes) and entries ----------
    w_lo, w_hi = (3 if D > 0.6 else 4), (8 if D < 0.7 else 6)
    first = rooms[0]
    first.entry = (first.c0 + 3, first.r0 + first.h - 2)
    first.keep = (first.c0 + 1, first.c0 + 8)

    def connect(a, b, rng) -> int:
        """The doorway or ceiling hole from ``a`` into ``b``: sets ``a.target``,
        ``b.entry`` and ``b.keep``; returns the corridor length in tiles."""
        fl = a.r0 + a.h - 1                                  # floor row of a
        if a.exit == 'right':
            if not variable:                                 # fixed size: b's floor is a's
                k_hi = RH - 6
                k = rng.rint(max(3, round(3 + (k_hi - 3) * D * 0.5)), k_hi)
                y = fl - k
            else:
                rows = _door_rows(a, b.r0, b.h, D) or _door_rows(a, b.r0, b.h, 0.0)
                y = rng.choice(list(rows))
            ca, cb = a.c0 + a.w - 1, b.c0
            for r in range(y - DOOR_H, y):
                for c in range(ca, cb + 1):                  # the doorway, through the rock between
                    grid[r][c] = EMPTY
            wp = rng.rint(3, 5)
            a.target = Ledge(y, ca - wp, ca - 1)
            reserve(y - DOOR_H - 1, y - 1, ca - wp - 1, ca - 1)
            porch = Ledge(y, cb + 1, cb + rng.rint(3, 5))
            for c in range(porch.c0, porch.c1 + 1):
                grid[y][c] = SOLID
            reserve(y - DOOR_H - 1, y + 2, cb + 1, porch.c1 + 2)
            b.entry = (porch.c0, y - 1)
            b.keep = (cb + 1, porch.c1 + 3)
            return cb - ca - 1
        else:                                                # up
            fb = a.r0 - 1                                    # floor row of b
            cols = _hole_cols(a.c0, a.w, b.c0, b.w)         # the fixed size's range when equal
            h0 = rng.rint(cols.start, cols.stop - 1)
            for c in range(h0, h0 + HOLE_W):
                grid[fb][c] = EMPTY                          # hole in b's floor
            for c in range(h0 - 3, h0 + HOLE_W + 3):
                grid[a.r0][c] = EMPTY                        # a's ceiling cut back
            side = rng.choice([-1, 1])
            if side < 0:
                a.target = Ledge(fb + UP_RISE, h0 - 2, h0 + 1)
            else:
                a.target = Ledge(fb + UP_RISE, h0 + HOLE_W - 2, h0 + HOLE_W + 1)
            reserve(a.r0, a.target.r + 2, h0 - 4, h0 + HOLE_W + 3)
            land = h0 - 2 if side < 0 else h0 + HOLE_W + 1
            reserve(fb - 4, fb - 1, h0 - 5, h0 + HOLE_W + 4)
            b.entry = (land, fb - 1)
            b.keep = (h0 - 6, h0 + HOLE_W + 5)
            return 0

    corridors = 0
    if not variable:
        for a, b in zip(rooms, rooms[1:]):
            corridors += connect(a, b, rng)

    # ---- stage 2: inside each room, a climb from the floor to the exit --------
    wmin = round(12 - 9 * D)
    moves = [(g, d) for (g, d), w in window.items()
             if abs(d) <= 4 and w >= wmin and window.get((g, -d), 0) >= wmin]
    waypoints, n_dis, n_spikes, est = [], 0, 0, 0

    def free(r0, r1, c0, c1, ignore=()):
        for r in range(max(r0, 0), min(r1, R - 1) + 1):
            row = grid[r]
            for c in range(max(c0, 0), min(c1, C - 1) + 1):
                if row[c] and not any(l.r == r and l.c0 <= c <= l.c1 for l in ignore):
                    return False
        return True

    def unreserved(r, c0, c1):
        return not any(reserved[r][c] for c in range(c0, c1 + 1))

    def build_room(i, room, rng):
        r_top, r_bot, c_lo, c_hi = interior(room)
        fl = r_bot + 1
        placed, journal_all = [], []

        def try_place(a, sign, g, d, w, target=None):
            rb = a.r - d
            if target is not None:
                b0, b1 = target.c0, target.c1
            elif sign > 0:
                b0 = a.c1 + 1 + g
                b1 = b0 + w - 1
            else:
                b1 = a.c0 - 1 - g
                b0 = b1 - w + 1
            if target is None and (b0 < c_lo + 1 or b1 > c_hi - 1 or rb < r_top + 4 or rb > fl - 3):
                return None
            b = Ledge(rb, b0, b1)
            lo = a if a.r >= rb else b
            need_hi = 3 if (a.r != rb and table.walkoff.get((g, -abs(d)), False)) else 7
            if sign > 0:
                za, zb = (a.c1 - 3, b0 + 1), (a.c1 - 1, min(b0 + 3, b1))
            else:
                za, zb = (b1 - 1, a.c0 + 3), (max(b1 - 3, b0), a.c0 + 1)
            zones = [(a.r, za[0], za[1], 7 if a is lo else need_hi)]
            if target is not None and cfg.min_w is not None:
                # The jump onto an exit ledge near the ceiling: clearance up to the
                # ceiling only (the simulated check decides). Fixed-size layouts keep
                # the full 7 rows, so their levels do not change.
                zones = [(a.r, za[0], za[1], min(zones[0][3], a.r - r_top))]
            if target is None:
                zones.append((rb, zb[0], zb[1], 7 if b is lo else need_hi))
                if not unreserved(rb, b0, b1):
                    return None
                if not free(rb - 3, rb + 1, b0 - 1, b1 + 1, ignore=(a,)):
                    return None
            for zr, z0, z1, h_ in zones:
                if not free(zr - h_, zr - 1, z0, z1, ignore=(a, b)):
                    return None
            journal = []
            for c in range(b0, b1 + 1):
                grid[rb][c] = SOLID
            for zr, z0, z1, h_ in zones:
                reserve(zr - h_, zr - 1, z0, z1, journal)
            reserve(rb - 3, rb - 1, b0, b1, journal)
            return b, journal

        def undo(b, journal):
            for c in range(b.c0, b.c1 + 1):
                grid[b.r][c] = EMPTY
            for r, c in journal:
                reserved[r][c] = 0

        def link(cur, t):
            """The move from ``cur`` onto the exit ledge ``t``, if the table allows it."""
            if t.c0 > cur.c1:
                sign, g = 1, t.c0 - cur.c1 - 1
            elif t.c1 < cur.c0:
                sign, g = -1, cur.c0 - t.c1 - 1
            else:
                return None
            d = cur.r - t.r
            if window.get((g, d), 0) < wmin:
                return None
            return sign, g, d

        if room.exit == 'goal':
            anchor = (rng.rint(c_lo + 4, c_hi - 4), rng.rint(r_top + 4, r_top + (r_bot - r_top) // 2))
        else:
            anchor = (room.target.mid, room.target.r)

        def candidates(cur):
            ac, ar = anchor
            dx, dr = ac - cur.mid, ar - cur.r
            pref = [2, 3, 4] if dr < -2 else [-2, -3, -4] if dr > 2 else [-1, 0, 1]
            toward = 1 if dx > 0 else -1
            out, seen_desc = [], set()
            for _ in range(48):
                sign = toward if (abs(dx) > 4 and rng.chance(0.75)) else rng.choice([-1, 1])
                pool = [m for m in moves if m[1] in pref] if rng.chance(0.75) else moves
                pool = pool or moves
                wts = [window[m] if D <= 0.3 else max(1, int((60 - window[m]) ** (1 + 2 * D)))
                       for m in pool]
                g, d = rng.weighted(pool, wts)
                w = rng.rint(w_lo, w_hi)
                desc = (sign, g, d, w)
                if desc in seen_desc:
                    continue
                seen_desc.add(desc)
                res = try_place(cur, *desc)
                if not res:
                    continue
                b, journal = res
                undo(b, journal)
                score = abs(ac - b.mid) + 2 * abs(ar - b.r) + rng.below(6)
                out.append((score, len(out), desc))
                if len(out) == 6:
                    break
            out.sort()
            return [desc for _, _, desc in out]

        # the climb takes off from a stretch of floor (the floor is walkable end to end)
        s0 = None
        if cfg.min_w is not None:       # on real floor, not over the hole of a room entered from below
            starts = [c for c in range(c_lo + 3, c_hi - 8) if all(grid[fl][c + j] == SOLID for j in range(7))]
            s0 = rng.choice(starts) if starts else None
        if s0 is None:
            s0 = rng.rint(c_lo + 3, c_hi - 9)
        start = Ledge(fl, s0, s0 + 6)
        frames, budget, pops = [[start, None, None]], 160, 0
        while True:
            cur, _, cands = frames[-1]
            if room.exit == 'goal':
                if len(frames) > 1 and max(abs(cur.mid - anchor[0]), abs(cur.r - anchor[1])) <= 4:
                    break
            elif len(frames) > 1 or cur.r - room.target.r <= 4:
                mv = link(cur, room.target)
                if mv:
                    res = try_place(cur, mv[0], mv[1], mv[2], 0, target=room.target)
                    if res:
                        frames.append([res[0], res[1], []])
                        break
            if cands is None:
                cands = frames[-1][2] = candidates(cur)
            if not cands:
                if len(frames) == 1:
                    raise GenFail('room blocked')
                pops += 1
                for _ in range(min(1 + pops // 6, len(frames) - 1)):
                    b_, journal, _ = frames.pop()
                    undo(b_, journal)
                continue
            budget -= 1
            if budget < 0:
                raise GenFail('placement budget exhausted')
            b, journal = try_place(cur, *cands.pop(0))
            frames.append([b, journal, None])
        path = [f[0] for f in frames]
        journal_all = [j for f in frames[1:] for j in (f[1] or [])]
        placed = path[1:]

        # floor columns under the first take-off stay clear of spikes
        keep = [room.keep]
        if len(path) > 1:
            keep.append((min(path[0].c1, path[1].c0) - 3, path[1].c1 + 3))
            keep.append((path[1].c0 - 3, path[1].c1 + 3))

        # distractors: dead ends off the climb
        extra = []
        if cfg.distractors and len(path) > 2:
            want = round((len(path) - 1) * (0.3 + 0.7 * D))
            for _ in range(6 * want):
                if len(extra) >= want:
                    break
                a = rng.choice(path[1:-1] + extra)
                g, d = rng.choice(moves)
                res = try_place(a, rng.choice([-1, 1]), g, d, rng.rint(3, 6))
                if res:
                    extra.append(res[0])
                    journal_all.extend(res[1])

        # spikes on wide climb ledges and on the floor
        spikes = []
        if HZ > 0:
            for l in path[1:-1]:
                if l.c1 - l.c0 + 1 >= 5 and rng.chance(0.2 + 0.6 * HZ) and free(l.r - 8, l.r - 1, l.c0, l.c1):
                    n = 1 if HZ < 0.6 else rng.rint(1, 2)
                    c = l.mid - n // 2
                    for j in range(n):
                        spikes.append((l.r - 1, c + j))
            c = c_lo + 2
            while c < c_hi - 2:
                c += rng.rint(3, max(4, int(12 - 8 * HZ)))
                wdt = rng.rint(1, 1 + int(3 * HZ))
                if c + wdt > c_hi - 1 or not rng.chance(0.3 + 0.7 * HZ):
                    continue
                if any(k0 - 1 <= cc <= k1 + 1 for cc in range(c, c + wdt) for k0, k1 in keep):
                    continue
                if not free(fl - 4, fl - 1, c - 1, c + wdt):
                    continue
                for cc in range(c, c + wdt):
                    spikes.append((fl - 1, cc))
                c += wdt + 2
        for r, c in spikes:
            grid[r][c] = SPIKE
        return path, extra, spikes, journal_all

    def snapshot():
        return [bytearray(row) for row in grid], [bytearray(row) for row in reserved]

    with_movers = cfg.enemies > 0 or cfg.lifts > 0

    def build_checked(i, room, tag):
        """Build room ``i`` and check by simulation that its entry reaches the
        next room (or the gem); ``room_tries`` layouts, else GenFail."""
        for t in range(cfg.room_tries):
            rrng = substream(seed, attempt, f'room{i}.{tag}{t}')
            snap = snapshot()
            try:
                path, extra, spikes, journal = build_room(i, room, rrng)
            except GenFail:
                grid[:], reserved[:] = snap
                continue
            if room.exit == 'goal':
                gem, box = (path[-1].mid, path[-1].r - 2), None
            else:
                ir0, ir1, ic0, ic1 = interior(rooms[i + 1])
                box = (ic0 * TILE_SIZE, ir0 * TILE_SIZE, (ic1 + 1) * TILE_SIZE, (ir1 + 1) * TILE_SIZE)
                gem = (ic1 - 1, ir0 + 1)
            # With movers: two placements, then the room without them (so a
            # layout that only the movers spoil is not thrown away).
            for m in ((0, 1, None) if with_movers else (None,)):
                movers = [] if m is None else _place_movers(
                    substream(seed, attempt, f'movers{i}.{tag}{t}.{m}'), cfg, room, path, grid)
                if m is not None and not movers:
                    continue
                level = _emit(grid, room.entry, gem, None, 'gem', 99999, {}, movers=movers)
                # The per-tile pass is never wrong when it says yes. The exact retry
                # rescued no room of varying size in a probe (0 of 27), at 3/4 of the
                # time, so that mode skips it; fixed sizes keep it (same levels).
                if reachable(level, box, exact=False) or (not variable and reachable(level, box)):
                    return path, extra, spikes, movers
            grid[:], reserved[:] = snap
        raise GenFail(f'room {i}: no valid layout in {cfg.room_tries} tries')

    goal, all_movers = None, []
    for i, room in enumerate(rooms):
        if not variable or i + 1 == len(rooms):
            path, extra, spikes, movers = build_checked(i, room, '' if not variable else 'last.')
        else:
            # Draw the next box, link it and build this room; a room that cannot be
            # built redraws only the next box (and its link), not the whole chain.
            nxt = rooms[i + 1]
            for bt in range(BOX_TRIES):
                snap = snapshot()
                if not _draw_box(substream(seed, attempt, f'box{i + 1}.{bt}'), nxt, room, cfg):
                    continue
                carve(nxt)
                cor = connect(room, nxt, substream(seed, attempt, f'link{i}.{bt}'))
                try:
                    path, extra, spikes, movers = build_checked(i, room, f'{bt}.')
                except GenFail:
                    grid[:], reserved[:] = snap
                    continue
                corridors += cor
                break
            else:
                raise GenFail(f'room {i}: no valid layout in {BOX_TRIES} boxes for room {i + 1}')
        if room.exit == 'goal':
            goal = path[-1]
        waypoints.append([[l.r, l.c0, l.c1] for l in path[1:]])
        n_dis += len(extra)
        n_spikes += len(spikes)
        all_movers += movers
        est += _wait(movers) // 16             # one full wait for the movers, in tiles of est
        pts = [(path[0].c0 if room is first else room.entry[0], path[0].r)] + [(l.mid, l.r) for l in path[1:]]
        est += sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(pts, pts[1:])) + room.w // 2

    # ---- stage 3: emit ----------------------------------------------------------
    gem = (goal.mid, goal.r - 2)
    door = (goal.c0 if goal.mid - goal.c0 >= 2 else goal.c1, goal.r - 1) \
        if cfg.win_condition == 'exit_with_gem' else None
    est += corridors
    max_steps = max(1800, int(3 * est * TILE_SIZE / 1.5) // 100 * 100)
    max_steps = round(max_steps * cfg.clock)
    meta = {
        'generator': {'kind': REF_KIND, 'version': ROOMS_VERSION, 'seed': seed, 'attempt': attempt,
                      'config': cfg.to_dict()},
        'rooms': [{'box': [r.c0, r.r0, r.w, r.h], 'exit': r.exit,
                   'entry': [r.entry[0] * TILE_SIZE, (r.entry[1] + 1) * TILE_SIZE]} for r in rooms],
        'waypoints': waypoints,
        'stats': {'rooms': len(rooms), 'path_ledges': sum(map(len, waypoints)),
                  'distractors': n_dis, 'spikes': n_spikes,
                  'up': sum(r.exit == 'up' for r in rooms), 'right': sum(r.exit == 'right' for r in rooms)},
    }
    if cfg.min_w is not None:
        for m, r in zip(meta['rooms'], rooms):
            m['cell'] = [r.cx, r.cy, RW, RH]
        meta['dark'] = _dark(grid)
        meta['stats']['corridor_tiles'] = corridors
    if with_movers:
        meta['stats']['enemies'] = sum(m.kind == 'enemy' for m in all_movers)
        meta['stats']['lifts'] = sum(m.kind == 'lift' for m in all_movers)
    return _emit(grid, first.entry, gem, door, cfg.win_condition, max_steps, meta,
                 name=f'rooms-{seed}', movers=all_movers)


def _dark(grid) -> list[list[int]]:
    """Solid tiles with no open tile among their 8 neighbours (rock nobody can
    see from inside a room), as merged ``[x, y, w, h]`` rectangles in px."""
    R, C = len(grid), len(grid[0])

    def deep(r, c):
        return all(grid[rr][cc] == SOLID
                   for rr in range(max(r - 1, 0), min(r + 1, R - 1) + 1)
                   for cc in range(max(c - 1, 0), min(c + 1, C - 1) + 1))

    rects, open_ = [], {}                                    # (c0, c1) -> rect being grown down
    for r in range(R):
        runs, c = [], 0
        while c < C:
            if deep(r, c):
                c1 = c
                while c1 + 1 < C and deep(r, c1 + 1):
                    c1 += 1
                runs.append((c, c1))
                c = c1 + 1
            else:
                c += 1
        nxt = {}
        for run in runs:
            if run in open_:
                open_[run][3] += 1
                nxt[run] = open_.pop(run)
            else:
                nxt[run] = [run[0], r, run[1] - run[0] + 1, 1]
        rects += open_.values()
        open_ = nxt
    rects += open_.values()
    return sorted([c * TILE_SIZE, r * TILE_SIZE, w * TILE_SIZE, h * TILE_SIZE] for c, r, w, h in rects)


def _emit(grid, spawn, gem, door, win, max_steps, meta, name='rooms-check', movers=()) -> Level:
    rows = [''.join('.#^'[v] for v in row) for row in grid]

    def put(c, r, ch):
        rows[r] = rows[r][:c] + ch + rows[r][c + 1:]

    if door is not None:
        put(*door, 'D')
    put(*spawn, 'P')
    put(*gem, 'G')
    return Level.from_dict({'version': 3, 'name': name, 'tile_size': TILE_SIZE,
                            'win_condition': win, 'max_steps': max_steps,
                            'tiles': rows, 'metadata': meta,
                            **({'movers': tuple(movers)} if movers else {})})
