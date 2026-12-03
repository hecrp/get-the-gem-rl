"""Procedural level generator, version 2: more varied maps from the same pipeline.

Version 1 (``pcg.generator``) is kept unchanged so that every v1 level keeps its
identity. Version 2 starts from a copy of it and adds knobs that v1 ties to
``difficulty`` or does not have, plus a *space* of configurations that draws a
different one for every seed:

* **Ledge widths** and **hazard density** as their own knobs.
* **Branches.** Dead-end chains of several ledges (v1 only has single
  distractor ledges), so wrong ways look like real routes.
* **Thick ledges.** Some ledges become blocks 2-4 tiles deep.
* **Elevated start.** Spawn and door may sit on a wide ledge in any room, not
  only on the floor, so the gem can lie below, beside or above the start.
* **Door on the route.** The door may sit on a ledge partway along the route
  instead of next to the spawn: spawn -> gem -> door.
* ``VariedSpace``: per-seed draws of size, difficulty and all the knobs above.

Reachability is reasoned exactly as in v1 (measured jump table, reversible
moves, reserved jump corridors); every addition goes through the same
placement checks. ``GenConfigV2(verify=True)`` re-checks a level with the
guided solver, as in v1.

The pipeline:

    1 layout (room tree + anchors) -> 2 critical path (reversible ledges)
    -> 3 door -> 4 floor + hazards -> 5 distractors + branches -> 6 thick ledges
    -> 7 emit a tiles-v3 ``game.Level``
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from game import Level
from game.constants import TILE_SIZE
from game.physics import PhysicsConfig

from .jump_table import JumpTable, build_jump_table
from .rng import substream

GENERATOR_VERSION = 2
REF_KIND = 'pcg_v2'

EMPTY, SOLID, SPIKE = 0, 1, 2

ROOM_C, ROOM_R = 30, 20          # one-screen rooms
START_W = 14                     # width of an elevated start ledge (door + spawn)


class GenFail(Exception):
    """Internal: a single attempt could not build a valid level."""


class GenerationError(Exception):
    """Public: no valid level after ``max_attempts``, or verification failed."""


@dataclass(frozen=True, slots=True)
class GenConfigV2:
    cols: int = 60                 # multiple of 30
    rows: int = 40                 # multiple of 20
    difficulty: float = 0.5        # 0..1: jump precision and gem distance
    floor_pits: bool = True
    ledge_spikes: bool = True
    distractors: bool = True
    win_condition: str = "exit_with_gem"   # or "gem": no door, no return trip
    max_attempts: int = 20
    verify: bool = False           # force guided-solver verification (offline)
    # -- v2 knobs (None = as in v1, derived from difficulty) --------------
    ledge_w: tuple[int, int] | None = None    # min, max ledge width in tiles
    hazards: float | None = None   # 0..1 hazard density
    branches: float = 0.0          # dead-end branches per path ledge
    branch_len: tuple[int, int] = (2, 5)
    thick: float = 0.0             # probability that a ledge becomes a block
    start: str = "floor"           # "floor" or "ledge" (any room)
    door: str = "spawn"            # "spawn" or "route" (partway to the gem)
    floor_return: bool = False     # ledge start: a way back up from the floor of the world

    def __post_init__(self):
        if self.cols % ROOM_C or self.cols < ROOM_C:
            raise ValueError('cols: must be a positive multiple of 30')
        if self.rows % ROOM_R or self.rows < ROOM_R:
            raise ValueError('rows: must be a positive multiple of 20')
        if not 0.0 <= self.difficulty <= 1.0:
            raise ValueError('difficulty: must be within [0, 1]')
        if self.win_condition not in ('exit_with_gem', 'gem'):
            raise ValueError('win_condition: expected "exit_with_gem" or "gem"')
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError('max_attempts: expected a positive integer')
        if self.ledge_w is not None:
            object.__setattr__(self, 'ledge_w', tuple(self.ledge_w))
            lo, hi = self.ledge_w
            if not 3 <= lo <= hi <= 12:
                raise ValueError('ledge_w: expected 3 <= min <= max <= 12')
        if self.hazards is not None and not 0.0 <= self.hazards <= 1.0:
            raise ValueError('hazards: must be within [0, 1]')
        if not 0.0 <= self.branches <= 1.0:
            raise ValueError('branches: must be within [0, 1]')
        object.__setattr__(self, 'branch_len', tuple(self.branch_len))
        if not 1 <= self.branch_len[0] <= self.branch_len[1] <= 10:
            raise ValueError('branch_len: expected 1 <= min <= max <= 10')
        if not 0.0 <= self.thick <= 1.0:
            raise ValueError('thick: must be within [0, 1]')
        if self.start not in ('floor', 'ledge'):
            raise ValueError('start: expected "floor" or "ledge"')
        if self.door not in ('spawn', 'route'):
            raise ValueError('door: expected "spawn" or "route"')

    def to_dict(self) -> dict:
        out = {k: v for k, v in asdict(self).items() if k != 'verify'}
        if not out['floor_return']:
            del out['floor_return']          # levels made before the knob keep their identity
        for k in ('ledge_w', 'branch_len'):
            if out[k] is not None:
                out[k] = list(out[k])
        return out

    def generate(self, seed: int) -> Level:
        return generate_level_v2(seed, self)

    def ref(self, seed: int, preset: str | None = None) -> dict:
        return {'kind': REF_KIND, 'preset': preset, 'seed': seed,
                'config': {'type': 'config', **self.to_dict()},
                'generator_version': GENERATOR_VERSION}


def _q(rng, lo: float, hi: float, step: float = 0.05) -> float:
    """A uniform draw on a grid of ``step``, so drawn configs print cleanly."""
    n = round((hi - lo) / step)
    return round(lo + step * rng.rint(0, n), 4)


@dataclass(frozen=True, slots=True)
class VariedSpace:
    """A distribution over ``GenConfigV2``: every seed draws its own config
    (from its own substream, so the draw never shifts the level's stages)."""
    sizes: tuple[tuple[int, int], ...] = ((120, 80),)
    difficulty: tuple[float, float] = (0.3, 0.9)
    hazards: tuple[float, float] = (0.1, 0.9)
    branches: tuple[float, float] = (0.0, 0.25)
    thick: tuple[float, float] = (0.0, 0.5)
    ledge_w: tuple[tuple[int, int], ...] = ((3, 5), (3, 8), (4, 8), (5, 10))
    start_ledge: float = 0.35      # probability of an elevated start
    door_route: float = 0.3        # probability of a door on the route
    floor_return: bool = False     # see GenConfigV2.floor_return
    win_condition: str = "exit_with_gem"
    max_attempts: int = 8          # per drawn config
    max_redraws: int = 6           # configs tried before giving up on a seed
    name: str = 'varied'

    def __post_init__(self):
        object.__setattr__(self, 'sizes', tuple(tuple(s) for s in self.sizes))
        object.__setattr__(self, 'ledge_w', tuple(tuple(w) for w in self.ledge_w))
        for k in ('difficulty', 'hazards', 'branches', 'thick'):
            object.__setattr__(self, k, tuple(getattr(self, k)))
        if not self.sizes or not self.ledge_w:
            raise ValueError('sizes and ledge_w: expected at least one choice')
        for cols, rows in self.sizes:
            GenConfigV2(cols=cols, rows=rows)          # validates the size

    def draw(self, seed: int, redraw: int = 0) -> GenConfigV2:
        rng = substream(seed, redraw, "config")
        cols, rows = rng.choice(self.sizes)
        return GenConfigV2(
            cols=cols, rows=rows, difficulty=_q(rng, *self.difficulty),
            hazards=_q(rng, *self.hazards), branches=_q(rng, *self.branches, step=0.01),
            thick=_q(rng, *self.thick), ledge_w=rng.choice(self.ledge_w),
            start='ledge' if rng.chance(self.start_ledge) else 'floor',
            door='route' if (self.win_condition == 'exit_with_gem'
                             and rng.chance(self.door_route)) else 'spawn',
            win_condition=self.win_condition, max_attempts=self.max_attempts,
            floor_return=self.floor_return)

    def to_dict(self) -> dict:
        out = asdict(self)
        if not out['floor_return']:
            del out['floor_return']
        out['sizes'] = [list(s) for s in self.sizes]
        out['ledge_w'] = [list(w) for w in self.ledge_w]
        for k in ('difficulty', 'hazards', 'branches', 'thick'):
            out[k] = list(out[k])
        return out

    def generate(self, seed: int) -> Level:
        """Some draws are hard to lay out (wide ledges in a cramped start
        room); a seed then deterministically draws again, recording which
        draw it kept in ``metadata.generator.redraw``."""
        for redraw in range(self.max_redraws):
            try:
                return generate_level_v2(seed, self.draw(seed, redraw), space=self.to_dict(),
                                         redraw=redraw)
            except GenerationError:
                continue
        raise GenerationError(f'seed {seed}: no valid level in {self.max_redraws} draws')

    def variant(self, seed: int, **override) -> Level:
        """The level of ``seed`` with some knobs of its drawn config replaced
        (for example ``branches=0.0`` or ``start='floor'``). The draw is the one
        ``generate`` keeps, so everything not overridden (size, difficulty, the
        other knobs, the stage substreams) is the same as in the plain level.
        Raises ``GenerationError`` when the changed config cannot be laid out."""
        from dataclasses import replace
        for redraw in range(self.max_redraws):
            config = self.draw(seed, redraw)
            try:
                generate_level_v2(seed, config, space=self.to_dict(), redraw=redraw)
            except GenerationError:
                continue
            return generate_level_v2(seed, replace(config, **override), space=self.to_dict(),
                                     redraw=redraw)
        raise GenerationError(f'seed {seed}: no valid level in {self.max_redraws} draws')

    def ref(self, seed: int, preset: str | None = None) -> dict:
        return {'kind': REF_KIND, 'preset': preset, 'seed': seed,
                'config': {'type': 'space', **self.to_dict()},
                'generator_version': GENERATOR_VERSION}


def config_from_dict(data: dict):
    """Inverse of ``to_dict`` / the ``config`` of a ``pcg_v2`` ref."""
    data = dict(data)
    kind = data.pop('type', 'config')
    return VariedSpace(**data) if kind == 'space' else GenConfigV2(**data)


def resolve_ref_v2(ref: dict) -> Level:
    """The level a ``{"kind": "pcg_v2", ...}`` ref names."""
    if ref.get('kind') != REF_KIND or ref.get('generator_version') != GENERATOR_VERSION:
        raise ValueError(f'not a generator v{GENERATOR_VERSION} ref: {ref!r}')
    return config_from_dict(ref['config']).generate(ref['seed'])


@dataclass
class Ledge:
    r: int
    c0: int
    c1: int

    @property
    def mid(self) -> int:
        return (self.c0 + self.c1) // 2


def generate_level_v2(seed: int, config: GenConfigV2 = GenConfigV2(),
                      physics: PhysicsConfig | None = None, *, space: dict | None = None,
                      redraw: int = 0) -> Level:
    table = build_jump_table(physics)
    for attempt in range(config.max_attempts):
        try:
            level = _generate_once(seed, attempt, config, table, space, redraw)
            break
        except GenFail:
            continue
    else:
        raise GenerationError(
            f'seed {seed}: no valid level after {config.max_attempts} attempts')
    if config.verify:
        from tools.solve_level import solve
        sequence, _ = solve(level, k=3)
        if sequence is None:
            raise GenerationError(f'seed {seed}: verification failed (unsolvable)')
    return level


def _generate_once(seed: int, attempt: int, cfg: GenConfigV2, table: JumpTable,
                   space: dict | None, redraw: int = 0) -> Level:
    C, R, D = cfg.cols, cfg.rows, cfg.difficulty
    HZ = D if cfg.hazards is None else cfg.hazards
    window = table.window
    grid = [bytearray(C) for _ in range(R)]
    reserved = [bytearray(C) for _ in range(R)]
    FLOOR = R - 2
    for c in range(C):
        grid[FLOOR][c] = grid[FLOOR + 1][c] = SOLID

    # ---- stage 1: macro-path over the room grid (Spelunky-style) ----------
    rng = substream(seed, attempt, "layout")
    RC, RR = max(C // ROOM_C, 1), max(R // ROOM_R, 1)
    start_row = rng.below(RR) if cfg.start == 'ledge' else RR - 1
    start_room = (rng.below(RC), start_row)
    order, stack, seen, parent = [], [start_room], {start_room}, {start_room: None}
    while stack:                                           # random DFS => spanning tree
        cur = stack[-1]
        nb = [(cur[0] + dx, cur[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, -1), (0, 1))]
        nb = [n for n in nb if 0 <= n[0] < RC and 0 <= n[1] < RR and n not in seen]
        if not nb:
            stack.pop()
            continue
        n = rng.choice(nb)
        seen.add(n)
        parent[n] = cur
        stack.append(n)
        order.append(n)

    def depth(n):
        k = 0
        while parent[n] is not None:
            n = parent[n]
            k += 1
        return k

    rooms = [start_room] + order
    want = max(depth(n) for n in rooms) * (0.5 + 0.5 * D)   # harder => gem farther
    gem_room = min(rooms, key=lambda n: (abs(depth(n) - want), n))
    chain = []
    n = gem_room
    while n is not None:
        chain.append(n)
        n = parent[n]
    chain.reverse()
    anchors = []
    for i, (rx, ry) in enumerate(chain):
        c = rx * ROOM_C + rng.rint(6, ROOM_C - 7)
        lo, hi = max(ry * ROOM_R + 5, 6), min(ry * ROOM_R + ROOM_R - 5, FLOOR - 5)
        anchors.append((c, rng.rint(lo, hi) if i else rng.rint(max(lo, hi - 6), hi)))
    if len(chain) == 1:
        anchors.append((rng.rint(6, C - 7), rng.rint(6, max(7, FLOOR - 12))))

    # ---- stage 2: critical path of reversible ledges ----------------------
    rng = substream(seed, attempt, "path")
    wmin = round(12 - 9 * D)                               # min take-off window required
    moves = [(g, d) for (g, d), w in window.items()
             if abs(d) <= 4 and w >= wmin and window.get((g, -d), 0) >= wmin]
    w_lo, w_hi = cfg.ledge_w or ((3 if D > 0.6 else 4), (8 if D < 0.7 else 6))
    floor_keep: set[int] = set()
    if cfg.start == 'floor':
        door_c = min(max(start_room[0] * ROOM_C + rng.rint(2, ROOM_C - 8), 1), C - 8)
        spawn_c = door_c + 3
        floor_keep.update(range(door_c - 2, spawn_c + 6))
        path = [Ledge(FLOOR, max(door_c - 2, 0), min(spawn_c + 8, C - 1))]
    else:
        ac, ar = anchors[0]
        s0 = min(max(ac - START_W // 2, 1), C - START_W - 1)
        start = Ledge(ar, s0, s0 + START_W - 1)
        door_c, spawn_c = s0 + 2, s0 + 5
        for c in range(start.c0, start.c1 + 1):
            grid[start.r][c] = SOLID
        path = [start]

    def free(r0, r1, c0, c1, ignore=()):
        for r in range(max(r0, 0), min(r1, R - 1) + 1):
            row = grid[r]
            for c in range(max(c0, 0), min(c1, C - 1) + 1):
                if row[c] and not any(l.r == r and l.c0 <= c <= l.c1 for l in ignore):
                    return False
        return True

    def unreserved(r, c0, c1):
        return not any(reserved[r][c] for c in range(c0, c1 + 1))

    def reserve(r0, r1, c0, c1, journal=None):
        for r in range(max(r0, 0), min(r1, R - 1) + 1):
            row = reserved[r]
            for c in range(max(c0, 0), min(c1, C - 1) + 1):
                if not row[c]:
                    row[c] = 1
                    if journal is not None:
                        journal.append((r, c))

    if cfg.start == 'ledge':                               # keep the start area clear
        s = path[0]
        reserve(s.r - 4, s.r - 1, s.c0, s.c1)

    def try_place(a: Ledge, sign, g, d, w):
        """Place a ledge reachable from ``a``; return (ledge, journal) or None."""
        rb = a.r - d
        if sign > 0:
            b0 = a.c1 + 1 + g
            b1 = b0 + w - 1
        else:
            b1 = a.c0 - 1 - g
            b0 = b1 - w + 1
        if b0 < 1 or b1 > C - 2 or rb < 5 or rb > FLOOR - 3:
            return None
        b = Ledge(rb, b0, b1)
        lo = a if a.r >= rb else b                             # lower ledge (larger row)
        need_hi = 3 if (a.r != rb and table.walkoff.get((g, -abs(d)), False)) else 7
        if sign > 0:
            za, zb = (a.c1 - 3, b0 + 1), (a.c1 - 1, min(b0 + 3, b1))
        else:
            za, zb = (b1 - 1, a.c0 + 3), (max(b1 - 3, b0), a.c0 + 1)
        zones = [(a.r, za[0], za[1], 7 if a is lo else need_hi),
                 (rb, zb[0], zb[1], 7 if b is lo else need_hi)]
        if not unreserved(rb, b0, b1):
            return None
        if not free(rb - 3, rb + 1, b0 - 1, b1 + 1, ignore=(a,)):
            return None                                        # air around the new ledge
        for zr, z0, z1, h_ in zones:
            if not free(zr - h_, zr - 1, z0, z1, ignore=(a, b)):
                return None                                    # jump corridor
        journal = []
        for c in range(b0, b1 + 1):
            grid[rb][c] = SOLID
        for zr, z0, z1, h_ in zones:
            reserve(zr - h_, zr - 1, z0, z1, journal)
        reserve(rb - 3, rb - 1, b0, b1, journal)
        return b, journal

    def undo(b: Ledge, journal):
        for c in range(b.c0, b.c1 + 1):
            grid[b.r][c] = EMPTY
        for r, c in journal:
            reserved[r][c] = 0

    def candidates(cur: Ledge, anchor):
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

    budget, pops = 100 + 60 * len(anchors), 0
    frames = [[path[0], None, None, 0]]
    while True:
        cur, _, cands, ai = frames[-1]
        if len(frames) > 1 and max(abs(cur.mid - anchors[ai][0]), abs(cur.r - anchors[ai][1])) <= 5:
            ai += 1
            frames[-1][3] = ai
            frames[-1][2] = None
            cands = None
            if ai == len(anchors):
                break
        if cands is None:
            cands = frames[-1][2] = candidates(cur, anchors[ai])
        if not cands:
            if len(frames) == 1:
                raise GenFail("camino bloqueado")
            pops += 1                                          # backjumping
            for _ in range(min(1 + pops // 6, len(frames) - 1)):
                b_, journal, _, _ = frames.pop()
                undo(b_, journal)
            continue
        budget -= 1
        if budget < 0:
            raise GenFail("presupuesto de colocaciones agotado")
        b, journal = try_place(cur, *cands.pop(0))
        frames.append([b, journal, None, ai])
    path = [f[0] for f in frames]
    if cfg.start == 'floor':
        for f in frames[1:2]:
            lo_c, hi_c = min(path[0].c0, f[0].c0), max(path[0].c1, f[0].c1)
            floor_keep.update(range(lo_c - 1, hi_c + 2))
    goal = path[-1]
    gem_tile = (goal.mid, goal.r - 2)

    # ---- stage 2b: a way back up from the floor (ledge start) --------------
    # With a ledge start the floor of the world is off the route, and the
    # lowest ledges over it may be out of jump reach: a player who drops to the
    # floor would be alive and stuck. A chain of reversible ledges is grown
    # down from a path ledge until one sits within a jump of the floor; the
    # take-off strip beside it is kept clear and free of pits and spikes.
    floor_return: list[Ledge] = []
    if cfg.floor_return and cfg.start == 'ledge':
        rng = substream(seed, attempt, "floor_return")

        def floor_link(l):
            for side in rng.choice(([1, -1], [-1, 1])):
                c0, c1 = (l.c1 + 1, l.c1 + 4) if side > 0 else (l.c0 - 4, l.c0 - 1)
                if c0 < 1 or c1 > C - 2 or not free(FLOOR - 7, FLOOR - 1, c0, c1):
                    continue
                if any(not unreserved(r, c0, c1) for r in range(FLOOR - 7, FLOOR)):
                    continue
                reserve(FLOOR - 7, FLOOR - 1, c0, c1)
                floor_keep.update(range(min(c0, l.c0) - 2, max(c1, l.c1) + 3))
                return True
            return False

        linked = False
        for top in sorted(path, key=lambda l: -l.r):
            if top.r >= FLOOR - 4 and floor_link(top):
                linked = True
                break
            chain_f, tries = [[top, None, None]], 300
            while tries > 0:
                cur, _, cands = chain_f[-1]
                if len(chain_f) > 1 and cur.r >= FLOOR - 4:
                    if floor_link(cur):
                        linked = True
                        break
                    cands = chain_f[-1][2] = []
                if cands is None:
                    cands = chain_f[-1][2] = candidates(cur, (cur.mid, FLOOR - 3))
                if not cands:
                    if len(chain_f) == 1:
                        break
                    b_, journal, _ = chain_f.pop()
                    undo(b_, journal)
                    continue
                tries -= 1
                res = try_place(cur, *cands.pop(0))
                if res:
                    chain_f.append([res[0], res[1], None])
            if linked:
                floor_return = [f[0] for f in chain_f[1:]]
                break
            while len(chain_f) > 1:
                b_, journal, _ = chain_f.pop()
                undo(b_, journal)
        if not linked:
            raise GenFail("no way back from the floor")

    # ---- stage 3: door ----------------------------------------------------
    rng = substream(seed, attempt, "door")
    door_at, door_tile = 0, (door_c, path[0].r - 1)
    if cfg.win_condition == 'exit_with_gem' and cfg.door == 'route' and len(path) > 5:
        lo_i, hi_i = max(1, len(path) // 5), max(2, (3 * len(path)) // 5)
        options = [i for i in range(lo_i, hi_i + 1)
                   if path[i].c1 - path[i].c0 + 1 >= 4 and i < len(path) - 1]
        if options:
            door_at = rng.choice(options)
            l = path[door_at]
            door_tile = (l.mid, l.r - 1)
            reserve(l.r - 4, l.r - 1, l.c0, l.c1)              # no spikes or ledges on it

    # ---- stage 4: hazards (never break reversibility) ---------------------
    rng = substream(seed, attempt, "hazards")
    if cfg.ledge_spikes and HZ > 0.2:
        for i, l in enumerate(path[1:-1], 1):
            if i == door_at:
                continue
            if l.c1 - l.c0 + 1 >= 7 and rng.chance(0.25 + 0.5 * HZ) and free(l.r - 8, l.r - 1, l.c0, l.c1):
                n = 1 if HZ < 0.6 else rng.rint(1, 2)
                c = l.mid - n // 2
                for k in range(n):
                    grid[l.r - 1][c + k] = SPIKE
                reserve(l.r - 8, l.r - 1, l.c0, l.c1)
    if cfg.floor_pits and HZ > 0.1:
        n_feat = int((C / ROOM_C) * (1 + 3 * HZ))
        c = 3
        while c < C - 8 and n_feat > 0:
            c += rng.rint(8, 16)
            wdt = rng.rint(2, 2 + int(2 * HZ))
            span = range(c - 5, c + wdt + 5)
            if c + wdt >= C - 3 or any(k in floor_keep for k in span):
                continue
            if not free(FLOOR - 8, FLOOR - 1, c - 4, c + wdt + 3):
                continue
            if rng.chance(0.5):
                for k in range(c, c + wdt):
                    grid[FLOOR][k] = grid[FLOOR + 1][k] = EMPTY
            else:
                for k in range(c, c + min(wdt, 3)):
                    grid[FLOOR - 1][k] = SPIKE
            reserve(FLOOR - 8, FLOOR - 1, c - 4, c + wdt + 3)
            n_feat -= 1

    # ---- stage 5: distractor ledges and branches (reachable dead ends) -----
    rng = substream(seed, attempt, "decor")
    n_dis = 0
    extra: list[Ledge] = []
    if cfg.distractors:
        for _ in range(int(len(path) * (0.3 + 0.7 * D))):
            a = rng.choice(path[1:]) if len(path) > 1 else path[0]
            g, d = rng.choice(moves)
            res = try_place(a, rng.choice([-1, 1]), g, d, rng.rint(3, 6))
            if res:
                n_dis += 1
                extra.append(res[0])
    rng = substream(seed, attempt, "branches")
    branches: list[list[Ledge]] = []
    for _ in range(int(round(len(path) * cfg.branches))):
        a = rng.choice(path[1:-1]) if len(path) > 2 else path[0]
        want_len = rng.rint(*cfg.branch_len)
        sign = rng.choice([-1, 1])
        branch = []
        for _ in range(want_len):
            placed = None
            for _ in range(8):
                g, d = rng.choice(moves)
                s = sign if rng.chance(0.75) else -sign
                placed = try_place(a, s, g, d, rng.rint(w_lo, w_hi))
                if placed:
                    break
            if not placed:
                break
            a = placed[0]
            branch.append(a)
        if branch:
            branches.append(branch)
            extra.extend(branch)

    # ---- stage 6: thick ledges (blocks below the walking surface) ----------
    rng = substream(seed, attempt, "thick")
    n_thick = 0
    if cfg.thick > 0:
        protected = {id(path[0]), id(path[door_at])}
        for l in path[1:] + extra:
            if id(l) in protected or not rng.chance(cfg.thick):
                continue
            t = rng.rint(2, 4)
            r0, r1 = l.r + 1, l.r + t - 1
            if r1 > FLOOR - 3:
                continue
            if not free(r0, r1 + 1, l.c0 - 1, l.c1 + 1):
                continue
            if any(not unreserved(r, l.c0 - 1, l.c1 + 1) for r in range(r0, r1 + 2)):
                continue
            for r in range(r0, r1 + 1):
                for c in range(l.c0, l.c1 + 1):
                    grid[r][c] = SOLID
            n_thick += 1

    # ---- stage 7: emit tiles + metadata -----------------------------------
    rows = ["".join(".#^"[v] for v in row) for row in grid]

    def put(r, c, ch):
        rows[r] = rows[r][:c] + ch + rows[r][c + 1:]

    if cfg.win_condition == 'exit_with_gem':
        put(door_tile[1], door_tile[0], "D")
    put(path[0].r - 1, spawn_c, "P")
    put(gem_tile[1], gem_tile[0], "G")

    windows = [min(window[(max(b.c0 - a.c1, a.c0 - b.c1) - 1, a.r - b.r)],
                   window[(max(b.c0 - a.c1, a.c0 - b.c1) - 1, b.r - a.r)])
               for a, b in zip(path, path[1:])]
    pts = [(path[0].mid, path[0].r)] + [(l.mid, l.r) for l in path[1:]]
    seg = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(pts, pts[1:])]
    route = sum(seg)
    back = sum(seg[door_at:]) if cfg.win_condition == 'exit_with_gem' else 0
    est = (route + back) * TILE_SIZE / 1.5                 # move_speed
    max_steps = max(1800, int(3 * est) // 100 * 100)

    generator = {'version': GENERATOR_VERSION, 'seed': seed, 'attempt': attempt,
                 'config': cfg.to_dict()}
    if space is not None:
        generator['space'] = space
        generator['redraw'] = redraw
    data = {
        'version': 3,
        'name': f'gen-v{GENERATOR_VERSION}-{seed}',
        'tile_size': TILE_SIZE,
        'win_condition': cfg.win_condition,
        'max_steps': max_steps,
        'tiles': rows,
        'metadata': {
            'generator': generator,
            'waypoints': [[l.r, l.c0, l.c1] for l in path[1:]],
            'branches': [[[l.r, l.c0, l.c1] for l in b] for b in branches],
            'door_waypoint': door_at,
            **({'floor_return': [[l.r, l.c0, l.c1] for l in floor_return]} if cfg.floor_return else {}),
            'rooms': {'grid': [RC, RR], 'path': [list(n) for n in chain],
                      'tree': [[list(n), list(p)] for n, p in parent.items() if p is not None]},
            'stats': {'path_ledges': len(path) - 1, 'distractors': n_dis,
                      'branches': len(branches), 'branch_ledges': sum(map(len, branches)),
                      'thick_ledges': n_thick,
                      'min_window': min(windows), 'mean_window': round(sum(windows) / len(windows), 1),
                      'rooms_on_path': len(chain)},
        },
    }
    return Level.from_dict(data)
