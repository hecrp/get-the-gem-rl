"""Rules of play that sit on top of the engine (standard library only).

``Game`` knows nothing of lives or rooms. These helpers are the rules of the
room-chain game, shared by training (``rl.env``), replays (``game.replay``) and
the race against the network (``dashboard.race``), so all three play the same
game.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .constants import TILE_SIZE
from .game import Game
from .level import Level


def restart_keep_clock(game: Game) -> None:
    """The restart rule: put a dead player back at the level's spawn, alive and
    at rest, with the gem back in place and the exit closed. Only the clock
    (``step_count``, which also drives the movers) and the RNG keep running.

    ``game.player`` is a new object afterwards."""
    snapshot = game.save_state()
    game.reset()
    game.load_state(replace(game.save_state(), step_count=snapshot.step_count,
                            rng_state=snapshot.rng_state))


def room_of(level: Level, x: float, y: float) -> int | None:
    """Index of the room (``metadata["rooms"]`` of a ``pcg.rooms`` level) that
    contains the point ``(x, y)`` in px, else the nearest one; None if the
    level has no rooms."""
    meta = level._metadata
    if (meta.get('generator') or {}).get('kind') != 'pcg_rooms':
        return None                     # v2 levels have an unrelated "rooms" entry
    rooms = meta['rooms']
    for i, room in enumerate(rooms):            # the usual case, on every frame
        c0, r0, w, h = room['box']
        if c0 * TILE_SIZE <= x < (c0 + w) * TILE_SIZE and r0 * TILE_SIZE <= y < (r0 + h) * TILE_SIZE:
            return i
    best, best_d = 0, math.inf
    for i, room in enumerate(rooms):
        c0, r0, w, h = room['box']
        x0, y0, x1, y1 = c0 * TILE_SIZE, r0 * TILE_SIZE, (c0 + w) * TILE_SIZE, (r0 + h) * TILE_SIZE
        d = math.hypot(x - min(max(x, x0), x1), y - min(max(y, y0), y1))
        if d < best_d:
            best, best_d = i, d
    return best


class RoomTimes:
    """The engine step of the first entry into each room, one frame at a time.

    ``frames[i]`` is that step for room ``i`` (``None`` while not entered; the
    list is empty for a level without rooms). A dead player enters nothing.
    Call ``observe`` after every engine step; ``room`` is the room the player
    is in now.
    """

    def __init__(self, game: Game):
        rooms = (game.level._metadata['rooms']
                 if room_of(game.level, 0, 0) is not None else ())
        self.frames: list[int | None] = [None] * len(rooms)
        self.room: int | None = None
        self.observe(game)

    def observe(self, game: Game) -> int | None:
        """The index of a room entered for the first time at this step, else None."""
        if not self.frames:
            return None
        p = game.player
        if not p.alive:
            return None
        self.room = room_of(game.level, p.x + p.w / 2, p.y + p.h / 2)
        if self.frames[self.room] is not None:
            return None
        self.frames[self.room] = game.step_count
        return self.room

    @property
    def reached(self) -> int:
        """The furthest room entered, counted from 1 (0 without rooms)."""
        return max((i + 1 for i, f in enumerate(self.frames) if f is not None), default=0)
