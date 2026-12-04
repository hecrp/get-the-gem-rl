"""Pure, stateless camera and rounding math (standard library only).

``Game.step()`` never consults this module. It lives in ``game/`` (not
``rendering/``) so a future partial symbolic observation can reuse the same
viewport computation without pygame or numpy.
"""
import math

from .constants import PLAYER_H, PLAYER_W, TILE_SIZE
from .entities import Rect


def round_half_up(value: float) -> int:
    """Round towards +infinity on ties; NOT Python's banker's ``round``."""
    return math.floor(value + 0.5)


def _axis(level_size: float, view_size: int, player_pos: float, half_extent: float) -> int:
    if level_size >= view_size:
        centre = player_pos + half_extent
        camera = round_half_up(centre - view_size / 2)
        return max(0, min(camera, int(level_size - view_size)))
    # World narrower than the window: centre it, filling the rest with VOID.
    return -((view_size - int(level_size)) // 2)


def compute_viewport(level_w: float, level_h: float,
                     player_x: float, player_y: float,
                     view_w: int = 240, view_h: int = 160) -> Rect:
    """Top-left (integer) world coordinates of the FOLLOW view window."""
    cam_x = _axis(level_w, view_w, player_x, PLAYER_W / 2)
    cam_y = _axis(level_h, view_h, player_y, PLAYER_H / 2)
    return Rect(cam_x, cam_y, view_w, view_h)

def room_viewport(level, player_x: float, player_y: float,
                  view_w: int = 240, view_h: int = 160) -> Rect | None:
    """For a room-chain level (``pcg.rooms``), the view fixed on the screen cell
    of the room the player is in: it jumps from one room to the next instead of
    following the player. The cell holding the player's centre, else the
    nearest one; the view is centred on it. ``None`` for any other level."""
    meta = getattr(level, 'metadata', None) or {}
    if (meta.get('generator') or {}).get('kind') != 'pcg_rooms':
        return None
    cx, cy = player_x + PLAYER_W / 2, player_y + PLAYER_H / 2
    best, best_d = None, math.inf
    for room in meta['rooms']:
        c0, r0, w, h = room.get('cell', room['box'])
        x0, y0, x1, y1 = c0 * TILE_SIZE, r0 * TILE_SIZE, (c0 + w) * TILE_SIZE, (r0 + h) * TILE_SIZE
        d = math.hypot(cx - min(max(cx, x0), x1), cy - min(max(cy, y0), y1))
        if d < best_d or (d == 0 and x0 <= cx < x1 and y0 <= cy < y1):
            best, best_d = (x0, y0, x1 - x0, y1 - y0), d
    x0, y0, w, h = best
    return Rect(x0 + (w - view_w) // 2, y0 + (h - view_h) // 2, view_w, view_h)


def viewport(level, player_x: float, player_y: float,
             view_w: int = 240, view_h: int = 160) -> Rect:
    """The FOLLOW view of ``level``: fixed on the current room of a room-chain
    level, else following the player (``compute_viewport``)."""
    room = room_viewport(level, player_x, player_y, view_w, view_h)
    if room is not None:
        return room
    return compute_viewport(level.width, level.height, player_x, player_y, view_w, view_h)
