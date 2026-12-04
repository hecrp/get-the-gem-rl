"""Immutable static geometry; coordinates are top-left corners."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Rect:
    x: float
    y: float
    w: float
    h: float


class Platform(Rect):
    __slots__ = ()


class Hazard(Rect):
    __slots__ = ()


class Gem(Rect):
    __slots__ = ()


class Exit(Rect):
    __slots__ = ()


MOVER_KINDS = ('enemy', 'lift')


@dataclass(frozen=True, slots=True)
class Mover:
    """A box moving back and forth along an axis-aligned segment, as a pure
    function of the step number (no state of its own, so snapshots, replays
    and level hashes need nothing new).

    ``kind``: ``'enemy'`` (touching it kills, like a moving spike) or
    ``'lift'`` (a one-way platform: it carries a player standing on it and
    is passed through from below or the side). ``(x0, y0)`` and ``(x1, y1)``
    are the top-left ends of the path, ``speed`` in px per step, ``phase`` a
    distance in px already travelled at step 0. Speeds and ends that are
    multiples of 1/4 px keep every position exact in floating point."""
    kind: str
    x0: float
    y0: float
    x1: float
    y1: float
    w: float
    h: float
    speed: float
    phase: float = 0.0

    def at(self, t: int) -> tuple[float, float]:
        """Top-left corner after ``t`` steps (ping-pong between the ends)."""
        length = abs(self.x1 - self.x0) + abs(self.y1 - self.y0)
        if length == 0:
            return self.x0, self.y0
        s = (self.phase + t * self.speed) % (2 * length)
        d = s if s <= length else 2 * length - s
        if self.x1 != self.x0:
            return self.x0 + (d if self.x1 > self.x0 else -d), self.y0
        return self.x0, self.y0 + (d if self.y1 > self.y0 else -d)

    def period(self) -> int | None:
        """Steps per round trip, or None for a still mover or an inexact one."""
        length = abs(self.x1 - self.x0) + abs(self.y1 - self.y0)
        if length == 0:
            return None
        steps = 2 * length / self.speed
        return int(steps) if steps == int(steps) else None
