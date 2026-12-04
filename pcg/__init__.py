"""Procedural level generator.

``generate_level(seed, config)`` deterministically produces a winnable
``game.Level``. ``LevelDistribution`` exposes Procgen-style level sets for
train/test splits by seed range.
"""
from __future__ import annotations

import json
from collections import OrderedDict

from game import Level

from .generator import (
    GENERATOR_VERSION,
    GenConfig,
    GenFail,
    GenerationError,
    Ledge,
    _config_dict,
    generate_level,
    level_to_dict,
)
from .generator_v2 import GenConfigV2, VariedSpace, generate_level_v2, resolve_ref_v2
from .jump_table import JumpTable, build_jump_table
from .rooms import RoomsConfig, RoomsSpace, resolve_ref_rooms
from .metrics import LevelMetrics, metrics

__all__ = [
    'generate_level', 'GenConfig', 'GenFail', 'GenerationError',
    'GENERATOR_VERSION', 'LevelDistribution', 'LevelPack', 'PRESETS',
    'JumpTable', 'build_jump_table', 'LevelMetrics', 'metrics', 'level_to_dict',
    'pcg_ref', 'preset_name', 'GenConfigV2', 'VariedSpace', 'generate_level_v2',
    'resolve_ref_v2', 'V2_SIZES', 'PRESETS_V2', 'ALL_PRESETS', 'RoomsConfig', 'RoomsSpace',
    'resolve_ref_rooms', 'PRESETS_ROOMS',
]

PRESETS: dict[str, GenConfig] = {
    'tiny': GenConfig(cols=30, rows=20, difficulty=0.2),
    'small': GenConfig(cols=60, rows=40),
    'wide': GenConfig(cols=90, rows=20),
    'tall': GenConfig(cols=30, rows=60),
    'large': GenConfig(cols=120, rows=80),
    'huge': GenConfig(cols=240, rows=160, difficulty=0.7),
}

# Generator v2 (``pcg.generator_v2``): every seed draws its own size (for
# ``v2_mixed``), difficulty, hazard density, ledge widths, branches, thick
# ledges, start and door placement. They live in their own dict so code that
# walks ``PRESETS`` keeps seeing only v1 configs; ``ALL_PRESETS`` has both.
V2_SIZES = ((120, 80), (150, 100), (180, 120), (210, 140), (240, 160),
            (240, 80), (180, 80), (90, 160), (120, 160))
PRESETS_V2 = {
    'v2_large': VariedSpace(sizes=((120, 80),), name='v2_large'),
    'v2_huge': VariedSpace(sizes=((240, 160),), name='v2_huge'),
    'v2_mixed': VariedSpace(sizes=V2_SIZES, name='v2_mixed'),
    # Smaller fixed sizes, for the size ladder of rl.ladder: one screen (30x20 tiles,
    # 240x160 px), 2x2 and 3x3 screens.
    'v2_30x20': VariedSpace(sizes=((30, 20),), name='v2_30x20'),
    'v2_60x40': VariedSpace(sizes=((60, 40),), name='v2_60x40'),
    'v2_90x60': VariedSpace(sizes=((90, 60),), name='v2_90x60'),
    # The base rung of rl.ladder as a training distribution: v2_huge without
    # branches, hazards or thick ledges, floor start and door at the spawn.
    'v2_huge_easy': VariedSpace(sizes=((240, 160),), hazards=(0.0, 0.0), branches=(0.0, 0.0),
                                thick=(0.0, 0.0), start_ledge=0.0, door_route=0.0,
                                name='v2_huge_easy'),
}
# Room chains (``pcg.rooms``): enclosed screen-sized rooms in a line going
# right or up, one way in and one way out each, the gem in the last one.
PRESETS_ROOMS = {
    'rooms_1': RoomsConfig(rooms=1, name='rooms_1'),
    'rooms_4': RoomsConfig(rooms=4, name='rooms_4'),
    'rooms_8': RoomsConfig(rooms=8, name='rooms_8'),
    'rooms_12': RoomsConfig(rooms=12, name='rooms_12'),
    'rooms_15': RoomsConfig(rooms=15, name='rooms_15'),
    'rooms_8_hard': RoomsConfig(rooms=8, difficulty=0.8, hazards=0.7, name='rooms_8_hard'),
    'rooms_8_max': RoomsConfig(rooms=8, difficulty=1.0, hazards=1.0, name='rooms_8_max'),
    'rooms_15_max': RoomsConfig(rooms=15, difficulty=1.0, hazards=1.0, name='rooms_15_max'),
    # Training: 1 to 8 rooms per seed, twice the estimated clock.
    'rooms_train': RoomsSpace(rooms=(1, 8), clock=2.0, name='rooms_train'),
    # Rooms of varying size: each box 18-30 x 12-20 tiles inside its screen cell,
    # the rest of the cell dark rock, corridors between doorways.
    'rooms_var_4': RoomsConfig(rooms=4, min_w=18, min_h=12, name='rooms_var_4'),
    'rooms_var_8': RoomsConfig(rooms=8, min_w=18, min_h=12, name='rooms_var_8'),
    'rooms_var_8_hard': RoomsConfig(rooms=8, difficulty=0.8, hazards=0.7, min_w=18, min_h=12,
                                    name='rooms_var_8_hard'),
    'rooms_var_train': RoomsSpace(rooms=(1, 8), difficulty=(0.5, 1.0), hazards=(0.3, 1.0),
                                  min_w=18, min_h=12, clock=1.5, name='rooms_var_train'),
    # Rooms of varying size with movers: patrolling enemies (touch = death) on
    # floors and climb ledges, lifts beside climb ledges as shortcuts.
    'rooms_mv_4': RoomsConfig(rooms=4, min_w=18, min_h=12, enemies=0.5, lifts=0.5,
                              name='rooms_mv_4'),
    'rooms_mv_8': RoomsConfig(rooms=8, min_w=18, min_h=12, enemies=0.5, lifts=0.5,
                              name='rooms_mv_8'),
    'rooms_mv_8_hard': RoomsConfig(rooms=8, difficulty=0.8, hazards=0.7, min_w=18, min_h=12,
                                   enemies=1.0, lifts=0.5, name='rooms_mv_8_hard'),
    'rooms_mv_train': RoomsSpace(rooms=(1, 8), difficulty=(0.5, 1.0), hazards=(0.3, 1.0),
                                 min_w=18, min_h=12, enemies=(0.0, 1.0), lifts=(0.0, 1.0),
                                 clock=1.5, name='rooms_mv_train'),
    # Harder training: up to the longest chain that fits (15 rooms), difficulty
    # and hazards up to 1, one and a half times the estimated clock.
    'rooms_train_hard': RoomsSpace(rooms=(1, 15), difficulty=(0.5, 1.0), hazards=(0.3, 1.0),
                                   clock=1.5, name='rooms_train_hard'),
}
ALL_PRESETS = {**PRESETS, **PRESETS_V2, **PRESETS_ROOMS}


def preset_name(config: GenConfig) -> str | None:
    """The name of the preset whose config equals ``config``, else ``None``."""
    for name, preset in ALL_PRESETS.items():
        if preset == config:
            return name
    return None


def pcg_ref(seed: int, config: GenConfig, preset: str | None = None) -> dict:
    """JSON-native provenance of a generated level (``LevelRef``):
    the full config is kept because presets may change over time. Generator
    v2 configs give ``{"kind": "pcg_v2", ...}`` (see ``resolve_ref_v2``)."""
    if hasattr(config, 'ref'):
        return config.ref(seed, preset if preset is not None else preset_name(config))
    return {'kind': 'pcg', 'preset': preset if preset is not None else preset_name(config),
            'seed': seed, 'config': _config_dict(config),
            'generator_version': GENERATOR_VERSION}


def _draw(rng, bound: int | None) -> int:
    """Draw an index below ``bound`` (``None`` = unbounded 63-bit seed) from
    the caller's RNG by duck typing, without importing numpy: an object with
    ``randrange``/``getrandbits`` (``random.Random``) or with ``integers``
    (``numpy.random.Generator``)."""
    if hasattr(rng, 'randrange'):
        return rng.randrange(bound) if bound is not None else rng.getrandbits(63)
    if hasattr(rng, 'integers'):
        return int(rng.integers(0, 2 ** 63 if bound is None else bound))
    raise TypeError(f'sample: rng must expose randrange or integers, got {rng!r}')


class LevelDistribution:
    """A Procgen-style level set over seeds ``[start_seed, start_seed + num_levels)``.

    ``num_levels = 0`` means unbounded (63-bit seeds). ``sample(rng)`` draws
    only from the caller's RNG; ``get(index)`` is deterministic. Levels are
    cached per seed with a small LRU so that, for finite sets, generation cost
    disappears after warm-up. It knows nothing of episodes or rewards: it is a
    pure source of levels.
    """

    def __init__(self, config: GenConfig, start_seed: int = 0, num_levels: int = 0,
                 cache_size: int = 256, *, preset: str | None = None):
        if type(start_seed) is not int or start_seed < 0:
            raise ValueError('start_seed: expected a non-negative integer')
        if type(num_levels) is not int or num_levels < 0:
            raise ValueError('num_levels: expected a non-negative integer')
        self.config = config
        self.start_seed = start_seed
        self.num_levels = num_levels
        self._cache_size = cache_size
        self._cache: OrderedDict[int, object] = OrderedDict()
        self.preset = preset if preset is not None else preset_name(config)
        #: ``LevelRef`` of the level last returned by ``get``/``sample`` (or
        #: ``None``). Bookkeeping only: it never touches an RNG.
        self.last_ref: dict | None = None

    def __len__(self) -> int:
        return self.num_levels

    def get(self, index: int):
        if self.num_levels and not (0 <= index < self.num_levels):
            raise IndexError(f'index {index} out of range [0, {self.num_levels})')
        seed = self.start_seed + index
        self.last_ref = pcg_ref(seed, self.config, self.preset)
        level = self._cache.get(seed)
        if level is not None:
            self._cache.move_to_end(seed)
            return level
        level = self._generate(seed)
        self._cache[seed] = level
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return level

    def sample(self, rng):
        if self.num_levels:
            return self.get(_draw(rng, self.num_levels))
        seed = _draw(rng, None)
        self.last_ref = pcg_ref(seed, self.config, self.preset)
        return self._generate(seed)

    def _generate(self, seed: int):
        if hasattr(self.config, 'generate'):           # generator v2
            return self.config.generate(seed)
        return generate_level(seed, self.config)


class LevelPack:
    """A frozen JSON Lines pack (``build_level_pack``), same interface as
    ``LevelDistribution``: ``sample``, ``get``, ``len``. Packs freeze a
    benchmark against ``GENERATOR_VERSION`` changes."""

    def __init__(self, path):
        self.path = str(path)
        self._levels = None
        self._refs: dict[int, dict] = {}
        #: ``LevelRef`` of the level last returned by ``get``/``sample``:
        #: ``{"kind": "custom", "hash", "pack", "index"}`` (packs freeze levels,
        #: so they are addressed by content, not by generator seed).
        self.last_ref: dict | None = None

    def _ref(self, index: int) -> dict:
        ref = self._refs.get(index)
        if ref is None:
            from pathlib import Path

            from game.level import level_hash
            ref = {'kind': 'custom', 'hash': level_hash(self._levels[index]),
                   'pack': Path(self.path).name, 'index': index}
            self._refs[index] = ref
        return dict(ref)

    def _load(self):
        levels = []
        with open(self.path, encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if line:
                    levels.append(Level.from_dict(json.loads(line)))
        self._levels = levels

    def __len__(self):
        if self._levels is None:
            self._load()
        return len(self._levels)

    def get(self, index: int):
        if self._levels is None:
            self._load()
        level = self._levels[index]
        self.last_ref = self._ref(index % len(self._levels))
        return level

    def sample(self, rng):
        if self._levels is None:
            self._load()
        index = _draw(rng, len(self._levels))
        self.last_ref = self._ref(index)
        return self._levels[index]
