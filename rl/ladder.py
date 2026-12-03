"""An evaluation ladder: what each difficulty of a v2 map costs the network, and
how that changes with map size (the fixed-size v2 presets, from one screen to ``v2_huge``).

Each rung is the same panel of seeds of a base preset with one knob of the seed's
drawn generator config changed (``VariedSpace.variant``). Everything else about
the map stays as drawn, so a rung is compared with the base map by map. Rungs
are named presets accepted wherever panel evaluation takes a preset
(``rl.expert_iteration evaluate``, ``rl.death_analysis``, ``rl.timeout_analysis``):

    python -m rl.expert_iteration evaluate --model runs/ppo_plr_20261201/uniform \\
        --panel v2_huge.no_branches:70000000:256 --out DIR

Rules of play are separate from rungs: ``evaluate --respawn`` (see
``rl.expert_iteration.evaluate_episode``) puts the player back on an earlier
grounded state after a death instead of ending the episode.
"""
from __future__ import annotations

EASY = dict(branches=0.0, start='floor', door='spawn', hazards=0.0, thick=0.0)

KNOBS = {
    'no_branches': dict(branches=0.0),
    'floor_start': dict(start='floor'),
    'door_at_spawn': dict(door='spawn'),
    'no_hazards': dict(hazards=0.0),
    'no_thick': dict(thick=0.0),
    'easy_jumps': dict(difficulty=0.3),
    'all_easy': EASY,
    'floor_return': dict(floor_return=True),
}

# Every rung on every fixed-size v2 preset, e.g. ``v2_huge.all_easy`` or ``v2_60x40.no_hazards``.
BASES = ('v2_huge', 'v2_large', 'v2_90x60', 'v2_60x40', 'v2_30x20')
RUNGS = {f'{base}.{name}': (base, override) for base in BASES for name, override in KNOBS.items()}


def level_for(preset, seed):
    """The panel level of ``seed`` for a preset or a ladder rung."""
    from pcg import ALL_PRESETS, LevelDistribution
    if preset in RUNGS:
        base, override = RUNGS[preset]
        return ALL_PRESETS[base].variant(seed, **override)
    return LevelDistribution(ALL_PRESETS[preset], seed).get(0)
