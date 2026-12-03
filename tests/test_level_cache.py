"""A level cache serves exactly what the generator would."""
import numpy as np
import pytest

from game.level import level_hash
from pcg import ALL_PRESETS, LevelDistribution
from pcg.level_cache import CachedLevelDistribution, build


@pytest.mark.parametrize('preset', ['large', 'v2_large'])
def test_cache_matches_the_generator(tmp_path, preset):
    path = tmp_path / 'c.levels'
    build(preset, 500, 4, path, workers=2)
    config = ALL_PRESETS[preset]
    plain = LevelDistribution(config, 500, 4)
    cached = CachedLevelDistribution(config, 500, 4, path=path)
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(8):
        a, b = plain.sample(r1), cached.sample(r2)
        assert level_hash(a) == level_hash(b) and a.metadata == b.metadata
        assert plain.last_ref == cached.last_ref
    assert level_hash(cached.get(3)) == level_hash(plain.get(3))


def test_cache_rejects_another_range_or_config(tmp_path):
    path = tmp_path / 'c.levels'
    build('large', 500, 2, path, workers=1)
    with pytest.raises(ValueError):
        CachedLevelDistribution(ALL_PRESETS['large'], 499, 2, path=path)
    with pytest.raises(ValueError):
        CachedLevelDistribution(ALL_PRESETS['huge'], 500, 2, path=path)
