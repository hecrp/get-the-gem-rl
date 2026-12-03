"""Research view: paired comparisons of agents on fixed map panels."""
import json

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')

from dashboard import research  # noqa: E402
from dashboard_helpers import client  # noqa: E402


def _episodes(folder, preset, wins, start=100, layout='floor/spawn', hashes=None):
    folder.mkdir(parents=True, exist_ok=True)
    for i, won in enumerate(wins):
        row = dict(seed=start + i, outcome='won' if won else 'hazard', gem=won, layout=layout,
                   hash=(hashes or {}).get(i, f'h{i}'))
        (folder / f'{preset}_{start + i}.json').write_text(json.dumps(row))


def _registry(root, agents):
    (root / 'research.json').write_text(json.dumps(dict(
        title='t', panels=[dict(id='p', label='P', presets={'v2_huge': [100, 6]})], agents=agents)))


def _agent(id, folder, **kw):
    return dict(id=id, panel='p', label=id, path=f'{folder}/{{preset}}_{{seed}}.json', **kw)


def test_paired_counts_and_sign_test():
    out = research.paired([1, 1, 1, 0, 1], [0, 0, 1, 0, 1])
    assert (out['gained'], out['lost'], out['n']) == (2, 0, 5)
    assert out['diff'] == pytest.approx(0.4) and out['lo'] < 0.4 < out['hi']
    assert out['p'] == pytest.approx(0.5)


def test_summary_against_baseline_and_ceiling(tmp_path):
    _episodes(tmp_path / 'e' / 'base', 'v2_huge', [1, 0, 0, 1, 0, 0])
    _episodes(tmp_path / 'e' / 'new', 'v2_huge', [1, 1, 0, 1, 1])             # one map still missing
    _episodes(tmp_path / 'e' / 'top', 'v2_huge', [1, 1, 1, 1, 1, 0], hashes={2: 'other'})
    _registry(tmp_path, [_agent('base', 'e/base', role='baseline'), _agent('new', 'e/new', series='s', step=1),
                         _agent('top', 'e/top', role='ceiling', kind='planner'), _agent('later', 'e/none')])
    s = research.summarize(tmp_path)
    block = s['panels'][0]['presets'][0]
    stats = {a['id']: a for a in block['agents']}
    assert stats['later']['done'] == 0
    new = stats['new']
    assert (new['done'], new['total'], new['win']['k']) == (5, 6, 4)
    assert new['vs_baseline']['n'] == 5 and (new['vs_baseline']['gained'], new['vs_baseline']['lost']) == (2, 0)
    assert new['vs_ceiling']['n'] == 5
    assert stats['top']['hash_mismatch'] == 1
    assert new['by_layout']['floor/spawn']['n'] == 5


def test_registry_paths_cannot_escape(tmp_path):
    _registry(tmp_path, [dict(id='x', panel='p', path='../outside/{preset}_{seed}.json')])
    with pytest.raises(research.RegistryError):
        research.summarize(tmp_path)


def test_api_route(tmp_path):
    c, _ = client(tmp_path)
    with c:
        assert c.get('/api/research').json() == {'available': False, 'panels': []}
        _episodes(tmp_path / 'e' / 'base', 'v2_huge', [1, 0, 0, 1, 0, 0])
        _registry(tmp_path, [_agent('base', 'e/base', role='baseline')])
        r = c.get('/api/research')
        assert r.status_code == 200 and r.json()['available'] is True
        assert c.get('/api/research', headers={'If-None-Match': r.headers['etag']}).status_code == 304
        _registry(tmp_path, [dict(id='x', panel='p', path='/etc/{seed}')])
        assert c.get('/api/research').status_code == 422
