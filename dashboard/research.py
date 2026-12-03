"""Research view: agents evaluated on fixed map panels, against a baseline and a ceiling.

``runs/research.json`` (the registry) lists panels and the agents evaluated on
them. A panel is a set of maps per preset (``start`` seed, ``count`` maps);
every agent on a panel plays exactly those maps, so comparisons are paired.
Each episode is one JSON file found through the agent's ``path`` template
(``{preset}`` and ``{seed}`` are filled in; a dict maps preset -> template).
A row needs ``outcome`` (``'won'`` = win); ``gem``/``gem_step``, ``layout`` and
``hash`` are used when present (``hash`` must match the baseline's map).

Agent fields: ``id``, ``label``, ``kind`` (``network`` = the trained network
alone, ``hybrid`` = network + planner, ``planner``), optional ``role``
(``baseline`` | ``ceiling``), ``series`` + ``step`` (e.g. DAgger arm and round),
``note``, and optional ``collect_log`` / ``history`` (DAgger collection log and
training history, both relative to the runs folder).
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .stats import Z95, wilson

REGISTRY = 'research.json'
MAX_PANEL_MAPS = 4096


class RegistryError(ValueError):
    pass


def _inside(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or rel.startswith('/') or '..' in Path(rel).parts:
        raise RegistryError(f'path must be relative to the runs folder: {rel!r}')
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RegistryError(f'path escapes the runs folder: {rel!r}')
    return path


def _template(agent, preset):
    t = agent.get('path')
    if isinstance(t, dict):
        t = t.get(preset)
    return t


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def registry_key(root: Path) -> str:
    """Cheap change key: the registry and the listing of every agent folder."""
    reg = root / REGISTRY
    try:
        st = reg.stat()
    except OSError:
        return 'none'
    parts = [f'{st.st_mtime_ns}:{st.st_size}']
    data = _read(reg) or {}
    for agent in data.get('agents', []):
        templates = agent.get('path')
        for t in (templates.values() if isinstance(templates, dict) else [templates]):
            if not isinstance(t, str):
                continue
            folder = (root / t).parent
            while '{' in str(folder):
                folder = folder.parent
            try:
                fs = folder.stat()
                parts.append(f'{folder}:{fs.st_mtime_ns}:{sum(1 for _ in folder.rglob("*.json"))}')
            except OSError:
                parts.append(f'{folder}:-')
        for k in ('collect_log', 'history'):
            if agent.get(k):
                try:
                    fs = (root / agent[k]).stat()
                    parts.append(f'{agent[k]}:{fs.st_mtime_ns}')
                except OSError:
                    pass
    return '|'.join(parts)


def paired(a, b):
    """Paired difference ``a - b`` of win flags: counts and a 95 % interval.

    Each map contributes +1, 0 or -1; the interval is the normal approximation
    on those paired differences (as McNemar's test uses the discordant maps).
    """
    n = len(a)
    if not n:
        return None
    gained = sum(1 for x, y in zip(a, b) if x and not y)
    lost = sum(1 for x, y in zip(a, b) if y and not x)
    d = (gained - lost) / n
    var = max((gained + lost) / n - d * d, 0.0) / n
    half = Z95 * math.sqrt(var)
    p = None
    if gained + lost:
        # exact two-sided sign test on the discordant maps
        m, k = gained + lost, min(gained, lost)
        tail = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
        p = min(1.0, 2 * tail)
    return {'n': n, 'gained': gained, 'lost': lost, 'diff': d, 'lo': d - half, 'hi': d + half, 'p': p}


def _rows(root, agent, preset, start, count):
    template = _template(agent, preset)
    if not isinstance(template, str):
        return None
    rows = {}
    for seed in range(start, start + count):
        path = _inside(root, template.format(preset=preset, seed=seed))
        r = _read(path)
        if isinstance(r, dict) and 'outcome' in r:
            rows[seed] = r
    return rows


def _diagnostics(root, agent):
    out = {}
    if agent.get('collect_log'):
        path = _inside(root, agent['collect_log'])
        rows = []
        try:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        except (OSError, ValueError):
            pass
        if rows:
            out['collect'] = dict(
                episodes=len(rows), decisions=sum(r.get('decisions', 0) for r in rows),
                agree=sum(r.get('agree', 0) * r.get('labelled', 0) for r in rows)
                / max(sum(r.get('labelled', 0) for r in rows), 1),
                wins=sum(r.get('outcome') == 'won' for r in rows),
                teacher_share=sum(r.get('teacher_moves', 0) for r in rows)
                / max(sum(r.get('decisions', 0) for r in rows), 1))
    if agent.get('history'):
        h = _read(_inside(root, agent['history']))
        if isinstance(h, list) and h:
            out['train'] = dict(before=h[0], after=h[-1], epochs=len(h) - 1)
    return out


def summarize(root) -> dict:
    root = Path(root)
    reg = _read(root / REGISTRY)
    if reg is None:
        return {'available': False, 'panels': []}
    if not isinstance(reg, dict) or not isinstance(reg.get('panels'), list):
        raise RegistryError('research.json: expected {"panels": [...], "agents": [...]}')
    agents = reg.get('agents', [])
    panels = []
    for panel in reg['panels']:
        pid = panel.get('id')
        presets = panel.get('presets', {})
        members = [a for a in agents if a.get('panel') == pid]
        base = next((a for a in members if a.get('role') == 'baseline'), None)
        ceil = next((a for a in members if a.get('role') == 'ceiling'), None)
        out_presets = []
        for preset, (start, count) in presets.items():
            if not (0 < count <= MAX_PANEL_MAPS):
                raise RegistryError(f'{pid}/{preset}: count must be 1..{MAX_PANEL_MAPS}')
            data = {a['id']: _rows(root, a, preset, start, count) for a in members}
            base_rows = data.get(base['id']) if base else None
            layouts = {}
            for rows in data.values():
                for seed, r in (rows or {}).items():
                    if r.get('layout'):
                        layouts.setdefault(seed, r['layout'])
            stats = []
            for a in members:
                rows = data[a['id']]
                if rows is None:
                    continue
                win = {s: r['outcome'] == 'won' for s, r in rows.items()}
                gem = {s: bool(r.get('gem', r.get('gem_step') is not None)) for s, r in rows.items()}
                mismatch = 0
                if base_rows:
                    mismatch = sum(1 for s, r in rows.items() if s in base_rows and r.get('hash')
                                   and base_rows[s].get('hash') and r['hash'] != base_rows[s]['hash'])
                by_layout = {}
                for s in rows:
                    lay = layouts.get(s)
                    if lay:
                        k, n = by_layout.get(lay, (0, 0))
                        by_layout[lay] = (k + win[s], n + 1)
                entry = dict(id=a['id'], done=len(rows), total=count,
                             win=wilson(sum(win.values()), len(rows)),
                             gem=wilson(sum(gem.values()), len(rows)),
                             outcomes=dict(Counter(_outcome(r['outcome']) for r in rows.values())),
                             by_layout={k: wilson(*v) for k, v in sorted(by_layout.items())},
                             hash_mismatch=mismatch)
                for ref, key in ((base, 'vs_baseline'), (ceil, 'vs_ceiling')):
                    if ref and ref is not a and data.get(ref['id']):
                        other = data[ref['id']]
                        common = sorted(set(rows) & set(other))
                        entry[key] = paired([win[s] for s in common],
                                            [other[s]['outcome'] == 'won' for s in common])
                stats.append(entry)
            out_presets.append(dict(preset=preset, start=start, count=count, agents=stats))
        panels.append(dict(id=pid, label=panel.get('label', pid), note=panel.get('note', ''),
                           baseline=base and base['id'], ceiling=ceil and ceil['id'],
                           agents=[dict(id=a['id'], label=a.get('label', a['id']), kind=a.get('kind', 'network'),
                                        role=a.get('role'), series=a.get('series'), step=a.get('step'),
                                        note=a.get('note', ''), diagnostics=_diagnostics(root, a))
                                   for a in members],
                           presets=out_presets))
    return {'available': True, 'title': reg.get('title', ''), 'panels': panels}


def _outcome(o):
    return 'dead' if o in ('dead', 'killed') else o
