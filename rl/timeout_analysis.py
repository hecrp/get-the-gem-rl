"""Why the network alone runs out of time: replay panel timeouts and measure them.

Each episode is replayed exactly as ``rl.expert_iteration evaluate`` played it
(same per-map action RNG), and only the episodes the panel row records as
``timeout`` are replayed. Per decision the player centre is kept, and the row
measures:

* whether the gem, and after it the door, ever came into the network's view
  (the fine 31x21 tile window, or the coarse window four times wider, which
  is where it first appears);
* the closest approach to the gem (before it) and to the door (after it);
* exploration in ``--cell`` px cells: cells visited, when the last new one was
  found, and how many distinct cells the last quarter of the episode visited
  (few = stuck in a loop, many = still wandering);
* whether the gem lay above the highest point the player reached;
* whether, from the final state and with full map knowledge, the next goal
  (the gem, or with it the door) is still reachable, or the player is trapped.

Each timeout then gets a phase (``before_gem`` / ``after_gem``), a ``target
seen`` flag and a ``stuck`` / ``wandering`` label.

    python -m rl.timeout_analysis run --model runs/ppo_safety_20261201/safety \\
        --eval runs/ppo_safety_20261201/eval/safety \\
        --panel v2_huge:70000000:256 v2_huge:72000000:256 --workers 12 --out DIR
    python -m rl.timeout_analysis summary DIR
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

FINE = (15 * 8 + 4, 10 * 8 + 4)        # half-extent of the 31x21 tile window, px
COARSE = (15 * 32 + 16, 10 * 32 + 16)   # the coarse window (32 px cells)
STUCK_CELLS = 6                         # distinct cells in the last quarter


def _in_view(px, py, rect, half):
    cx, cy = rect.x + rect.w / 2, rect.y + rect.h / 2
    return abs(cx - px) <= half[0] and abs(cy - py) <= half[1]


def _reachable(level, snapshot, budget, unit=8):
    """With full map knowledge and no clock, can the player still reach the
    next goal (the gem, or with it the door) from ``snapshot``? Breadth-first
    over frame-skipped decision moves (``rl.oracle_explorer.decision_moves``),
    landings deduplicated per ``unit`` pixels (a tile by default). True /
    False (every reachable landing expanded) / None (``budget`` expansions
    without an answer). Per tile, False can be wrong: two landings on one tile
    can differ in which jumps they allow; ``unit=1`` is exact but slower."""
    from collections import deque
    from dataclasses import replace

    from game import Game
    from rl.oracle_explorer import decision_moves
    sim = Game(level, max_steps=None)
    start = replace(snapshot, step_count=0, timeout=False)
    had_gem = start.gem_collected
    key = lambda st: (round(st.player_x / unit), round(st.player_y / unit))
    seen, queue, expanded = {key(start)}, deque([start]), 0
    while queue:
        if expanded >= budget:
            return None, expanded
        state = queue.popleft()
        expanded += 1
        for s, _, _ in decision_moves(sim, state):
            if s.won or (s.gem_collected and not had_gem):
                return True, expanded
            k = key(s)
            if k not in seen:
                seen.add(k)
                queue.append(s)
    return False, expanded


@torch.no_grad()
def episode(job):
    from rl.expert_iteration import _agent, _probs, _setup
    from rl.v2_diagnosis import layout
    run, preset, seed, out, cell, solve_limit = job
    path = Path(out) / f'{preset}_{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(1)
    t0 = time.time()
    level, vec, env, obs = _setup(run, preset, seed)
    agent = _agent(run, vec.single_observation_space)
    game = env.unwrapped.game
    rng = np.random.default_rng([233, seed])          # as rl.expert_iteration.evaluate_episode
    mem = agent.initial_memory(1)
    pos, gem_at = [], None
    seen = dict(gem_fine=None, gem_coarse=None, door_fine=None, door_coarse=None)
    door = level.exit
    while True:
        logp, mem = _probs(agent, obs, mem)
        p = logp.exp().double().numpy()
        a = int(rng.choice(6, p=p / p.sum()))
        obs, _, term, trunc, _ = env.step(a)
        pl = game.player
        x, y = pl.x + pl.w / 2, pl.y + pl.h / 2
        t = len(pos)
        pos.append((x, y))
        if gem_at is None and game.has_gem:
            gem_at = t
        if gem_at is None:
            for k, half in (('gem_fine', FINE), ('gem_coarse', COARSE)):
                if seen[k] is None and _in_view(x, y, level.gem, half):
                    seen[k] = t
        elif door is not None:
            for k, half in (('door_fine', FINE), ('door_coarse', COARSE)):
                if seen[k] is None and _in_view(x, y, door, half):
                    seen[k] = t
        if term or trunc:
            break
    t1 = time.time()
    winnable, nodes = _reachable(game.level, game.save_state(), solve_limit)
    vec.close()
    outcome = game.end_reason or ('won' if game.is_won else 'stuck')
    xy = np.asarray(pos, np.float32)
    n = len(xy)
    cells = (xy // cell).astype(np.int32)
    keys = cells[:, 0] * 10_000 + cells[:, 1]
    _, first = np.unique(keys, return_index=True)
    last_new = int(first.max())
    tail = keys[3 * n // 4:]
    g = level.gem
    gx, gy = g.x + g.w / 2, g.y + g.h / 2
    before = xy[:gem_at] if gem_at is not None else xy
    row = dict(
        seed=seed, preset=preset, layout=layout(level), outcome=outcome,
        decisions=n, gem_decision=gem_at, phase='after_gem' if gem_at is not None else 'before_gem',
        seen=seen,
        cells=int(len(first)), map_cells=int(np.ceil(level.width / cell) * np.ceil(level.height / cell)),
        last_new_cell=last_new / n, tail_cells=int(len(np.unique(tail))),
        gem_min_dist=float(np.hypot(before[:, 0] - gx, before[:, 1] - gy).min()) if len(before) else 0.0,
        gem_above_reach=bool(gy < before[:, 1].min() - 48) if len(before) else False,
        gem_rise=float(xy[0, 1] - gy),
        spawn=list(level.player_spawn), gem=[gx, gy],
        door=[door.x + door.w / 2, door.y + door.h / 2] if door is not None else None,
        goal_reachable=winnable, solve_nodes=nodes, solve_seconds=round(time.time() - t1, 1),
        track=xy[::16].round().astype(int).tolist(),
        seconds=round(time.time() - t0, 1))
    if gem_at is not None and door is not None:
        dx, dy = row['door']
        after = xy[gem_at:]
        row['door_min_dist'] = float(np.hypot(after[:, 0] - dx, after[:, 1] - dy).min())
        after_keys = keys[gem_at:]
        row['after_cells'] = int(len(np.unique(after_keys)))
    path.write_text(json.dumps(row))
    return row


def classify(r):
    """``(phase, seen, motion)`` of a timeout row."""
    if r['phase'] == 'before_gem':
        seen = 'gem seen' if r['seen']['gem_coarse'] is not None else 'gem never seen'
    else:
        seen = 'door seen' if r['seen']['door_coarse'] is not None else 'door never seen'
    motion = 'stuck' if r['tail_cells'] <= STUCK_CELLS else 'wandering'
    return r['phase'], seen, motion


def run(a):
    from rl.expert_iteration import _panels
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for preset, start, count in _panels(a.panel):
        for seed in range(start, start + count):
            row = json.loads((Path(a.eval) / f'{preset}_{seed}.json').read_text())
            if row['outcome'] == 'timeout':
                jobs.append((a.model, preset, seed, str(out), a.cell, a.solve_limit))
    print(f'{len(jobs)} timeouts to replay', flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, r in enumerate(pool.map(episode, jobs), 1):
            if r['outcome'] != 'timeout':
                raise AssertionError(f"{r['preset']}_{r['seed']}: replay ended {r['outcome']}")
            if i % 16 == 0:
                print(f'{i}/{len(jobs)}', flush=True)
    summary(argparse.Namespace(dir=out))


def summary(a):
    rows = [json.loads(p.read_text()) for p in sorted(Path(a.dir).glob('*_*.json'))]
    n = len(rows)
    print(f'{n} timeouts')
    if not n:
        return rows
    c = Counter(classify(r) for r in rows)
    for k, v in sorted(c.items()):
        print(f"  {' / '.join(k):42} {v:4} {100 * v / n:5.1f} %")
    for phase in ('before_gem', 'after_gem'):
        sub = [r for r in rows if r['phase'] == phase]
        if not sub:
            continue
        print(f'{phase}: {len(sub)}')
        cov = [r['cells'] / r['map_cells'] for r in sub]
        print(f"  cells visited / map cells: median {np.median(cov):.2f}")
        print(f"  last new cell at: median {np.median([r['last_new_cell'] for r in sub]):.2f} of the episode")
        print(f"  distinct cells in the last quarter: median {np.median([r['tail_cells'] for r in sub]):.0f}")
        reach = Counter({True: 'reachable', False: 'trapped', None: 'unknown'}[r.get('goal_reachable')] for r in sub)
        print(f"  goal from the final state: {dict(reach)}")
        print('  stuck/wandering x reachable:', dict(sorted(Counter(
            (classify(r)[2], r.get('goal_reachable')) for r in sub).items(), key=str)))
        if phase == 'before_gem':
            seen = [r for r in sub if r['seen']['gem_coarse'] is not None]
            print(f"  gem seen (coarse) {len(seen)}, (fine) "
                  f"{sum(r['seen']['gem_fine'] is not None for r in sub)}")
            if seen:
                print(f"  first seen at: median {np.median([r['seen']['gem_coarse'] / r['decisions'] for r in seen]):.2f} of the episode")
            print(f"  closest approach to the gem: median {np.median([r['gem_min_dist'] for r in sub]):.0f} px")
            print(f"  gem above the highest point reached: {sum(r['gem_above_reach'] for r in sub)}")
            print(f"  gem above the spawn (px): median {np.median([r['gem_rise'] for r in sub]):.0f}")
            by = Counter((r['layout'], classify(r)[1]) for r in sub)
            print('  by layout:', dict(sorted(by.items())))
        else:
            print(f"  gem picked at: median {np.median([r['gem_decision'] / r['decisions'] for r in sub]):.2f} of the episode")
            print(f"  door seen after the gem (coarse) {sum(r['seen']['door_coarse'] is not None for r in sub)}")
            d = [r['door_min_dist'] for r in sub if 'door_min_dist' in r]
            if d:
                print(f"  closest approach to the door: median {np.median(d):.0f} px")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--model', required=True)
    r.add_argument('--eval', required=True, help='folder of the panel rows to take the timeouts from')
    r.add_argument('--panel', nargs='+', required=True, help='PRESET:START_SEED:COUNT')
    r.add_argument('--cell', type=int, default=64)
    r.add_argument('--solve-limit', type=int, default=20_000, help='landings expanded when checking the goal is still reachable')
    r.add_argument('--workers', type=int, default=12)
    r.add_argument('--out', required=True)
    s = sub.add_parser('summary')
    s.add_argument('dir')
    a = ap.parse_args(argv)
    run(a) if a.cmd == 'run' else summary(a)


if __name__ == '__main__':
    main()
