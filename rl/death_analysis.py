"""Why the network alone dies: replay panel episodes and find the fatal decision.

Each episode is replayed exactly as ``rl.expert_iteration evaluate`` played it
(same per-map action RNG, so outcomes match the panel rows). For every death the
simulator is rewound decision by decision to find the *point of no return*: the
last decision before which some sequence of actions still survives the next
``--horizon`` decisions. The action the network took there is the mistake. The
row records it, together with its probability, the network's greedy action, which
first actions were still safe, and how many decisions passed between the mistake
and the death.

    python -m rl.death_analysis run --model runs/ppo_plr_20261201/uniform \\
        --panel v2_huge:70000000:256 v2_huge:72000000:256 --workers 12 --out DIR
    python -m rl.death_analysis summary DIR
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from game import Game

from .safety import safe_actions, state_of as _state

ACTIONS = ('noop', 'left', 'right', 'jump', 'ljump', 'rjump')
DIRECTION = (0, -1, 1, 0, -1, 1)
JUMP = (False, False, False, True, True, True)


@torch.no_grad()
def episode(job):
    from game.level import level_hash
    from rl.expert_iteration import _agent, _probs, _setup
    from rl.v2_diagnosis import layout
    run, preset, seed, out, horizon, lookback = job
    path = Path(out) / f'{preset}_{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(1)
    t0 = time.time()
    level, vec, env, obs = _setup(run, preset, seed)
    agent = _agent(run, vec.single_observation_space)
    game = env.unwrapped.game
    frame_skip = env.unwrapped.frame_skip
    rng = np.random.default_rng([233, seed])          # as rl.expert_iteration.evaluate_episode
    mem = agent.initial_memory(1)
    states, actions, probs, gem_at = [], [], [], None
    xs = []
    while True:
        logp, mem = _probs(agent, obs, mem)
        p = logp.exp().double().numpy()
        a = int(rng.choice(6, p=p / p.sum()))
        states.append(_state(game))
        actions.append(a)
        probs.append(p.astype(np.float32))
        obs, _, term, trunc, _ = env.step(a)
        xs.append(game.player.x)
        if gem_at is None and game.has_gem:
            gem_at = len(actions)
        if term or trunc:
            break
    outcome = game.end_reason or ('won' if game.is_won else 'stuck')
    row = dict(seed=seed, preset=preset, layout=layout(level), hash=level_hash(level),
               outcome=outcome, gem=bool(game.has_gem), gem_decision=gem_at, decisions=len(actions),
               frames=game.step_count, phase='after_gem' if game.has_gem else 'before_gem',
               mean_max_prob=float(np.mean([q.max() for q in probs])))
    if outcome in ('hazard', 'fall'):
        p = game.player
        row.update(death=dict(x=p.x, y=p.y, vx=p.vx, vy=p.vy, grounded=p.grounded,
                              rows_from_bottom=round((level.height - p.y) / 8)))
        sim = Game(level, max_steps=None)
        n = len(actions)
        mistake = None
        for d in range(n - 1, max(-1, n - 1 - lookback), -1):
            safe = safe_actions(sim, states[d], horizon, frame_skip)
            if safe:
                mistake = d
                break
        if mistake is None:
            row['mistake'] = dict(found=False)
        else:
            q = probs[mistake]
            taken, greedy = actions[mistake], int(q.argmax())
            x, y, vx, vy, grounded = states[mistake][:5]
            row['mistake'] = dict(
                found=True, decisions_before_death=n - mistake, action=ACTIONS[taken],
                prob=float(q[taken]), greedy=ACTIONS[greedy], greedy_safe=greedy in safe,
                safe=[ACTIONS[s] for s in safe], safe_mass=float(q[safe].sum()),
                grounded=grounded, vx=vx, vy=vy,
                kind=_kind(taken, safe, grounded),
                recent=[ACTIONS[a] for a in actions[max(0, mistake - 8):mistake + 1]])
    if outcome == 'timeout':
        tail = np.asarray(xs[-600:])
        row['timeout'] = dict(x_range_last_600=float(tail.max() - tail.min()) if len(tail) else 0.0)
    row['seconds'] = round(time.time() - t0, 1)
    vec.close()
    path.write_text(json.dumps(row))
    return row


def _kind(taken, safe, grounded):
    """A coarse label for the fatal decision."""
    jumps_safe = any(JUMP[s] for s in safe)
    walks_safe = any(not JUMP[s] for s in safe)
    if JUMP[taken] and not jumps_safe:
        return 'jumped (should not)'
    if not JUMP[taken] and grounded and not walks_safe:
        return 'did not jump'
    if any(DIRECTION[s] != DIRECTION[taken] for s in safe) and not any(
            DIRECTION[s] == DIRECTION[taken] for s in safe):
        return 'wrong direction'
    if not grounded:
        return 'air control'
    return 'other'


def run(a):
    from rl.expert_iteration import _panels
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.model, preset, seed, str(out), a.horizon, a.lookback)
            for preset, start, count in _panels(a.panel) for seed in range(start, start + count)]
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(episode, jobs), 1):
            if i % 32 == 0:
                print(f'{i}/{len(jobs)}', flush=True)
    summary(argparse.Namespace(dir=out))


def summary(a):
    rows = [json.loads(p.read_text()) for p in sorted(Path(a.dir).glob('*_*.json'))]
    n = len(rows)
    print(f'{n} episodes')
    by = Counter((r['phase'], r['outcome']) for r in rows)
    for (phase, outcome), k in sorted(by.items()):
        print(f'  {phase:10} {outcome:8} {k:4} {100 * k / n:5.1f} %')
    by_layout = defaultdict(Counter)
    for r in rows:
        by_layout[r['layout']][r['outcome'] if r['outcome'] == 'won' else f"{r['phase']}:{r['outcome']}"] += 1
    for lay, c in sorted(by_layout.items()):
        t = sum(c.values())
        print(f'  {lay:12} ' + ', '.join(f'{k} {100 * v / t:.0f}%' for k, v in c.most_common()))
    deaths = [r for r in rows if 'mistake' in r]
    found = [r['mistake'] for r in deaths if r['mistake']['found']]
    print(f'deaths {len(deaths)}, fatal decision found {len(found)}')
    if found:
        print('  kind:', dict(Counter(m['kind'] for m in found).most_common()))
        print('  action taken:', dict(Counter(m['action'] for m in found).most_common()))
        print(f"  greedy action was safe: {np.mean([m['greedy_safe'] for m in found]) * 100:.0f} %")
        print(f"  probability of the fatal action: median {np.median([m['prob'] for m in found]):.2f}")
        print(f"  probability on safe actions: median {np.median([m['safe_mass'] for m in found]):.2f}")
        d = [m['decisions_before_death'] for m in found]
        print(f'  decisions from mistake to death: median {np.median(d):.0f}, '
              f'quartiles {np.percentile(d, 25):.0f}-{np.percentile(d, 75):.0f}')
        print(f"  grounded at the mistake: {np.mean([m['grounded'] for m in found]) * 100:.0f} %")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--model', required=True)
    r.add_argument('--panel', nargs='+', required=True, help='PRESET:START_SEED:COUNT')
    r.add_argument('--horizon', type=int, default=15, help='decisions to survive (15 = 1 s)')
    r.add_argument('--lookback', type=int, default=60)
    r.add_argument('--workers', type=int, default=12)
    r.add_argument('--out', required=True)
    s = sub.add_parser('summary')
    s.add_argument('dir')
    a = ap.parse_args(argv)
    run(a) if a.cmd == 'run' else summary(a)


if __name__ == '__main__':
    main()
