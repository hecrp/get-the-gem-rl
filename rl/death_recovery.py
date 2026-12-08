"""Where the network alone dies, and the route planner's way out of it.

For each episode in which the network dies (plain play: death ends it):

* **cause**: a fall out of the world, a static hazard, or an enemy;
* **visibility**: for an enemy, whether the network could see it. At each of the
  last decisions this checks the network's mover channels. Those are the enemy
  now, ``MOVER_SOON`` steps later and the ``ENEMY_AHEAD`` steps, each inside
  the local crop centred on the player.
* **recovery**: from the state ``k`` decisions before the death (``CUTS``),
  whether ``rl.route_planner`` still finds a win. A death the planner cannot
  avoid from 4 decisions back was decided earlier. A death it can avoid from
  there was a mistake made with time to spare.

The same plans are demonstrations for DAgger on deaths (``--demos``). The
network's own decisions up to the cut are followed by the planner's from
there. ``label_from`` marks where the planner takes over, so
``rl.demo_start.DemoReplay`` rebuilds the network's memory along its own
route and only the planner's decisions are labels.

    python -m rl.death_recovery --model runs/x/bc_anneal --preset rooms_mv_8_hard \
        --start-seed 70000000 --count 256 --workers 12 --out runs/x/deaths/hard
    python -m rl.death_recovery --model runs/x/bc_anneal --preset rooms_mv_train \
        --start-seed 3002000 --count 6000 --level-cache runs/level_cache/....levels \
        --workers 12 --out runs/x/recovery --demos
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CUTS = (4, 8, 16, 32)          # decisions before the death
LOOK_BACK = (1, 4, 8, 16)      # decisions before the death at which visibility is reported


def level_for(preset, seed, cache=None):
    """The level of ``seed``: from ``cache`` (a ``pcg.level_cache`` file) when
    it holds it, else generated (``rl.ladder.level_for``)."""
    if cache:
        from pcg import ALL_PRESETS
        from pcg.level_cache import CachedLevelDistribution, read_header
        first = read_header(cache)['start_seed']
        dist = CachedLevelDistribution(ALL_PRESETS[preset], first, 0, path=cache)
        return dist.get(seed - first)
    from rl.ladder import level_for as panel_level
    return panel_level(preset, seed)


def replay(level, seed, actions, frame_skip=4):
    """A fresh ``Game`` after ``actions`` (one button per decision), as
    ``rl.env.GemEnv`` plays them."""
    from game import Game
    game = Game(level, seed=seed)
    for a in actions:
        for _ in range(frame_skip):
            game.step(int(a))
            if game.is_done:
                return game
    return game


def death_cause(game):
    """``('fall' | 'hazard' | 'enemy', mover index or None)`` for a dead game."""
    from game.collision import overlaps
    p, level = game.player, game.level
    if p.y > level.height:
        return 'fall', None
    if any(overlaps(p, level.hazards[i]) for i in level.hazards_near(p.x, p.y, p.w, p.h)):
        return 'hazard', None
    t = game.step_count
    for i, m in enumerate(level.movers):
        if m.kind == 'enemy':
            x, y = m.at(t)
            if p.x < x + m.w and p.x + p.w > x and p.y < y + m.h and p.y + p.h > y:
                return 'enemy', i
    return 'unknown', None


def in_view(mover, when, centre, grid_size, tile=8):
    """Whether ``mover`` at step ``when`` lies (partly) in the local crop
    centred on ``centre`` (as ``rl.env.GemEnv._mover_crop`` draws it)."""
    cols, rows = grid_size
    pad_x, pad_y = cols // 2, rows // 2
    pc, pr = int(centre[0] // tile), int(centre[1] // tile)
    x, y = mover.at(when)
    c0, c1 = int(x // tile), int(-(-(x + mover.w) // tile)) - 1
    r0, r1 = int(y // tile), int(-(-(y + mover.h) // tile)) - 1
    c0, c1 = max(c0 + pad_x - pc, 0), min(c1 + pad_x - pc, cols - 1)
    r0, r1 = max(r0 + pad_y - pr, 0), min(r1 + pad_y - pr, rows - 1)
    return c0 <= c1 and r0 <= r1


def seen(env, mover, step, centre):
    """Whether any of the network's enemy channels shows ``mover`` at a
    decision observed at engine step ``step`` from ``centre``."""
    from rl.env import ENEMY_AHEAD, MOVER_SOON
    u = env.unwrapped
    offsets = (0, MOVER_SOON) + (ENEMY_AHEAD if u.enemy_ahead else ())
    return any(in_view(mover, step + d, centre, u.grid_size) for d in offsets)


def play(run, level, seed, temperature=1.0):
    """The network alone plays ``level`` (death ends it). Returns its
    decisions, the (engine step, player centre) it observed each one at, the
    env and the game."""
    import torch

    from rl.expert_iteration import _agent, _config, _probs
    from rl.ppo import make_vec_env
    vec = make_vec_env([level], 1, _config(run))
    env = vec.envs[0]
    obs, _ = env.reset(seed=seed, options={'level': level})
    agent = _agent(run, vec.single_observation_space)
    game = env.unwrapped.game
    rng = np.random.default_rng([233, seed])
    mem = agent.initial_memory(1)
    actions, seen_at = [], []
    with torch.no_grad():
        while True:
            logp, mem = _probs(agent, obs, mem)
            if temperature == 0:
                a = int(logp.argmax())
            elif temperature == 1:          # as rl.expert_iteration.evaluate: the panel's episodes
                p = logp.exp().double().numpy()
                a = int(rng.choice(6, p=p / p.sum()))
            else:
                p = (logp.double() / temperature).softmax(0).numpy()
                a = int(rng.choice(6, p=p / p.sum()))
            p_ = game.player
            seen_at.append((game.step_count, (p_.x + p_.w / 2, p_.y + p_.h / 2)))
            actions.append(a)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    return actions, seen_at, env, game, vec


def plan_from(level, seed, actions, budget):
    """Decisions of a route planner win from the state after ``actions``, or None."""
    from rl.route_planner import RoutePlanner
    game = replay(level, seed, actions)
    if game.is_done:
        return None
    planner = RoutePlanner(level, budget=budget)
    path = planner.plan(game.save_state(), deadline=game.max_steps)
    if path is None:
        return None
    frames = [a for seg in path for a in seg]
    return [int(a) for a in frames[::planner.frame_skip]]


def episode(job):
    run, preset, seed, out, cache, demos, budget, cuts, spawn = job
    path = Path(out) / f'{preset}_{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    try:
        level = level_for(preset, seed, cache)
    except Exception as e:                       # an unbuildable seed
        row = dict(preset=preset, seed=seed, outcome='unbuildable', error=str(e))
        path.write_text(json.dumps(row))
        return row
    actions, seen_at, env, game, vec = play(run, level, seed)
    row = dict(preset=preset, seed=seed, outcome=game.end_reason or ('won' if game.is_won else 'stuck'),
               frames=game.step_count, decisions=len(actions), gem=bool(game.has_gem))
    if game.is_dead:
        cause, killer = death_cause(game)
        row.update(cause=cause)
        if killer is not None:
            m = level.movers[killer]
            row['visible'] = {str(k): seen(env, m, *seen_at[-k]) for k in LOOK_BACK if k <= len(seen_at)}
            row['visible_ever'] = any(seen(env, m, s, c) for s, c in seen_at)
        recover = {}
        if spawn:          # can the planner win this level at all (from the spawn)?
            row['planner_from_spawn'] = plan_from(level, seed, [], budget) is not None
        for k in cuts:
            if k > len(actions):
                continue
            cut = len(actions) - k
            plan = plan_from(level, seed, actions[:cut], budget)
            recover[str(k)] = plan is not None
            if plan is not None and demos:
                demo = dict(preset=preset, seed=seed, reset_seed=seed, kind='recovery',
                            actions=actions[:cut] + plan, label_from=cut, cut_back=k,
                            gem_index=None)
                end = replay(level, seed, demo['actions'])
                demo['outcome'] = 'won' if end.is_won else (end.end_reason or 'stuck')
                if demo['outcome'] == 'won':
                    d = Path(out) / 'demos'
                    d.mkdir(parents=True, exist_ok=True)
                    tmp = d / f'{preset}_{seed}_back{k}.tmp'
                    tmp.write_text(json.dumps(demo))
                    tmp.rename(tmp.with_suffix('.json'))
        row['recover'] = recover
    vec.close()
    row['seconds'] = round(time.time() - t0, 1)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row))
    tmp.rename(path)
    return row


def summarize(folder):
    """Counts over a folder of episode rows."""
    rows = [json.loads(p.read_text()) for p in Path(folder).glob('*.json') if p.name != 'summary.json']
    rows = [r for r in rows if r.get('outcome') != 'unbuildable']
    deaths = [r for r in rows if 'cause' in r]
    out = dict(episodes=len(rows), outcomes=dict(Counter(r['outcome'] for r in rows)),
               causes=dict(Counter(r['cause'] for r in deaths)))
    enemy = [r for r in deaths if r['cause'] == 'enemy']
    if enemy:
        out['enemy_visible'] = {k: sum(r['visible'].get(k, False) for r in enemy) for k in map(str, LOOK_BACK)}
        out['enemy_visible_ever'] = sum(r['visible_ever'] for r in enemy)
    cuts = sorted({int(k) for r in deaths for k in r['recover']})
    for cause in sorted({r['cause'] for r in deaths}):
        rs = [r for r in deaths if r['cause'] == cause]
        out[f'recoverable_{cause}'] = {str(k): sum(r['recover'].get(str(k), False) for r in rs) for k in cuts}
    out['recoverable_all'] = {str(k): sum(r['recover'].get(str(k), False) for r in deaths) for k in cuts}
    if any('planner_from_spawn' in r for r in deaths):
        solvable = [r for r in deaths if r.get('planner_from_spawn')]
        out['planner_solves_level'] = len(solvable)
        out['recoverable_on_solvable'] = {str(k): sum(r['recover'].get(str(k), False) for r in solvable)
                                          for k in cuts}
    out['deaths'] = len(deaths)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', help='run folder (config.json + model.pt)')
    ap.add_argument('--preset', required=True)
    ap.add_argument('--start-seed', type=int)
    ap.add_argument('--count', type=int, default=256)
    ap.add_argument('--level-cache', help='pcg.level_cache file holding the seeds')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--budget', type=int, default=6000, help='route planner expansions per plan')
    ap.add_argument('--demos', action='store_true', help='also write recovery demonstrations to OUT/demos')
    ap.add_argument('--cuts', type=int, nargs='+', default=list(CUTS),
                    help='decisions before the death to plan from')
    ap.add_argument('--from-spawn', action='store_true',
                    help='also check whether the planner wins the level from the spawn')
    ap.add_argument('--out', required=True)
    ap.add_argument('--summary', action='store_true', help='only print the summary of OUT')
    a = ap.parse_args(argv)
    out = Path(a.out)
    if not a.summary:
        out.mkdir(parents=True, exist_ok=True)
        jobs = [(a.model, a.preset, s, str(out), a.level_cache, a.demos, a.budget, a.cuts, a.from_spawn)
                for s in range(a.start_seed, a.start_seed + a.count)]
        with ProcessPoolExecutor(a.workers) as pool:
            for i, row in enumerate(pool.map(episode, jobs)):
                if i % 50 == 0:
                    print(f'{i + 1}/{len(jobs)} {row.get("outcome")} {time.strftime("%H:%M")}', flush=True)
    s = summarize(out)
    (out / 'summary.json').write_text(json.dumps(s, indent=1)) if not a.summary else None
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
