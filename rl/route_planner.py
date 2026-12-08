"""Full-map route planner that sees enemies and lifts move in time.

A reference and a teacher only: it reads the whole level, knows the exact
physics, and plans with as much time as it needs. The network never uses it at
play time.

Unlike ``rl.oracle_explorer``, it does not explore: the whole map is known from
the start, so it cannot walk into a pit it would only discover from inside. It
runs A* over moves made of whole decisions (each button held ``frame_skip``
frames), costed in engine frames. Each move is simulated from the exact state it
starts in, step number included, so enemies and lifts are where they will be.
Nothing is cached across times. On levels with movers, a node is a position
bucket *and* a time bucket. Moves that only wait let the search let an enemy go
by or ride a lift. The plan is a list of engine frames that wins when played
from the start state, because the simulator is deterministic.

    python -m rl.route_planner --preset rooms_mv_8 --seed 70000000
    python -m rl.route_planner --preset rooms_mv_train --start-seed 3000000 --count 2000 \
        --workers 12 --out runs/x/demos            # demonstrations for rl.demo_start
"""
from __future__ import annotations

import argparse
import heapq
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from game import Action, Game

L, R, J, LJ, RJ, N = (Action.LEFT, Action.RIGHT, Action.JUMP, Action.LEFT_JUMP,
                      Action.RIGHT_JUMP, Action.NOOP)


def _schedules():
    out = []
    for walk, jump in ((L, LJ), (R, RJ)):
        for n in (1, 2, 3, 4, 6):
            out.append(('walk', (walk,) * n))
        for lead in (0, 1, 2, 3):
            for coast in (0, 1, 2, 3, 5, 8, 12):
                out.append(('jump', (walk,) * lead + (jump,) + (walk,) * coast))
                if coast:        # stop pushing mid-air: shorter, steeper arcs
                    out.append(('jump', (walk,) * lead + (jump,) + (walk,) * coast + (N,)))
        out.append(('jump', (jump, N, N, (L if walk == R else R))))  # hop and turn back
    for coast in (0, 2, 4):
        out.append(('jump', (J,) + (N,) * coast))
    return out


SCHEDULES = tuple(_schedules())
WAITS = tuple(('wait', (N,) * n) for n in (1, 2, 4, 8))


def moves(sim, start, frame_skip=4, fall_limit=40, waits=False):
    """``(state, frames)`` for every schedule from ``start`` that ends grounded,
    with the gem picked up, or won, without dying. A schedule is followed, then
    NOOP until the player lands. Waits (``waits=True``) keep the player's
    position and spend time."""
    out = {}
    for kind, schedule in SCHEDULES + (WAITS if waits else ()):
        sim.load_state(start)
        p = sim.player
        frames, airborne, result = [], False, None
        for i in range(len(schedule) + fall_limit):
            a = schedule[i] if i < len(schedule) else N
            for _ in range(frame_skip):
                sim.step(a)
                frames.append(int(a))
                if sim.is_done:
                    break
                airborne |= not p.grounded
            if sim.is_done:
                result = 'won' if sim.is_won else None
                break
            if sim.has_gem != start.gem_collected:
                result = 'gem'
                break
            if p.grounded and (airborne or (kind != 'jump' and i + 1 >= len(schedule))):
                result = 'landed'
                break
        if result is None:
            continue
        s = sim.save_state()
        if kind != 'wait' and result == 'landed' and (s.player_x, s.player_y) == (start.player_x, start.player_y):
            continue
        key = (round(s.player_x), round(s.player_y), s.gem_collected, s.won, s.step_count if kind == 'wait' else 0)
        if key not in out or len(frames) < len(out[key][1]):
            out[key] = (s, tuple(frames))
    sim.load_state(start)
    return list(out.values())


class RoutePlanner:
    """A* to a win from a state. ``cell`` px per position bucket, ``tick``
    frames per time bucket (levels with movers only)."""

    def __init__(self, level, *, frame_skip=4, cell=8, tick=32, budget=6000):
        self.level = level
        self.sim = Game(level, max_steps=None)
        self.frame_skip, self.cell, self.tick, self.budget = frame_skip, cell, tick, budget
        self.timed = bool(level.movers)
        self.speed = self.sim.physics.move_speed
        self.expanded = 0

    def _key(self, s):
        t = s.step_count // self.tick if self.timed else 0
        return (round(s.player_x / self.cell), round(s.player_y / self.cell), s.gem_collected, t)

    def _h(self, s):
        """Frames at least to the goal: the horizontal distance at run speed."""
        level = self.level
        if not s.gem_collected:
            g = level.gem
            gx = g.x + g.w / 2
        elif level.exit is not None:
            gx = level.exit.x + level.exit.w / 2
        else:
            return 0.0
        return max(0.0, abs(s.player_x + 4 - gx) - 8) / self.speed

    def plan(self, start, deadline=None):
        """Engine frames from ``start`` (a ``GameSnapshot``) to a win, or None.
        ``deadline``: the step number the win must come before."""
        root = self._key(start)
        heap = [(self._h(start), 0, 0, root)]
        parent = {root: None}
        state_of = {root: start}
        tie, done = 1, set()
        while heap and len(done) < self.budget:
            _, cost, _, key = heapq.heappop(heap)
            if key in done:
                continue
            done.add(key)
            state = state_of[key]
            self.expanded += 1
            for s, frames in moves(self.sim, state, self.frame_skip, waits=self.timed):
                if deadline is not None and s.step_count >= deadline:
                    continue
                if s.won:
                    return self._path(parent, key) + [frames]
                k = self._key(s)
                c = cost + len(frames)
                if k in done or (k in parent and parent[k][2] <= c):
                    continue
                parent[k] = (key, frames, c)
                state_of[k] = s
                heapq.heappush(heap, (c + self._h(s), c, tie, k))
                tie += 1
        return None

    @staticmethod
    def _path(parent, key):
        out = []
        while parent[key] is not None:
            key, frames, _ = parent[key]
            out.append(frames)
        return out[::-1]


def solve(level, *, budget=6000, tick=32):
    """Plan from the spawn and play the plan on a fresh game with the level's
    clock. Returns a result row."""
    t0 = time.time()
    game = Game(level)
    planner = RoutePlanner(level, budget=budget, tick=tick)
    path = planner.plan(game.save_state(), deadline=game.max_steps)
    frames = [a for seg in path for a in seg] if path else []
    gem_frame = None
    for a in frames:
        had = game.has_gem
        game.step(a)
        if game.has_gem and not had:
            gem_frame = game.step_count
        if game.is_done:
            break
    outcome = game.end_reason or ('won' if game.is_won else 'no_route' if path is None else 'stuck')
    return dict(outcome=outcome, frames=game.step_count, gem_frame=gem_frame,
                expanded=planner.expanded, seconds=round(time.time() - t0, 1),
                actions=[int(a) for a in frames[::planner.frame_skip]])


def demo_one(job):
    """One winning demonstration in ``rl.demo_start``'s format (one button per
    decision), saved as ``{preset}_{seed}.json``."""
    preset, seed, out = job
    path = Path(out) / f'{preset}_{seed}.json'
    if path.exists():
        return json.loads(path.read_text())
    from pcg import ALL_PRESETS, LevelDistribution
    try:
        level = LevelDistribution(ALL_PRESETS[preset], seed).get(0)
    except Exception as e:        # an unbuildable seed
        row = dict(preset=preset, seed=seed, outcome='unbuildable', error=str(e))
    else:
        r = solve(level)
        actions = r.pop('actions')
        gem_index = None if r['gem_frame'] is None else -(-r['gem_frame'] // 4)
        row = dict(preset=preset, seed=seed, reset_seed=seed, actions=actions,
                   gem_index=gem_index, **r)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row))
    tmp.rename(path)                  # a stopped collection leaves no half-written file
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--preset', required=True)
    ap.add_argument('--seed', type=int, nargs='+', help='solve these seeds and print the results')
    ap.add_argument('--start-seed', type=int, help='write demonstrations for COUNT seeds from here')
    ap.add_argument('--count', type=int, default=100)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', help='folder for the demonstrations (rl.demo_start format)')
    ap.add_argument('--budget', type=int, default=6000)
    ap.add_argument('--tick', type=int, default=32)
    a = ap.parse_args(argv)
    if a.seed:
        from rl.ladder import level_for
        for seed in a.seed:
            r = solve(level_for(a.preset, seed), budget=a.budget, tick=a.tick)
            r.pop('actions')
            print(a.preset, seed, r, flush=True)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.preset, s, str(out)) for s in range(a.start_seed, a.start_seed + a.count)]
    won = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, row in enumerate(pool.map(demo_one, jobs)):
            won += row['outcome'] == 'won'
            if i % 50 == 0:
                print(f'{i + 1}/{len(jobs)} demos, {won} won', flush=True)
    print(f'done: {won}/{len(jobs)} winning demos', flush=True)


if __name__ == '__main__':
    main()
