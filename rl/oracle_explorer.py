"""Frontier-exploration oracle: how often is a level winnable without knowing
where the gem is?

The oracle sees what the PPO agent sees with ``--coarse-view``: a window of about
124 x 84 tiles around the player (31 x 21 coarse cells of 4 x 4 tiles). The gem
and the door become known once they overlap a window it has been in. Until
then it explores: a Dijkstra search over simulator-validated moves between
grounded states, costed in engine frames, walks to the nearest landing whose
window would reveal at least ``min_gain`` unseen tiles. Once the gem is known it
plans to the pickup, then to the door. It runs under the level's normal clock.

Two modes:

* ``fair=True`` (default): moves are sequences of the policy's decisions (each
  button held for ``frame_skip`` frames), and a move is only planned if every
  tile its trajectory sweeps has been seen. What remains privileged is exact
  knowledge of the physics and free planning time.
* ``fair=False``: frame-level moves from ``rl.platform_policy.candidates``,
  planned through geometry it has not seen yet (an optimistic ceiling).

    python -m rl.oracle_explorer --preset huge --levels 200 --workers 6 --out runs/oracle_v2/huge.json
"""
import argparse
import heapq
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from game import Action, Game, Level
from game.constants import TILE_SIZE
from rl.platform_policy import candidates

HALF_COLS, HALF_ROWS = 62, 42       # the coarse view: 31 x 21 cells of 4 x 4 tiles


def _window(level, x, y):
    cols, rows = level.width // TILE_SIZE, level.height // TILE_SIZE
    c, r = int(x) // TILE_SIZE, int(y) // TILE_SIZE
    return (max(r - HALF_ROWS, 0), min(r + HALF_ROWS + 1, rows),
            max(c - HALF_COLS, 0), min(c + HALF_COLS + 1, cols))


def _overlaps(rect, window):
    r0, r1, c0, c1 = window
    return (rect.x < c1 * TILE_SIZE and rect.x + rect.w > c0 * TILE_SIZE and
            rect.y < r1 * TILE_SIZE and rect.y + rect.h > r0 * TILE_SIZE)


@dataclass(frozen=True)
class Edge:
    child: tuple
    state: object
    actions: tuple      # engine frames
    box: tuple          # tiles swept: (r0, r1, c0, c1), end-exclusive


# -- decision-level moves -------------------------------------------------------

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
        out.append(('jump', (jump, N, N, (L if walk == R else R))))  # hop and turn back
    out.append(('jump', (J,)))
    return out


SCHEDULES = _schedules()


def decision_moves(sim, start, frame_skip=4, fall_limit=40):
    """Moves made of whole decisions: follow a schedule, then NOOP until the
    player lands. Stops at the first landing after being airborne, at pickup,
    or when a walk ends grounded. Deaths are dropped; a win is kept."""
    moves = {}
    for kind, schedule in SCHEDULES:
        sim.load_state(start)
        p = sim.player
        frames, airborne = [], False
        x0, x1, y0, y1 = p.x, p.x + p.w, p.y, p.y + p.h
        result = None
        for i in range(len(schedule) + fall_limit):
            a = schedule[i] if i < len(schedule) else N
            for _ in range(frame_skip):
                sim.step(a)
                frames.append(int(a))
                x0, x1 = min(x0, p.x), max(x1, p.x + p.w)
                y0, y1 = min(y0, p.y), max(y1, p.y + p.h)
                if sim.is_done:
                    break
                airborne |= not p.grounded
            if sim.is_done:
                result = 'won' if sim.is_won else None
                break
            if sim.has_gem != start.gem_collected:
                result = 'gem'
                break
            if p.grounded and (airborne or (kind == 'walk' and i + 1 >= len(schedule))):
                result = 'landed'
                break
        if result is None:
            continue
        s = sim.save_state()
        if (s.player_x, s.player_y) == (start.player_x, start.player_y) and result == 'landed':
            continue
        box = (int(y0) // TILE_SIZE, int(np.ceil(y1 / TILE_SIZE)) + 1,
               int(x0) // TILE_SIZE, int(np.ceil(x1 / TILE_SIZE)) + 1)
        key = (round(s.player_x), round(s.player_y), s.gem_collected, s.won)
        if key not in moves or len(frames) < len(moves[key][1]):
            moves[key] = (s, tuple(frames), box)
    sim.load_state(start)
    return list(moves.values())


# -- the explorer -----------------------------------------------------------------

class Explorer:
    def __init__(self, level, *, budget=400, min_gain=150, up_bias=0.0, fair=True,
                 frame_skip=4, game=None):
        self.level = level
        # the real episode, normal clock (or a game driven by someone else, e.g. GemEnv)
        self.game = Game(level) if game is None else game
        self.sim = Game(self.game.level, max_steps=None)        # planning copy
        self.budget, self.min_gain, self.up_bias = budget, min_gain, up_bias
        self.fair, self.frame_skip = fair, frame_skip
        rows, cols = level.height // TILE_SIZE, level.width // TILE_SIZE
        self.seen = np.zeros((rows, cols), bool)
        self.gem_known = self.door_known = False
        self.plans = self.nodes = self.replans = 0
        self.graph = {}
        self.gem_step = None
        self._look()

    # -- knowledge --------------------------------------------------------------
    def _look(self):
        p = self.game.player
        w = _window(self.level, p.x + p.w / 2, p.y + p.h / 2)
        self.seen[w[0]:w[1], w[2]:w[3]] = True
        self.gem_known |= _overlaps(self.level.gem, w)
        if self.level.exit is not None:
            self.door_known |= _overlaps(self.level.exit, w)

    def _unseen_table(self):
        unseen = (~self.seen).astype(np.int32)
        table = np.zeros((unseen.shape[0] + 1, unseen.shape[1] + 1), np.int64)
        table[1:, 1:] = unseen.cumsum(0).cumsum(1)
        return table

    @staticmethod
    def _count(table, r0, r1, c0, c1):
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, table.shape[0] - 1), min(c1, table.shape[1] - 1)
        if r1 <= r0 or c1 <= c0:
            return 0
        return int(table[r1, c1] - table[r0, c1] - table[r1, c0] + table[r0, c0])

    def _gain(self, table, x, y):
        return self._count(table, *_window(self.level, x, y))

    # -- planning -----------------------------------------------------------------
    @staticmethod
    def _key(state):
        return (round(state.player_x / 8), round(state.player_y / 8), state.gem_collected)

    def _expand(self, state):
        self.nodes += 1
        if self.fair:
            moves = decision_moves(self.sim, state, self.frame_skip)
            return [Edge(self._key(s), s, frames, box) for s, frames, box in moves]
        return [Edge(self._key(m.state), m.state, m.actions, (0, 0, 0, 0))
                for m in candidates(self.sim, state)]

    def _edges(self, key, state, fresh=False):
        """Moves out of a node, cached per node (simulated from its first state)."""
        if fresh or key not in self.graph:
            self.graph[key] = self._expand(state)
            return self.graph[key], True
        return self.graph[key], False

    def _plan(self, goal, budget):
        """Dijkstra (engine frames) over the cached move graph from the current
        state. ``goal`` is 'gem', 'door' or 'explore'; returns the edges to
        follow, or None."""
        self.plans += 1
        start = self.game.save_state()
        pw, ph = self.game.player.w, self.game.player.h
        table = self._unseen_table()
        root = self._key(start)
        heap, tie = [(0, 0, root)], 1
        parent = {root: None}
        state_of = {root: start}
        best = None
        new = pops = 0
        sy = start.player_y
        while heap and new < budget and pops < 200_000:
            cost, _, key = heapq.heappop(heap)
            pops += 1
            state = state_of[key]
            if goal == 'explore' and key != root:
                gain = self._gain(table, state.player_x + pw / 2, state.player_y + ph / 2)
                if gain >= self.min_gain:
                    return self._path(parent, key)
                score = gain - self.up_bias * (state.player_y - sy) / TILE_SIZE
                if gain and (best is None or score > best[0]):
                    best = (score, key)
            edges, was_new = self._edges(key, state, fresh=key == root)
            new += was_new
            for e in edges:
                if self.fair and self._count(table, *e.box):
                    continue                  # would sweep tiles not seen yet
                s = e.state
                if s.won and goal in ('gem', 'door'):
                    return self._path(parent, key) + [e]
                if s.won:
                    continue
                if s.gem_collected and not state.gem_collected and goal in ('gem', 'explore'):
                    return self._path(parent, key) + [e]
                if e.child in parent:
                    continue
                parent[e.child] = (key, e)
                state_of[e.child] = s
                heapq.heappush(heap, (cost + len(e.actions), tie, e.child))
                tie += 1
        return None if best is None else self._path(parent, best[1])

    @staticmethod
    def _path(parent, key):
        path = []
        while parent[key] is not None:
            key, e = parent[key]
            path.append(e)
        return path[::-1]

    # -- episode ------------------------------------------------------------------
    def _follow(self, path):
        """Execute edges while the real state still matches the plan. Edges past
        the first were simulated from another state of the same node, so each is
        re-simulated from the real state first; a different landing stops the
        walk and the caller replans."""
        g = self.game
        for i, e in enumerate(path):
            if i:
                self.sim.load_state(g.save_state())
                for a in e.actions:
                    self.sim.step(a)
                    if self.sim.is_done:
                        break
                s = self.sim.save_state()
                if not (self.sim.is_won or (not self.sim.is_done and s.grounded and
                        abs(s.player_x - e.state.player_x) <= 1 and
                        s.player_y == e.state.player_y)):
                    self.replans += 1
                    return False
            if self._execute(e.actions):
                return True
            self._look()
        return True

    def _execute(self, frames):
        """Play engine frames on the real game; True once the episode ended."""
        g = self.game
        for n, a in enumerate(frames):
            had = g.has_gem
            g.step(a)
            if g.has_gem and not had:
                self.gem_step = g.step_count
            if n % 4 == 3 or g.is_done:
                self._look()
            if g.is_done:
                return True
        return False

    def run(self, max_plans=3000):
        g = self.game
        while not g.is_done and self.plans < max_plans:
            if g.has_gem:
                goal = 'door' if self.door_known else 'explore'
            else:
                goal = 'gem' if self.gem_known else 'explore'
            path, budget = None, self.budget
            for _ in range(5):       # far frontiers: grow the cached graph and retry
                path = self._plan(goal, budget)
                if path:
                    break
                budget *= 2
            if not path and goal != 'explore':
                path = self._plan('explore', self.budget)   # no seen route yet: look further
            if not path:
                break
            self._follow(path)
        outcome = ('won' if g.is_won else 'timeout' if g.is_timeout
                   else 'dead' if g.is_dead else 'stuck')
        return dict(outcome=outcome, steps=g.step_count, max_steps=g.max_steps,
                    gem_step=self.gem_step, plans=self.plans, nodes=self.nodes,
                    replans=self.replans, seen=float(self.seen.mean()))


def _play(job):
    preset, k, opts = job
    if preset == 'builtin':
        from rl.env import BUILTIN_LEVELS
        level = Level.from_json(BUILTIN_LEVELS[k % len(BUILTIN_LEVELS)])
    else:
        from pcg import ALL_PRESETS, LevelDistribution
        from rl.ppo import TEST_START_SEED
        level = LevelDistribution(ALL_PRESETS[preset], TEST_START_SEED, 1000).get(k)
    t = time.time()
    result = Explorer(level, **opts).run()
    return dict(level=k, seconds=round(time.time() - t, 1), **result)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--preset', default='huge', help="a pcg preset or 'builtin'")
    ap.add_argument('--levels', type=int, default=200)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--budget', type=int, default=400, help='new nodes expanded per plan')
    ap.add_argument('--min-gain', type=int, default=150, help='unseen tiles that make a frontier')
    ap.add_argument('--up-bias', type=float, default=0.0,
                    help='prefer higher landings when no frontier is in reach')
    ap.add_argument('--unfair', action='store_true',
                    help='frame-level moves through unseen geometry (optimistic ceiling)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    opts = dict(budget=a.budget, min_gain=a.min_gain, up_bias=a.up_bias, fair=not a.unfair)
    n = 9 if a.preset == 'builtin' and a.levels > 9 else a.levels
    jobs = [(a.preset, k, opts) for k in range(n)]
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(_play, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(preset=a.preset, options=opts, results=results), indent=1))
    counts = {}
    for r in results:
        counts[r['outcome']] = counts.get(r['outcome'], 0) + 1
    won = [r for r in results if r['outcome'] == 'won']
    used = round(float(np.median([r['steps'] / r['max_steps'] for r in won])), 2) if won else '-'
    print(a.preset, counts, f'wins {len(won)}/{len(results)}', 'median time used', used, flush=True)


if __name__ == '__main__':
    main()
