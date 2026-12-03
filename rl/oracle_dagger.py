"""DAgger with the fair frontier oracle as the teacher.

Behaviour cloning on the oracle's own episodes (``rl.oracle_bc``) copies its
buttons 91 % of the time on held-out levels yet dies on almost every huge map:
the oracle never errs, so the data holds no state the student reaches after a
slip. Here the *student* plays (with probability ``beta`` a decision is the
oracle's instead) and the oracle labels every state it reaches: what it would
press from there, planning from the real state with the map seen along the
student's own trajectory. The labelled episodes are saved in the
``rl.oracle_data`` format (``dagger=1``), to be aggregated with the oracle data
and trained on with ``rl.oracle_bc``.

Labelling replans only when needed: the oracle's plan is kept as a queue of
decisions while the executed buttons match it, every move lands where it was
planned to and each next move, re-simulated from the real state, still lands
there; any mismatch, or a change of goal (gem or door seen, gem picked up),
replans from the current state.

    python -m rl.oracle_dagger --model runs/oracle_bc_v1/bc --preset huge \
        --start-seed 20000000 --levels 300 --beta 0.3 --workers 6 --out runs/oracle_dagger_v1/d1
"""
import argparse
import json
import time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rl.oracle_explorer import Explorer


class Teacher(Explorer):
    """The oracle, following a game driven by someone else, answering
    "what would you press now?"."""

    def __init__(self, game, frame_skip, **kw):
        super().__init__(game.level, game=game, frame_skip=frame_skip, **kw)
        self.queue, self.queue_goal = [], None

    def goal(self):
        g = self.game
        if g.has_gem:
            return 'door' if self.door_known else 'explore'
        return 'gem' if self.gem_known else 'explore'

    def _replan(self, goal):
        self.replans += 1
        path, budget = None, self.budget
        for _ in range(5):
            path = self._plan(goal, budget)
            if path:
                break
            budget *= 2
        if not path and goal != 'explore':
            path = self._plan('explore', self.budget)
        self.queue, self.queue_goal = [], goal
        k = self.frame_skip
        for j, e in enumerate(path or ()):
            n = len(e.actions)
            for i in range(0, n, k):
                self.queue.append((e.actions[i], e.state if i + k >= n else None,
                                   e if i == 0 and j else None))

    def _still_lands(self, e):
        """Moves after a plan's first were simulated from another state of the
        same node: re-simulate from the real state, as ``Explorer._follow`` does."""
        self.sim.load_state(self.game.save_state())
        for a in e.actions:
            self.sim.step(a)
            if self.sim.is_done:
                break
        s = self.sim.save_state()
        return self.sim.is_won or (not self.sim.is_done and s.grounded and
                                   abs(s.player_x - e.state.player_x) <= 1 and
                                   s.player_y == e.state.player_y)

    def label(self):
        """The oracle's next button from the current state, or None if it has no plan."""
        goal = self.goal()
        if not self.queue or goal != self.queue_goal:
            self._replan(goal)
        elif self.queue[0][2] is not None and not self._still_lands(self.queue[0][2]):
            self._replan(goal)
        return self.queue[0][0] if self.queue else None

    def advance(self, action):
        """Call after the game stepped one decision of ``action``."""
        self._look()
        if not self.queue:
            return
        planned, end, _ = self.queue.pop(0)
        if planned != action:
            self.queue = []
        elif end is not None:
            s = self.game.save_state()
            if abs(s.player_x - end.player_x) > 1 or abs(s.player_y - end.player_y) > 1:
                self.queue = []


def load_agent(run):
    run = Path(run)
    config = json.loads((run / 'config.json').read_text())
    weights = torch.load(run / 'model.pt', map_location='cpu', weights_only=True)['model']
    return config, weights


_AGENT = {}


def _init(run):
    torch.set_num_threads(1)
    _AGENT['run'] = run


def _get_agent(grid_shape, vec_dim):
    if 'agent' not in _AGENT:
        from rl.ppo import Agent
        config, weights = load_agent(_AGENT['run'])
        agent = Agent(grid_shape, vec_dim, 6, recurrent=config.get('recurrent', False))
        agent.load_state_dict(weights)
        agent.eval()
        _AGENT['agent'] = agent
    return _AGENT['agent']


@torch.no_grad()
def play(level, args, seed, beta, rng, budget=400, min_gain=150):
    """One student episode labelled by the oracle; returns (arrays, result)."""
    from rl.ppo import make_vec_env
    env = make_vec_env([level], 1, args).envs[0]
    obs, _ = env.reset(seed=seed, options={'level': level})
    game = env.unwrapped.game
    teacher = Teacher(game, env.unwrapped.frame_skip, budget=budget, min_gain=min_gain)
    agent = _get_agent(obs['grid'].shape, obs['vec'].shape[0])
    grids, vecs, acts = [], [], []
    agree = oracle_moves = decisions = 0
    while True:
        lab = teacher.label()
        g = torch.as_tensor(obs['grid'][None])
        v = torch.as_tensor(obs['vec'][None])
        z, _ = agent.step_features(g, v)
        probs = torch.softmax(agent.actor(z)[0], 0).numpy().astype(np.float64)
        student = int(rng.choice(6, p=probs / probs.sum()))
        if lab is not None:
            grids.append(obs['grid'])
            vecs.append(obs['vec'])
            acts.append(lab)
            agree += student == lab
        a = student
        if lab is not None and rng.random() < beta:
            a, oracle_moves = lab, oracle_moves + 1
        obs, _, term, trunc, _ = env.step(a)
        teacher.advance(a)
        decisions += 1
        if term or trunc:
            break
    outcome = ('won' if game.is_won else 'timeout' if game.is_timeout
               else 'dead' if game.is_dead else 'stuck')
    arrays = dict(grid=np.asarray(grids, np.uint8).reshape(-1, *obs['grid'].shape),
                  vec=np.asarray(vecs, np.float32).reshape(-1, obs['vec'].shape[0]),
                  action=np.asarray(acts, np.int8))
    result = dict(outcome=outcome, decisions=decisions, labels=len(acts),
                  agree=round(agree / max(len(acts), 1), 3), oracle_moves=oracle_moves,
                  replans=teacher.replans, gem=bool(game.has_gem))
    return arrays, result


def _job(job):
    config, preset, seed, beta, out = job
    from pcg import ALL_PRESETS, LevelDistribution
    args = Namespace(**json.loads(Path(config).read_text()))
    level = LevelDistribution(ALL_PRESETS[preset], seed, 1).get(0)
    t = time.time()
    rng = np.random.default_rng(seed)
    arrays, result = play(level, args, seed % (2 ** 31), beta, rng)
    np.savez_compressed(Path(out) / f'{preset}_{seed}.npz', **arrays,
                        outcome=result['outcome'], seed=seed, dagger=1)
    return dict(seed=seed, seconds=round(time.time() - t, 1), **result)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', required=True, help='run folder of the student (config.json + model.pt)')
    ap.add_argument('--preset', default='huge')
    ap.add_argument('--start-seed', type=int, default=20_000_000)
    ap.add_argument('--levels', type=int, default=100)
    ap.add_argument('--beta', type=float, default=0.0, help="probability a decision is the oracle's")
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = str(Path(a.model) / 'config.json')
    jobs = [(config, a.preset, a.start_seed + i, a.beta, str(out)) for i in range(a.levels)
            if not (out / f'{a.preset}_{a.start_seed + i}.npz').exists()]
    log = (out / 'log.jsonl').open('a')
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.model,)) as pool:
        for r in pool.map(_job, jobs):
            log.write(json.dumps(r) + '\n')
            log.flush()
            print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
