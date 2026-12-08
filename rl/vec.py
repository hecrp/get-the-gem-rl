"""Vectorised environments: built without PyTorch, steppable in worker processes.

``make_env`` builds one environment (``GemEnv`` + place channels + optional
demonstration starts) from the run's arguments; it lives here, away from
``rl.ppo``, so worker processes never import PyTorch.

``GroupedVecEnv`` splits ``n`` environments over ``workers`` processes; each
worker steps its share sequentially with a Gymnasium ``SyncVectorEnv``
(SAME_STEP autoreset) and the parent concatenates the results. Observations,
rewards, flags and infos (including ``final_obs``/``final_info``) have the same
layout as one ``SyncVectorEnv`` over all ``n`` environments, and environment
``i`` is seeded exactly as there (``seed + i``), so trajectories are identical.
"""
from __future__ import annotations

import multiprocessing as mp
import traceback
from functools import partial

import gymnasium as gym
import numpy as np


def make_env(args, source, index=0, demos=None, safety=False, replay=None):
    from .env import GemEnv
    from .places import wrap_places
    env = GemEnv(levels=source, frame_skip=args.frame_skip,
                 terminal_clock=getattr(args, 'terminal_clock', False),
                 respawn='room' if getattr(args, 'room_respawn', False) else (
                     'start' if getattr(args, 'start_respawn', False) else None),
                 bounded_goal=getattr(args, 'bounded_goal', False),
                 coarse_view=getattr(args, 'coarse_view', False),
                 mover_view=getattr(args, 'mover_view', False),
                 enemy_ahead=getattr(args, 'enemy_ahead', False),
                 gem_reward=args.gem_reward, death_penalty=args.death_penalty,
                 win_reward=getattr(args, 'win_reward', 1.0),
                 step_penalty=args.step_penalty, goal_vector=not args.no_goal_vector,
                 distance_shaping=args.distance_shaping,
                 shaping_gamma=args.gamma if getattr(args, 'discounted_shaping', False) else None)
    if getattr(args, 'risk_dial', 0):           # one network, several play styles (rl.risk_dial)
        from .risk_dial import RiskDial
        env = RiskDial(env, args.risk_dial, args.risk_dial_values, seed=[args.seed, index, 11],
                       fixed=getattr(args, 'risk_dial_fixed', None))
    env = wrap_places(env, vars(args))
    if demos:
        from .demo_start import DemoStart
        env = DemoStart(env, demos, args.demo_start_prob, seed=[args.seed, index], levels=source)
    if safety:                                  # fatal-action labels (rl.safety)
        from .safety import SafetyLabels
        env = SafetyLabels(env, args.safety_horizon)
    if replay is not None:                      # demonstrations for an imitation loss
        from .demo_start import DemoReplay
        env = DemoReplay(env, replay or None, seed=[args.seed, index, 7], levels=source)
    return env


def sync_vector(fns):
    return gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def _worker(pipe, fns):
    try:
        envs = sync_vector(fns)
        pipe.send(('ok', (envs.single_observation_space, envs.single_action_space)))
        while True:
            cmd, data = pipe.recv()
            if cmd == 'reset':
                result = envs.reset(**data)
            elif cmd == 'step':
                result = envs.step(data)
            elif cmd == 'call':
                name, a, kw = data
                result = envs.call(name, *a, **kw)
            elif cmd == 'close':
                envs.close()
                pipe.send(('ok', None))
                return
            else:
                raise ValueError(cmd)
            pipe.send(('ok', result))
    except (KeyboardInterrupt, EOFError):
        return
    except Exception:            # report to the parent instead of hanging it
        pipe.send(('error', traceback.format_exc()))


def _filler(value, n):
    if isinstance(value, dict):
        return {k: _filler(v, n) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return np.full((n, *value.shape[1:]), None, dtype=object)
        return np.zeros((n, *value.shape[1:]), dtype=value.dtype)
    return value


def merge(parts, sizes):
    """Concatenate per-worker values (arrays, dicts of arrays, nested infos)."""
    first = next((p for p in parts if p is not None), None)
    if isinstance(first, dict) or all(isinstance(p, dict) for p in parts):
        keys = []
        for p in parts:
            for k in p:
                if k not in keys:
                    keys.append(k)
        out = {}
        for k in keys:
            sample = next(p[k] for p in parts if k in p)
            out[k] = merge([p[k] if k in p else _filler(sample, n) for p, n in zip(parts, sizes)], sizes)
        return out
    if isinstance(first, np.ndarray):
        return np.concatenate(parts)
    if isinstance(first, (tuple, list)):
        return [x for p in parts for x in p]
    return np.concatenate([np.asarray(p) for p in parts])


def split(n, workers, groups=()):
    """Contiguous ``(start, stop)`` slices of ``range(n)`` for ``workers``
    processes; no slice crosses a boundary in ``groups`` (environments whose
    infos have different structures, e.g. two generators, cannot share a
    ``SyncVectorEnv``)."""
    edges = [0, *sorted(g for g in set(groups) if 0 < g < n), n]
    sizes = [b - a for a, b in zip(edges[:-1], edges[1:])]
    workers = max(len(sizes), min(workers, n))
    share = [max(1, round(workers * k / n)) for k in sizes]
    while sum(share) > workers:
        share[max(range(len(share)), key=lambda i: (share[i] > 1, share[i] / sizes[i]))] -= 1
    while sum(share) < workers:
        i = max(range(len(share)), key=lambda i: sizes[i] / share[i])
        if share[i] >= sizes[i]:
            break
        share[i] += 1
    slices = []
    for (a, b), w in zip(zip(edges[:-1], edges[1:]), share):
        bounds = np.linspace(a, b, min(w, b - a) + 1).round().astype(int)
        slices += [(int(x), int(y)) for x, y in zip(bounds[:-1], bounds[1:])]
    return slices


class GroupedVecEnv(gym.vector.VectorEnv):
    def __init__(self, fns, workers, groups=()):
        n = len(fns)
        self.slices = split(n, workers, groups)
        self.sizes = [b - a for a, b in self.slices]
        ctx = mp.get_context('spawn')
        self.pipes, self.procs = [], []
        for a, b in self.slices:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, fns[a:b]), daemon=True)
            proc.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(proc)
        spaces = self._gather()
        self.single_observation_space, self.single_action_space = spaces[0]
        self.num_envs = n
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, n)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, n)
        self.closed = False

    def _gather(self):
        out = []
        for pipe in self.pipes:
            status, value = pipe.recv()
            if status != 'ok':
                self.close(terminate=True)
                raise RuntimeError(f'environment worker failed:\n{value}')
            out.append(value)
        return out

    def reset(self, *, seed=None, options=None):
        for (a, b), pipe in zip(self.slices, self.pipes):
            s = None if seed is None else (seed + a if isinstance(seed, int) else list(seed[a:b]))
            pipe.send(('reset', dict(seed=s, options=options)))
        parts = self._gather()
        return merge([p[0] for p in parts], self.sizes), merge([p[1] for p in parts], self.sizes)

    def step(self, actions):
        actions = np.asarray(actions)
        for (a, b), pipe in zip(self.slices, self.pipes):
            pipe.send(('step', actions[a:b]))
        parts = self._gather()
        obs, rew, term, trunc, info = zip(*parts)
        return (merge(list(obs), self.sizes), np.concatenate(rew), np.concatenate(term),
                np.concatenate(trunc), merge(list(info), self.sizes))

    def call(self, name, *args, **kwargs):
        for pipe in self.pipes:
            pipe.send(('call', (name, args, kwargs)))
        return tuple(x for part in self._gather() for x in part)

    def close(self, terminate=False):
        if getattr(self, 'closed', False):
            return
        self.closed = True
        for pipe, proc in zip(self.pipes, self.procs):
            try:
                if not terminate:
                    pipe.send(('close', None))
                    pipe.recv()
            except (BrokenPipeError, EOFError, OSError):
                pass
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()


def secondary_count(n, args):
    """How many of ``n`` training environments play the ``--mix-preset``."""
    k = getattr(args, 'mix_envs', None)
    return n // 2 if k is None else k


def vector_env(levels, n, args, *, secondary=None, demos=None, workers=0, safety=False,
               replay=None, replay_envs=0):
    """``n`` environments over ``levels``, the first ``secondary_count`` over
    ``secondary`` if given (half by default): in-process when ``workers`` is 0,
    else spread over ``workers`` processes. With ``replay`` (a list of
    demonstrations) the last ``replay_envs`` environments play them
    (``rl.demo_start.DemoReplay``) and the others report ``demo_action = -1``."""
    sources = [levels] * n
    groups = ()
    if secondary is not None:
        k = secondary_count(n, args)
        sources[:k] = [secondary] * k
        groups = (k,)
    plays = [None] * n
    if replay is not None:
        plays = [replay if i >= n - replay_envs else [] for i in range(n)]
    fns = [partial(make_env, args, source, i, demos, safety, plays[i]) for i, source in enumerate(sources)]
    if workers and workers > 1:
        return GroupedVecEnv(fns, workers, groups)
    return sync_vector(fns)
