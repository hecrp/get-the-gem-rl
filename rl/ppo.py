"""PPO baseline for GemEnv (single file, CleanRL style).

A small CNN reads the egocentric tile grid, an MLP reads the feature vector,
and both feed a shared actor-critic head. Truncated episodes (timeouts) are
bootstrapped from the value of their final observation.

    # built-in levels 1-6, gem pickup bonus
    python -m rl.ppo --levels 1-6 --gem-reward 0.5 --total-steps 2000000

    # generalisation: train on 200 generated levels, evaluate on unseen seeds
    python -m rl.ppo --preset tiny --num-levels 200 --total-steps 5000000

Writes ``runs/<name>/{config.json, progress.csv, eval.json, model.pt}``, plus
``status.json`` (state, heartbeat, progress) and ``metrics.jsonl`` (the
``progress.csv`` columns and a few more), which older readers ignore. Opt-in:
``--ckpt-every`` (resumable checkpoints), ``--replay-every`` (numbered replays
of the current policy, see ``rl.rollout``), ``--resume`` and ``--group``.
SIGTERM/SIGINT stop cleanly after the current update: checkpoint, ``model.pt``,
a partial ``eval.json`` and ``state: "stopped"``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from game.replay_store import append_jsonl, atomic_write_json
from pcg import ALL_PRESETS as PRESETS, PRESETS_V2, LevelDistribution

from .env import GRID_CHANNELS, VEC_FIELDS, GemEnv, grid_shape as observation_grid_shape
from .places import wrap_places
from .rnd import RND

ROOT = Path(__file__).resolve().parents[1]
TEST_START_SEED = 1_000_000          # [0, 1e6) train, [1e6, 2e6) test


# -- model ---------------------------------------------------------------------

def _init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(self, grid_shape, vec_dim, n_actions, hidden=256, *,
                 recurrent=False, compact=False):
        super().__init__()
        c, h, w = grid_shape
        if compact:
            self.cnn = nn.Sequential(
                _init(nn.Conv2d(c, 8, 3, stride=2, padding=1)), nn.ReLU(),
                _init(nn.Conv2d(8, 16, 3, stride=2, padding=1)), nn.ReLU(), nn.Flatten())
            hidden = 96
        else:
            self.cnn = nn.Sequential(
                _init(nn.Conv2d(c, 32, 3, padding=1)), nn.ReLU(),
                _init(nn.Conv2d(32, 64, 3, stride=2, padding=1)), nn.ReLU(),
                _init(nn.Conv2d(64, 64, 3, stride=2, padding=1)), nn.ReLU(),
                nn.Flatten())
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, c, h, w)).shape[1]
        self.vec = nn.Sequential(_init(nn.Linear(vec_dim, 64)), nn.ReLU())
        self.body = nn.Sequential(_init(nn.Linear(n_flat + 64, hidden)), nn.ReLU())
        self.actor = _init(nn.Linear(hidden, n_actions), std=0.01)
        self.critic = _init(nn.Linear(hidden, 1), std=1.0)
        with torch.random.fork_rng(devices=[]):
            self.memory = nn.GRU(hidden, hidden) if recurrent else None

    def initialise_from(self, weights, insert_at=None, insert=0):
        """Load weights; input channels the source lacks (coarse view, explored
        map) get zero weight, so the policy's logits and values start unchanged.
        `insert` zero channels go at index `insert_at` (a coarse view sits
        between the local channels and the place channels); the rest are appended."""
        kernel = weights['cnn.0.weight']
        if insert:
            pad = kernel.new_zeros(kernel.shape[0], insert, *kernel.shape[2:])
            kernel = torch.cat((kernel[:, :insert_at], pad, kernel[:, insert_at:]), dim=1)
            weights = {**weights, 'cnn.0.weight': kernel}
        extra = self.cnn[0].in_channels - kernel.shape[1]
        if extra > 0:   # new input channels (coarse view, explored map) start with zero weight
            pad = kernel.new_zeros(kernel.shape[0], extra, *kernel.shape[2:])
            weights = {**weights, 'cnn.0.weight': torch.cat((kernel, pad), dim=1)}
        if self.memory is not None and not any(k.startswith('memory.') for k in weights):
            # A feed-forward source: zero the GRU's candidate block so its state
            # stays 0 (and the residual context adds nothing) until training
            # moves the input weights, which still receive gradient.
            h = self.memory.hidden_size
            with torch.no_grad():
                for name in ('weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0'):
                    getattr(self.memory, name)[2 * h:].zero_()
            weights = {**weights, **{f'memory.{k}': v for k, v in self.memory.state_dict().items()}}
        self.load_state_dict(weights)

    def _features(self, grid, vec):
        return self.body(torch.cat([self.cnn(grid.float()), self.vec(vec)], dim=1))

    def value(self, grid, vec):
        z, _ = self.step_features(grid, vec)
        return self.critic(z).squeeze(-1)

    def act(self, grid, vec, action=None, greedy=False, detach_critic=False):
        z, _ = self.step_features(grid, vec)
        return self.action_value(z, action, greedy, detach_critic)

    def initial_memory(self, n):
        return None if self.memory is None else self.actor.weight.new_zeros(n, self.memory.hidden_size)

    def step_features(self, grid, vec, memory=None):
        z = self._features(grid, vec)
        if self.memory is None:
            return z, None
        if memory is None:
            memory = self.initial_memory(len(z))
        context, memory = self.memory(z.unsqueeze(0), memory.unsqueeze(0))
        return z + context[0], memory[0]

    def sequence_features(self, grid, vec, memory, resets):
        """Unroll time-major chunks and clear history at episode boundaries."""
        t, n = grid.shape[:2]
        z = self._features(grid.flatten(0, 1), vec.flatten(0, 1)).reshape(t, n, -1)
        boundaries = resets[1:].any(dim=1).nonzero().flatten().add(1).tolist()
        boundaries = [0, *boundaries, t]
        memory = memory.unsqueeze(0)
        outputs = []
        for start, stop in zip(boundaries, boundaries[1:]):
            mask = resets[start].to(z.device).view(1, n, 1)
            memory = memory.masked_fill(mask, 0)
            context, memory = self.memory(z[start:stop], memory)
            outputs.append(context)
        return z + torch.cat(outputs)

    def action_value(self, z, action=None, greedy=False, detach_critic=False):
        dist = Categorical(logits=self.actor(z), validate_args=False)
        if action is None:
            action = dist.probs.argmax(-1) if greedy else dist.sample()
        value = self.critic(z.detach() if detach_critic else z)
        return action, dist.log_prob(action), dist.entropy(), value.squeeze(-1)


# -- environments --------------------------------------------------------------

def _parse_levels(text):
    out = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


class DoorLayoutSampler:
    """Reweight realized v2 layouts for training; preserve geometry, clock and map refs."""

    def __init__(self, source, route_fraction):
        self.source = source
        self.route_fraction = route_fraction
        self.last_ref = None
        self.route_count = 0
        self.total_count = 0

    def sample(self, rng):
        want_route = rng.random() < self.route_fraction
        for _ in range(128):
            level = self.source.sample(rng)
            route = level.metadata['door_waypoint'] > 0
            if route == want_route:
                self.last_ref = self.source.last_ref
                self.total_count += 1
                self.route_count += int(route)
                return level
        raise RuntimeError(f'No matching v2 level found in 128 draws (route={want_route})')


def level_source(args, test=False):
    """Built-in level list, or a pcg LevelDistribution (train or test seeds)."""
    if args.preset is None:
        return _parse_levels(args.levels)
    if test:
        return LevelDistribution(PRESETS[args.preset], TEST_START_SEED, args.eval_levels)
    if getattr(args, 'level_cache', None):
        # Same seeds, levels and refs as LevelDistribution, without generating them.
        from pcg.level_cache import CachedLevelDistribution
        return CachedLevelDistribution(PRESETS[args.preset], args.start_seed, args.num_levels,
                                       path=args.level_cache)
    return LevelDistribution(PRESETS[args.preset], args.start_seed, args.num_levels)


def safety_weight(args, steps_done):
    """Weight of the safety loss after ``steps_done`` env steps: ``--safety-coef``,
    annealed linearly to 0 over ``--safety-steps`` when that is set."""
    coef = getattr(args, 'safety_coef', 0.0)
    span = getattr(args, 'safety_steps', 0)
    return coef * max(0.0, 1.0 - steps_done / span) if span else coef


def demo_bc_weight(args, steps_done):
    """Weight of the imitation loss after ``steps_done`` env steps: ``--demo-bc-coef``,
    annealed linearly to 0 over ``--demo-bc-steps`` when that is set."""
    coef = getattr(args, 'demo_bc_coef', 0.0) if getattr(args, 'demo_bc', None) else 0.0
    span = getattr(args, 'demo_bc_steps', 0)
    return coef * max(0.0, 1.0 - steps_done / span) if span else coef


def make_vec_env(levels, n, args, *, secondary=None, demos=None, workers=0, safety=False,
                 replay=None, replay_envs=0):
    """``n`` environments (see ``rl.vec``); ``workers`` > 1 steps them in that many
    processes; ``safety`` adds fatal-action labels (``rl.safety``) to the infos;
    ``replay`` demonstrations are played in the last ``replay_envs`` of them."""
    from .vec import vector_env
    return vector_env(levels, n, args, secondary=secondary, demos=demos, workers=workers,
                      safety=safety, replay=replay, replay_envs=replay_envs)


def to_tensors(obs, device):
    return (torch.as_tensor(obs['grid'], device=device),
            torch.as_tensor(obs['vec'], device=device))


def final_obs_at(final_obs, i):
    """The final observation of sub-env ``i`` (Gymnasium may batch it as a dict
    of arrays or as an object array of dicts)."""
    if isinstance(final_obs, dict):
        return {k: v[i] for k, v in final_obs.items()}
    return final_obs[i]


def transition_grids(obs, info, done):
    """Recover the final views before SAME_STEP replaces them with reset views."""
    grids = obs['grid'].copy()
    for i in np.flatnonzero(done):
        grids[i] = final_obs_at(info['final_obs'], i)['grid']
    return grids


def gem_events(info, done):
    events = info['gem_collected_event'].copy()
    if done.any():
        events[done] = info['final_info']['gem_collected_event'][done]
    return events


# -- evaluation ----------------------------------------------------------------

@torch.no_grad()
def evaluate(agent, levels, episodes, args, device, greedy=False, seed=12345):
    """Success rate over ``episodes`` episodes on ``levels`` (vectorised).

    Each env plays a fixed quota of episodes and every one counts, so long
    episodes are not under-represented (taking the first ``episodes`` to
    finish would favour short wins and quick deaths). With a fixed ``seed``
    every evaluation sees the same levels."""
    n = min(args.eval_envs, episodes)
    quota = np.full(n, episodes // n)
    quota[:episodes % n] += 1
    envs = make_vec_env(levels, n, args)
    obs, _ = envs.reset(seed=seed)
    wins, gems, returns = [], [], []
    ep_ret = np.zeros(n)
    memory = agent.initial_memory(n)
    while quota.any():
        g, v = to_tensors(obs, device)
        z, memory = agent.step_features(g, v, memory)
        action, *_ = agent.action_value(z, greedy=greedy)
        obs, reward, term, trunc, info = envs.step(action.cpu().numpy())
        if memory is not None:
            memory.masked_fill_(torch.as_tensor(term | trunc, device=device)[:, None], 0)
        ep_ret += reward
        for i in np.flatnonzero(term | trunc):
            if quota[i]:
                fi = info['final_info']
                wins.append(bool(fi['is_success'][i]))
                gems.append(bool(fi['has_gem'][i]))
                returns.append(ep_ret[i])
                quota[i] -= 1
            ep_ret[i] = 0.0
    envs.close()
    return {'episodes': episodes, 'success_rate': float(np.mean(wins)),
            'gem_rate': float(np.mean(gems)), 'mean_return': float(np.mean(returns))}


def evaluate_all(agent, args, device):
    """Per built-in level, or train seeds vs held-out test seeds for pcg."""
    out = {}
    for greedy in (False, True):
        key = 'greedy' if greedy else 'sampled'
        if args.preset is None:
            out[key] = {str(n): evaluate(agent, [n], args.eval_episodes, args, device, greedy)
                        for n in _parse_levels(args.levels)}
        else:
            out[key] = {
                'train': evaluate(agent, level_source(args), args.eval_episodes, args,
                                  device, greedy),
                'test': evaluate(agent, level_source(args, test=True), args.eval_episodes,
                                 args, device, greedy),
            }
    return out


# -- training ------------------------------------------------------------------

def compute_gae(rewards, dones, values, next_value, gamma, lam):
    """Generalised advantage estimates, shape (T, N).

    ``dones[t]`` marks that the episode ended *at* step t (Gymnasium same-step
    autoreset), so the value that follows belongs to a new episode and is not
    bootstrapped. Time-limit bootstrapping is already folded into ``rewards``.
    """
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        nv = next_value if t == T - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * nv * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_argument_group('levels')
    src.add_argument('--levels', default='1-6', help='built-in levels, e.g. 1-6')
    src.add_argument('--preset', default=None, help='pcg preset; overrides --levels')
    src.add_argument('--mix-preset', choices=tuple(PRESETS),
                     help='allocate half the training environments to a second preset')
    src.add_argument('--mix-envs', type=int, default=None,
                     help='how many training environments play --mix-preset (default: half)')
    src.add_argument('--plr', action='store_true',
                     help='prioritised level replay over the finite training set (rl.plr)')
    src.add_argument('--plr-replay-prob', type=float, default=0.5)
    src.add_argument('--plr-beta', type=float, default=0.3, help='rank temperature')
    src.add_argument('--plr-rho', type=float, default=0.3, help='staleness weight')
    src.add_argument('--plr-warmup', type=int, default=200, help='levels scored before replay starts')
    src.add_argument('--start-seed', type=int, default=0)
    src.add_argument('--num-levels', type=int, default=200, help='0 = unbounded')
    src.add_argument('--level-cache', metavar='FILE', default=None,
                     help='pre-generated training levels (pcg.level_cache) covering the seed range')
    src.add_argument('--mix-level-cache', metavar='FILE', default=None,
                     help='pre-generated levels of --mix-preset over the same seed range')
    src.add_argument('--train-route-fraction', type=float, default=None,
                     help='sample this fraction of training episodes with a realized route door (unbounded v2)')
    env = ap.add_argument_group('environment')
    env.add_argument('--start-curriculum', action='store_true',
                     help='mix normal training starts with progressively earlier route ledges')
    env.add_argument('--bounded-goal', action='store_true',
                     help='preserve bearing while bounding distant goal offsets to one screen')
    env.add_argument('--coarse-view', action='store_true',
                     help='append a second grid with 4x4 tiles per cell')
    env.add_argument('--frame-skip', type=int, default=4)
    env.add_argument('--terminal-clock', action='store_true',
                     help='treat expiry of the in-game clock as a terminal loss for value targets')
    env.add_argument('--win-reward', type=float, default=1.0)
    env.add_argument('--gem-reward', type=float, default=0.5)
    env.add_argument('--death-penalty', type=float, default=0.0)
    env.add_argument('--mover-view', action='store_true',
                     help='four more grid channels: enemies and lifts now and soon (rl.env MOVER_CHANNELS)')
    env.add_argument('--enemy-ahead', action='store_true',
                     help='with --mover-view, enemies further ahead in time (rl.env ENEMY_AHEAD)')
    env.add_argument('--room-respawn', action='store_true',
                     help='in room-chain levels a death puts the player back at its room entry (same clock)')
    env.add_argument('--start-respawn', action='store_true',
                     help='a death puts the player back at the spawn with the gem in place (same clock)')
    env.add_argument('--step-penalty', type=float, default=0.0)
    env.add_argument('--risk-dial', type=float, default=0.0, metavar='MAX',
                     help='each episode draws a dial d from --risk-dial-values; a death costs d * MAX '
                          'and the agent sees d (rl.risk_dial; needs --no-goal-vector)')
    env.add_argument('--risk-dial-values', type=float, nargs='+', default=[0.0, 0.25, 0.5, 0.75, 1.0])
    env.add_argument('--distance-shaping', type=float, default=0.0,
                     help='potential-based shaping coefficient (0 = off)')
    env.add_argument('--discounted-shaping', action='store_true',
                     help='use PPO gamma and zero terminal potential for distance shaping')
    env.add_argument('--no-goal-vector', action='store_true')
    ppo = ap.add_argument_group('ppo')
    ppo.add_argument('--compact-encoder', action='store_true',
                     help='use a smaller visual encoder for CPU experiments')
    ppo.add_argument('--recurrent', action='store_true', help='add a GRU with per-episode memory')
    ppo.add_argument('--rnd-coef', type=float, default=0.,
                     help='weight of the observation-based curiosity advantage (0 = off)')
    ppo.add_argument('--rnd-gamma', type=float, default=.99,
                     help='discount of the continuing curiosity reward')
    ppo.add_argument('--sequence-length', type=int, default=16,
                     help='recurrent training chunk length')
    ppo.add_argument('--detach-critic', action='store_true',
                     help='let only the actor and entropy losses update the shared encoder')
    ppo.add_argument('--place-coef', type=float, default=0.,
                     help='episodic bonus for each newly visited world region (0 = off)')
    ppo.add_argument('--place-cell', type=int, default=32, help='region size in pixels')
    ppo.add_argument('--height-coef', type=float, default=0.,
                     help='bonus per new place-cell band climbed above the episode record (0 = off)')
    ppo.add_argument('--lifelong-cap', type=float, default=0.,
                     help='max multiplier of the place bonus for rarely reached displacements '
                          'from spawn, counted over the whole run (0 = off)')
    ppo.add_argument('--odometry', action='store_true',
                     help='append the displacement from spawn to the vector observation')
    ppo.add_argument('--observed-goal-memory', action='store_true',
                     help='fill blind goal offsets from past sightings and odometry')
    ppo.add_argument('--breadcrumbs', action='store_true',
                     help='add a grid channel marking regions visited this episode')
    ppo.add_argument('--explore-map', action='store_true',
                     help='two coarse channels: cells visited this episode and outside the world')
    ppo.add_argument('--map-cell', type=int, default=64, help='explored-map cell size in pixels')
    ppo.add_argument('--landmarks', action='store_true',
                     help='with --explore-map: two more channels marking where the door and '
                          'the gem have been seen this episode')
    ppo.add_argument('--place-after-gem', type=float, default=1.0,
                     help='multiplier of the place bonus once the gem is held (1 = unchanged)')
    ppo.add_argument('--demo-starts', metavar='DIR', default=None,
                     help='folder of planner demonstrations (rl.demo_start); some training episodes '
                          'start part-way through one')
    ppo.add_argument('--demo-start-prob', type=float, default=0.5,
                     help='probability a training reset starts from a demonstration state')
    ppo.add_argument('--demo-bc', metavar='DIR', default=None, nargs='+',
                     help='folders of winning demonstrations (rl.demo_start format, e.g. from '
                          'rl.route_planner): --demo-bc-envs environments play them instead of the '
                          'policy, and a cross-entropy loss trains the policy to press their buttons')
    ppo.add_argument('--demo-bc-envs', type=int, default=4,
                     help='training environments that play demonstrations (their steps are '
                          'left out of the PPO loss and the training statistics)')
    ppo.add_argument('--demo-bc-weights', type=float, nargs='+', default=None, metavar='W',
                     help='share of the replayed demonstrations drawn from each --demo-bc folder '
                          '(default: in proportion to the demonstrations each holds)')
    ppo.add_argument('--demo-bc-coef', type=float, default=0.5, help='weight of the imitation loss')
    ppo.add_argument('--demo-bc-steps', type=int, default=0,
                     help='anneal the imitation weight linearly to 0 over this many env steps '
                          '(0 = constant); the demonstration environments then play the policy')
    ppo.add_argument('--safety-coef', type=float, default=0.0,
                     help='auxiliary loss on simulator-labelled fatal actions (rl.safety); 0 = off')
    ppo.add_argument('--safety-horizon', type=int, default=6,
                     help='decisions an action must leave survivable to count as safe')
    ppo.add_argument('--safety-steps', type=int, default=0,
                     help='anneal the safety weight linearly to 0 over this many env steps (0 = constant)')
    ppo.add_argument('--env-workers', type=int, default=0,
                     help='step the training environments in this many processes (0 = in-process)')
    ppo.add_argument('--total-steps', type=int, default=2_000_000, help='env steps')
    ppo.add_argument('--num-envs', type=int, default=32)
    ppo.add_argument('--num-steps', type=int, default=128, help='rollout length')
    ppo.add_argument('--lr', type=float, default=5e-4)
    ppo.add_argument('--gamma', type=float, default=0.995)
    ppo.add_argument('--gae-lambda', type=float, default=0.95)
    ppo.add_argument('--minibatches', type=int, default=8)
    ppo.add_argument('--epochs', type=int, default=3)
    ppo.add_argument('--clip', type=float, default=0.2)
    ppo.add_argument('--ent-coef', type=float, default=0.01)
    ppo.add_argument('--vf-coef', type=float, default=0.5)
    ppo.add_argument('--max-grad-norm', type=float, default=0.5)
    ppo.add_argument('--kickstart', metavar='MODEL', default=None,
                     help="teacher policy (a feed-forward model.pt): add KL(teacher || agent) "
                          "on the agent's own rollout states to the loss")
    ppo.add_argument('--kickstart-coef', type=float, default=1.0,
                     help='weight of the kickstarting KL at the start')
    ppo.add_argument('--kickstart-steps', type=int, default=0,
                     help='anneal the kickstarting weight linearly to 0 over this many env '
                          'steps (0 = constant)')
    ppo.add_argument('--value-warmup', type=int, default=0,
                     help='first N updates train only the critic head (policy and body '
                          'frozen), e.g. after behaviour cloning left the critic untrained')
    run = ap.add_argument_group('run')
    run.add_argument('--seed', type=int, default=1)
    run.add_argument('--name', default=None)
    run.add_argument('--threads', type=int, default=4)
    run.add_argument('--device', default='auto', help='auto, cpu, mps or cuda')
    run.add_argument('--log-every', type=int, default=10, help='updates')
    run.add_argument('--eval-every', type=int, default=0,
                     help='updates between evaluations (0 = only at the end)')
    run.add_argument('--eval-episodes', type=int, default=64)
    run.add_argument('--eval-envs', type=int, default=16)
    run.add_argument('--eval-levels', type=int, default=1000, help='held-out pcg seeds')
    run.add_argument('--runs-dir', default=None, help='parent of the run folder (default: runs/)')
    run.add_argument('--group', default=None,
                     help='experiment name; runs of a group differ only in --seed')
    obs = ap.add_argument_group('observability (all opt-in)')
    obs.add_argument('--ckpt-every', type=int, default=0,
                     help='updates between resumable checkpoints in ckpt/ (0 = off)')
    obs.add_argument('--ckpt-keep', type=int, default=0,
                     help='keep only the last K checkpoints (0 = keep all) ...')
    obs.add_argument('--ckpt-thin', type=int, default=0,
                     help='... plus one every T updates (0 = none)')
    obs.add_argument('--replay-every', type=int, default=0,
                     help='updates between replay recordings of the current policy (0 = off)')
    obs.add_argument('--replay-n', type=int, default=8,
                     help='replays per recording (half greedy, half sampled)')
    start = ap.add_mutually_exclusive_group()
    start.add_argument('--resume', nargs='?', const='latest', default=None,
                     help='resume the run from CKPT (default: its latest checkpoint)')
    start.add_argument('--init-from', metavar='MODEL', help='initialise a fresh run '
                       'from actor and critic weights in an exported model.pt')
    args = ap.parse_args(argv)
    if args.mix_preset and (not args.preset or args.num_envs < 2):
        ap.error('--mix-preset requires --preset and at least two environments')
    if args.mix_envs is not None and not (args.mix_preset and 0 < args.mix_envs < args.num_envs):
        ap.error('--mix-envs needs --mix-preset and a count between 1 and --num-envs - 1')
    if args.plr and (not args.preset or not args.num_levels or args.train_route_fraction is not None
                     or not 0 <= args.plr_replay_prob <= 1 or args.plr_beta <= 0
                     or not 0 <= args.plr_rho <= 1):
        ap.error('--plr needs a preset with a finite --num-levels and valid PLR parameters')
    if not np.isfinite(args.rnd_coef) or args.rnd_coef < 0 or not 0 <= args.rnd_gamma < 1:
        ap.error('RND requires a finite nonnegative coefficient and discount in [0, 1)')
    if args.demo_bc_weights is not None and (not args.demo_bc or len(args.demo_bc_weights) != len(args.demo_bc)
                                             or min(args.demo_bc_weights) < 0 or not sum(args.demo_bc_weights)):
        ap.error('--demo-bc-weights needs one nonnegative weight per --demo-bc folder, not all zero')
    if args.room_respawn and args.start_respawn:
        ap.error('--room-respawn and --start-respawn are alternatives')
    if args.risk_dial and not args.no_goal_vector:
        ap.error('--risk-dial needs --no-goal-vector (the dial uses a goal-vector slot)')
    if args.observed_goal_memory and not (args.odometry and args.no_goal_vector):
        ap.error('--observed-goal-memory needs --odometry and --no-goal-vector')
    if args.train_route_fraction is not None and (args.preset not in PRESETS_V2 or
            args.num_levels != 0 or not 0 <= args.train_route_fraction <= 1 or args.mix_preset):
        ap.error('--train-route-fraction requires one unbounded v2 preset and a fraction in [0, 1]')
    return args


# Flags that may differ on --resume (operational, not part of the experiment).
RESUME_OVERRIDES = ('total_steps', 'device', 'threads', 'log_every', 'eval_every',
                    'ckpt_every', 'ckpt_keep', 'ckpt_thin', 'replay_every', 'replay_n',
                    'runs_dir', 'eval_episodes', 'eval_envs')


def _explicit_flags(argv) -> set:
    """Destinations given explicitly on the command line (``--flag`` or
    ``--flag=value``), used to tell overrides from defaults on ``--resume``."""
    argv = sys.argv[1:] if argv is None else list(argv)
    return {tok[2:].split('=', 1)[0].replace('-', '_')
            for tok in argv if tok.startswith('--')}


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class StopRequested:
    """SIGTERM/SIGINT set a flag; the loop stops after the current update. A
    second signal falls back to the default behaviour (immediate exit)."""

    def __init__(self):
        self.signal = None
        self._previous = {}

    def install(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self._previous[sig] = signal.signal(sig, self._handler)
            except ValueError:              # not in the main thread
                pass

    def _handler(self, signum, frame):
        if self.signal is not None:
            signal.signal(signum, self._previous.get(signum, signal.SIG_DFL))
            raise KeyboardInterrupt
        self.signal = signum
        print(f'signal {signum}: stopping after the current update', flush=True)

    def restore(self):
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)

    def __bool__(self):
        return self.signal is not None


def _rng_state():
    state = {'torch': torch.get_rng_state(), 'numpy': np.random.get_state()}
    if torch.backends.mps.is_available():
        try:
            state['mps'] = torch.mps.get_rng_state()
        except (AttributeError, RuntimeError):
            pass
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    if 'mps' in state and torch.backends.mps.is_available():
        try:
            torch.mps.set_rng_state(state['mps'])
        except (AttributeError, RuntimeError):
            pass
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def _atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _prune_checkpoints(ckpt_dir: Path, keep: int, thin: int):
    if keep <= 0:
        return
    found = sorted(ckpt_dir.glob('update_*.pt'))
    for path in found[:-keep]:
        u = int(path.stem.split('_')[1])
        if thin and u % thin == 0:
            continue
        path.unlink(missing_ok=True)


def latest_checkpoint(run_dir: Path):
    found = sorted((run_dir / 'ckpt').glob('update_*.pt'))
    return found[-1] if found else None


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _run_name(args):
    return args.name or (f'{args.preset or "levels" + args.levels}'
                         f'_n{args.num_levels if args.preset else ""}_s{args.seed}')


def _replay_refs(args, update, n):
    """Deterministic levels for ``--replay-every``: training levels, plus
    held-out seeds (every other replay) in pcg mode."""
    from .rollout import builtin_ref, preset_refs
    refs = []
    for k in range(n):
        mix = (update * 7919 + k * 104729)
        if args.preset is None:
            nums = _parse_levels(args.levels)
            refs.append(builtin_ref(nums[(update + k) % len(nums)]))
        elif k % 2 == 1:
            refs += preset_refs(args.preset, TEST_START_SEED + mix % max(1, args.eval_levels), 1)
        elif args.num_levels:
            refs += preset_refs(args.preset, args.start_seed + mix % args.num_levels, 1)
        else:
            refs += preset_refs(args.preset, mix % TEST_START_SEED, 1)
    return refs


def _record_policy_replays(agent, cpu_agent, args, update, env_steps, out, runs_root,
                           n, ckpt_rel):
    """Numbered replays of the current policy (CPU copy; private RNG)."""
    from .rollout import Policy, record_replays
    cpu_agent.load_state_dict({k: v.detach().cpu() for k, v in agent.state_dict().items()})
    cpu_agent.eval()
    policy = Policy(cpu_agent, vars(args), str(out / 'model.pt'),
                    {'update': update, 'env_steps': env_steps})
    source = {'kind': 'checkpoint', 'update': update, 'env_steps': env_steps,
              'ckpt': ckpt_rel}
    refs = _replay_refs(args, update, n)
    greedy = [r for k, r in enumerate(refs) if (k // (2 if args.preset else 1)) % 2 == 0]
    sampled = [r for k, r in enumerate(refs) if (k // (2 if args.preset else 1)) % 2 == 1]
    recs = []
    for flag, batch in ((True, greedy), (False, sampled)):
        if batch:
            recs += record_replays(policy, batch, out, runs_root, greedy=flag,
                                   seed=args.seed * 1_000_003 + update, n_envs=len(batch),
                                   source=source, tags=['train-replay'])
    return recs


def train(args):
    explicit = getattr(args, '_explicit', set())
    runs_root = Path(args.runs_dir) if args.runs_dir else ROOT / 'runs'
    resume_ckpt = None
    if args.resume is not None:
        name = _run_name(args)
        run_dir = runs_root / name
        if args.resume == 'latest':
            path = latest_checkpoint(run_dir)
            if path is None:
                raise SystemExit(f'--resume: no checkpoint in {run_dir / "ckpt"}')
        else:
            path = Path(args.resume)
            path = path if path.is_absolute() else run_dir / path
        resume_ckpt = torch.load(path, map_location='cpu', weights_only=False)
        # The experiment is the checkpoint's; only operational flags given
        # explicitly now override it.
        keep = {k: getattr(args, k) for k in ('resume', 'name', 'runs_dir')}
        saved_config = {'terminal_clock': False, 'observed_goal_memory': False, 'train_route_fraction': None,
                        'discounted_shaping': False, 'coarse_view': False, 'init_from': None,
                        'bounded_goal': False, 'start_curriculum': False, 'detach_critic': False, 'mix_preset': None,
                        'recurrent': False, 'compact_encoder': False, 'sequence_length': 16,
                        'mix_envs': None, 'mix_level_cache': None, 'plr': False, 'safety_coef': 0.0, 'safety_horizon': 6,
                        'safety_steps': 0, 'demo_bc': None, 'demo_bc_envs': 4, 'demo_bc_coef': 0.5,
                        'demo_bc_steps': 0, 'demo_bc_weights': None, 'risk_dial': 0.0, 'risk_dial_values': [0.0, 0.25, 0.5, 0.75, 1.0],
                        'rnd_coef': 0., 'rnd_gamma': .99, 'room_respawn': False, 'start_respawn': False, 'mover_view': False, 'enemy_ahead': False,
                        **resume_ckpt['config']}
        for key, value in saved_config.items():
            if key.startswith('_'):
                continue
            if key in RESUME_OVERRIDES and key in explicit:
                continue
            setattr(args, key, value)
        for key, value in keep.items():
            setattr(args, key, value)
        args.name = name
        resumed_from = str(path.relative_to(run_dir)) if path.is_relative_to(run_dir) else str(path)
    else:
        resumed_from = None

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device if args.device != 'auto' else
                          'mps' if torch.backends.mps.is_available() else
                          'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}', flush=True)
    name = _run_name(args)
    out = runs_root / name
    initial_weights = None
    if args.init_from and resume_ckpt is None:
        if out.exists() and any(out.iterdir()):
            raise SystemExit('--init-from needs a fresh output directory; choose another --name')
        initial_weights = torch.load(args.init_from, map_location='cpu', weights_only=True)['model']
    probe = make_vec_env(level_source(args), 1, args)
    grid_shape = probe.single_observation_space['grid'].shape
    vec_dim = probe.single_observation_space['vec'].shape[0]
    probe.close()
    architecture = dict(recurrent=args.recurrent, compact=args.compact_encoder)
    agent = Agent(grid_shape, vec_dim, 6, **architecture).to(device)
    if initial_weights is not None:
        source_config = Path(args.init_from).parent / 'config.json'
        parent_config = json.loads(source_config.read_text()) if source_config.exists() else {}
        source_coarse = parent_config.get('coarse_view', False)
        if (getattr(args, 'observed_goal_memory', False) and parent_config.get('no_goal_vector')
                and not parent_config.get('observed_goal_memory')):
            from .env import GOAL_FIELDS
            # These inputs were always zero for the parent. Preserve its initial logits.
            initial_weights['vec.0.weight'][:, GOAL_FIELDS] = 0
        new_coarse = getattr(args, 'coarse_view', False) and not source_coarse
        new_movers = getattr(args, 'mover_view', False) and not parent_config.get('mover_view', False)
        if new_coarse and new_movers:
            raise SystemExit('--init-from: add the coarse view and the mover view in separate runs')
        new_ahead = getattr(args, 'enemy_ahead', False) and not parent_config.get('enemy_ahead', False)
        if new_movers or new_ahead:  # after the local and coarse views, before the place channels
            from .env import ENEMY_AHEAD, MOVER_CHANNELS
            at = len(GRID_CHANNELS) * (2 if getattr(args, 'coarse_view', False) else 1)
            if not new_movers:
                at += len(MOVER_CHANNELS)
            agent.initialise_from(initial_weights, insert_at=at,
                                  insert=len(MOVER_CHANNELS) * new_movers + len(ENEMY_AHEAD) * new_ahead)
        else:
            agent.initialise_from(initial_weights, insert_at=len(GRID_CHANNELS),
                                  insert=len(GRID_CHANNELS) if new_coarse else 0)
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if not k.startswith('_')}
    (out / 'config.json').write_text(json.dumps(config, indent=2))

    secondary = None
    if args.mix_preset:
        if args.mix_level_cache:
            from pcg.level_cache import CachedLevelDistribution
            secondary = CachedLevelDistribution(PRESETS[args.mix_preset], args.start_seed,
                                                args.num_levels, path=args.mix_level_cache)
        else:
            secondary = LevelDistribution(PRESETS[args.mix_preset], args.start_seed, args.num_levels)
    training_levels = level_source(args)
    if args.train_route_fraction is not None:
        training_levels = DoorLayoutSampler(training_levels, args.train_route_fraction)
    replay = None
    if args.plr:
        from .plr import LevelReplay, ReplayLevels
        from .vec import secondary_count
        training_levels = ReplayLevels(training_levels)
        replay = LevelReplay(len(training_levels), replay_prob=args.plr_replay_prob,
                             beta=args.plr_beta, rho=args.plr_rho, warmup=args.plr_warmup)
        plr_envs = range(secondary_count(args.num_envs, args) if secondary is not None else 0,
                         args.num_envs)
    demos = None
    if getattr(args, 'demo_starts', None):
        from .demo_start import load_demos
        demos = load_demos(args.demo_starts)
        print(f'demo starts: {len(demos)} winning demonstrations, p={args.demo_start_prob}', flush=True)
    safety = getattr(args, 'safety_coef', 0.0) > 0
    bc_demos, bc_envs = None, 0
    if getattr(args, 'demo_bc', None):
        from .demo_start import load_demos
        bc_demos, bc_envs = load_demos(args.demo_bc, getattr(args, 'demo_bc_weights', None)), args.demo_bc_envs
        print(f'demo imitation: {len(bc_demos)} demonstrations in {bc_envs} environments, '
              f'weight {args.demo_bc_coef}', flush=True)
    envs = make_vec_env(training_levels, args.num_envs, args, secondary=secondary, demos=demos,
                        workers=getattr(args, 'env_workers', 0), safety=safety,
                        replay=bc_demos, replay_envs=bc_envs)
    parameters = list(agent.parameters())
    rnd = None
    if args.rnd_coef:
        with torch.random.fork_rng(devices=[]):
            rnd = RND(grid_shape, agent.actor.in_features, args.num_envs, args.rnd_gamma).to(device)
        parameters.extend(rnd.critic.parameters())
        rnd_optim = torch.optim.Adam(rnd.predictor.parameters(), lr=1e-3)
    optim = torch.optim.Adam(parameters, lr=args.lr, eps=1e-5)
    teacher = None
    if getattr(args, 'kickstart', None):
        teacher = Agent(grid_shape, vec_dim, 6).to(device)
        teacher.load_state_dict(torch.load(args.kickstart, map_location='cpu',
                                           weights_only=True)['model'])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    kick_kl = None

    T, N = args.num_steps, args.num_envs
    batch = T * N
    mb = batch // args.minibatches
    seq = args.sequence_length
    if args.recurrent and (seq < 1 or T % seq or (batch // seq) % args.minibatches):
        envs.close()
        raise ValueError('Recurrent PPO needs rollouts divisible by sequence length '
                         'and an equal number of sequences per minibatch')
    updates = max(1, args.total_steps // batch)
    buf_grid = torch.zeros((T, N, *grid_shape), dtype=torch.uint8)
    buf_vec = torch.zeros((T, N, vec_dim))
    buf_act = torch.zeros((T, N), dtype=torch.long)
    buf_logp = torch.zeros((T, N))
    buf_rew = torch.zeros((T, N))
    buf_done = torch.zeros((T, N))
    buf_val = torch.zeros((T, N))
    if safety:
        buf_fatal = torch.zeros((T, N, 6), dtype=torch.bool)
    imitating = bc_demos is not None             # some environments play demonstrations
    if imitating:
        buf_demo = torch.full((T, N), -1, dtype=torch.long)
        is_demo_env = torch.zeros(N, dtype=torch.bool)
        is_demo_env[N - bc_envs:] = True
    if rnd is not None:
        rnd_grid = torch.empty_like(buf_grid)
        rnd_values = torch.empty_like(buf_val)
        continuing = torch.zeros_like(buf_done)
    memory = agent.initial_memory(N)
    if args.recurrent:
        mem_start = torch.zeros((T // seq, N, memory.size(-1)))
        starts = torch.zeros(T, N, dtype=torch.bool)
        episode_start = torch.ones(N, dtype=torch.bool)

    start_update, episodes, seconds_before = 0, 0, 0.0
    total_gem_events, first_gem_decision = 0, None
    recent = deque(maxlen=200)            # (return, won, has_gem)
    recent_len = deque(maxlen=200)        # engine steps per finished episode
    recent_places = deque(maxlen=200)     # (climb, places) with --odometry/--place-coef
    if resume_ckpt is not None:
        agent.load_state_dict(resume_ckpt['model'])
        optim.load_state_dict(resume_ckpt['optimizer'])
        start_update = int(resume_ckpt['update'])
        episodes = int(resume_ckpt.get('episodes', 0))
        seconds_before = float(resume_ckpt.get('train_seconds', 0.0))
        recent.extend(tuple(x) for x in resume_ckpt.get('recent', ()))
        recent_len.extend(resume_ckpt.get('recent_len', ()))
        total_gem_events = resume_ckpt.get('train_gem_events', 0)
        first_gem_decision = resume_ckpt.get('first_gem_decision')
        if replay is not None and 'plr' in resume_ckpt:
            replay.load_state_dict(resume_ckpt['plr'])
        if rnd is not None:
            exploration = resume_ckpt['rnd']
            rnd.load_state_dict(exploration['model'])
            rnd_optim.load_state_dict(exploration['optimizer'])
            rnd.load_normalization_state(exploration['normalization'])

    # Rollout buffers live on the CPU; the network runs on ``device``.
    # On resume the envs restart (episodes in flight are not checkpointed),
    # with a seed that depends on the update so levels do not repeat.
    if args.start_curriculum:
        envs.call('set_curriculum_progress', min(1., start_update / max(1, updates - 1)))
    if replay is not None:
        envs.call('set_level_weights', replay.weights())
    obs, reset_info = envs.reset(seed=args.seed if resume_ckpt is None else args.seed + start_update)
    if replay is not None:
        from .plr import EpisodeScores
        scorer = EpisodeScores(replay, plr_envs, args.start_seed)
        for i in plr_envs:
            scorer.begin(i, reset_info['level_ref']['seed'][i])
    if resume_ckpt is not None and 'rng' in resume_ckpt:
        _set_rng_state(resume_ckpt['rng'])
    grid, vec = to_tensors(obs, 'cpu')
    labelling = True                              # the safety search runs in the environments
    if imitating:
        demo_action = torch.as_tensor(reset_info['demo_action'], dtype=torch.long)
        bc_stats = [0.0, 0.0, 0]                  # imitation loss, accuracy, minibatches
    if safety:
        fatal = torch.as_tensor(reset_info['fatal'] > 0)
        safety_stats = [0.0, 0.0, 0]              # critical decisions, P(fatal) on them, minibatches
    ep_ret = np.zeros(N)
    header = ['update', 'env_steps', 'sps', 'episodes', 'return', 'success',
              'gem_rate', 'pg_loss', 'v_loss', 'entropy', 'approx_kl',
              'eval_train', 'eval_test']
    if resume_ckpt is not None and (out / 'progress.csv').exists():
        log = open(out / 'progress.csv', 'a', newline='')
        writer = csv.writer(log)
    else:
        log = open(out / 'progress.csv', 'w', newline='')
        writer = csv.writer(log)
        writer.writerow(header)
        if (out / 'metrics.jsonl').exists():
            (out / 'metrics.jsonl').unlink()
    start = time.perf_counter()
    started_at = now_iso()
    status = {'schema': 1, 'name': name, 'group': args.group, 'state': 'running',
              'pid': os.getpid(), 'started_at': started_at, 'updated_at': started_at,
              'update': start_update, 'updates_total': updates,
              'env_steps': start_update * batch, 'total_steps': args.total_steps,
              'sps': None, 'device': str(device), 'git_commit': _git_commit(),
              'error': None, 'resumed_from': resumed_from, 'log_interval_s': None,
              'last_ckpt': None, 'ckpt_every': args.ckpt_every,
              'replay_every': args.replay_every}
    last_status = time.time()

    def write_status(**changes):
        nonlocal last_status
        t = time.time()
        if changes.get('state', 'running') == 'running':
            status['log_interval_s'] = round(t - last_status, 3)
        last_status = t
        status.update(changes, updated_at=now_iso())
        atomic_write_json(out / 'status.json', status)

    write_status()
    stop = StopRequested()
    stop.install()
    ckpt_dir = out / 'ckpt'
    cpu_agent = None
    replay_n, replay_seconds = args.replay_n, 0.0
    update = start_update
    last_logged = None

    def save_checkpoint(u):
        path = ckpt_dir / f'update_{u:06d}.pt'
        checkpoint = {
            'model': {k: v.cpu() for k, v in agent.state_dict().items()},
            'optimizer': _to_cpu(optim.state_dict()),
            'update': u, 'env_steps': u * batch, 'episodes': episodes,
            'updates_total': updates, 'recent': list(recent), 'recent_len': list(recent_len),
            'config': config, 'rng': _rng_state(),
            'train_gem_events': total_gem_events, 'first_gem_decision': first_gem_decision,
            'train_seconds': seconds_before + time.perf_counter() - start}
        if replay is not None:
            checkpoint['plr'] = replay.state_dict()
        if rnd is not None:
            checkpoint['rnd'] = dict(model=_to_cpu(rnd.state_dict()),
                                     optimizer=_to_cpu(rnd_optim.state_dict()),
                                     normalization=rnd.normalization_state())
        _atomic_torch_save(checkpoint, path)
        _prune_checkpoints(ckpt_dir, args.ckpt_keep, args.ckpt_thin)
        status['last_ckpt'] = str(path.relative_to(out))
        return str(path.relative_to(out))

    try:
        for update in range(start_update + 1, updates + 1):
            if args.start_curriculum:
                envs.call('set_curriculum_progress', (update - 1) / max(1, updates - 1))
            frac = 1.0 - (update - 1) / updates
            optim.param_groups[0]['lr'] = frac * args.lr
            warming = update <= getattr(args, 'value_warmup', 0)
            kick_coef = 0.0
            if teacher is not None:
                kick_coef = args.kickstart_coef
                if args.kickstart_steps:
                    kick_coef *= max(0.0, 1.0 - (update - 1) * batch / args.kickstart_steps)
            safety_coef = safety_weight(args, (update - 1) * batch)
            bc_coef = demo_bc_weight(args, (update - 1) * batch)
            if imitating and bc_coef == 0:
                envs.call('stop_replay')                # demonstration envs play the policy from now on
                imitating = False
                is_demo_env[:] = False
            if safety and labelling and safety_coef == 0:
                envs.call('set_labelling', False)       # the search costs time and no longer counts
                labelling = False
            if replay is not None:
                if update > start_update + 1:
                    envs.call('set_level_weights', replay.weights())
                ended_wins = [{} for _ in range(T)]
                next_seeds = [{} for _ in range(T)]
            for t in range(T):
                buf_grid[t], buf_vec[t] = grid, vec
                if safety:
                    buf_fatal[t] = fatal
                if imitating:
                    buf_demo[t] = demo_action
                with torch.no_grad():
                    if args.recurrent:
                        starts[t] = episode_start
                        if t % seq == 0:
                            mem_start[t // seq] = memory.cpu()
                    z, memory = agent.step_features(grid.to(device), vec.to(device), memory)
                    action, logp, _, value = agent.action_value(z)
                    if rnd is not None:
                        rnd_values[t] = rnd.critic(z).squeeze(-1).cpu()
                # One device-to-host copy per step: every copy waits for the device.
                host = torch.stack((action.to(logp.dtype), logp, value)).cpu()
                action = host[0].long()
                buf_act[t], buf_logp[t], buf_val[t] = action, host[1], host[2]
                obs, reward, term, trunc, info = envs.step(action.numpy())
                ep_ret += reward
                reward = reward.astype(np.float32)
                done = term | trunc
                found = np.flatnonzero(gem_events(info, done))
                total_gem_events += len(found)
                if first_gem_decision is None and len(found):
                    first_gem_decision = (update - 1) * batch + t * N + int(found[0]) + 1
                if rnd is not None:
                    rnd_grid[t] = torch.from_numpy(transition_grids(obs, info, done))
                if replay is not None and done.any():
                    for i in np.flatnonzero(done):
                        ended_wins[t][i] = bool(info['final_info']['is_success'][i])
                        next_seeds[t][i] = info['level_ref']['seed'][i]
                for i in np.flatnonzero(done):
                    fi = info['final_info']
                    if imitating and is_demo_env[i]:  # the planner's episodes are not the agent's
                        ep_ret[i] = 0.0
                        continue
                    recent.append((ep_ret[i], bool(fi['is_success'][i]), bool(fi['has_gem'][i])))
                    recent_len.append(int(fi['step_count'][i]))
                    if 'climb' in fi:
                        recent_places.append((float(fi['climb'][i]), float(fi['places'][i])))
                    ep_ret[i] = 0.0
                    episodes += 1
                    if trunc[i] and not term[i]:      # time limit: bootstrap
                        fo = final_obs_at(info['final_obs'], i)
                        with torch.no_grad():
                            fg, fv = to_tensors({k: fo[k][None] for k in ('grid', 'vec')}, device)
                            final_memory = None if memory is None else memory[i:i + 1]
                            final_z, _ = agent.step_features(fg, fv, final_memory)
                            reward[i] += args.gamma * agent.critic(final_z).item()
                if args.recurrent:
                    episode_start = torch.as_tensor(done)
                    memory.masked_fill_(episode_start.to(device)[:, None], 0)
                buf_rew[t] = torch.as_tensor(reward)
                buf_done[t] = torch.as_tensor(done, dtype=torch.float32)
                grid, vec = to_tensors(obs, 'cpu')
                if safety:
                    fatal = torch.as_tensor(info['fatal'] > 0)
                if imitating:
                    demo_action = torch.as_tensor(info['demo_action'], dtype=torch.long)

            with torch.no_grad():
                z, _ = agent.step_features(grid.to(device), vec.to(device), memory)
                next_value = agent.critic(z).squeeze(-1).cpu()
            adv = compute_gae(buf_rew, buf_done, buf_val, next_value,
                              args.gamma, args.gae_lambda)
            if replay is not None:
                finished = scorer.rollout(adv.numpy(), buf_done.numpy() > 0, ended_wins, next_seeds)
                if finished:
                    append_jsonl(out / 'plr_episodes.jsonl',
                                 [dict(update=update, seed=args.start_seed + i, score=round(sc, 5), won=w)
                                  for i, sc, w in finished])
            ret = adv + buf_val
            if rnd is not None:
                errors = rnd.errors(rnd_grid.flatten(0, 1).to(device))
                novelty = rnd.normalize(errors.detach().view(T, N).cpu())
                predictor_loss = errors.mean()
                rnd_optim.zero_grad()
                predictor_loss.backward()
                rnd_optim.step()
                with torch.no_grad():
                    next_rnd_value = rnd.critic(z).squeeze(-1).cpu()
                intrinsic_adv = compute_gae(novelty, continuing, rnd_values, next_rnd_value,
                                            args.rnd_gamma, args.gae_lambda)
                intrinsic_return = (intrinsic_adv + rnd_values).flatten().to(device)
                adv = adv + args.rnd_coef * intrinsic_adv

            b_grid = buf_grid.reshape(batch, *grid_shape).to(device)
            b_vec = buf_vec.reshape(batch, -1).to(device)
            b_act, b_logp = buf_act.reshape(-1).to(device), buf_logp.reshape(-1).to(device)
            b_adv, b_ret = adv.reshape(-1).to(device), ret.reshape(-1).to(device)
            if safety:
                b_fatal = buf_fatal.reshape(batch, 6).to(device)
                safety_stats = [float(b_fatal.any(-1).float().mean()), 0.0, 0]
            if bc_demos is not None:
                bc_stats = [0.0, 0.0, 0]
            if imitating:
                b_demo = buf_demo.reshape(-1).to(device)
            if args.recurrent:
                sequence_indices = torch.arange(batch).view(T // seq, seq, N).transpose(1, 2)
                sequence_indices = sequence_indices.reshape(-1, seq)
                sequence_starts = starts.reshape(-1)[sequence_indices]
                sequence_memory = mem_start.flatten(0, 1)
            for _ in range(args.epochs):
                count = batch // seq if args.recurrent else batch
                group = mb // seq if args.recurrent else mb
                for indices in torch.randperm(count, device='cpu' if args.recurrent else device).split(group):
                    if args.recurrent:
                        ordered = sequence_indices[indices].T.to(device)
                        z = agent.sequence_features(b_grid[ordered], b_vec[ordered],
                                                    sequence_memory[indices].to(device),
                                                    sequence_starts[indices].T)
                        idx = ordered.flatten()
                        z = z.flatten(0, 1)
                    else:
                        idx = indices
                        z = agent._features(b_grid[idx], b_vec[idx])
                    _, logp, ent, val = agent.action_value(z, b_act[idx],
                                                           detach_critic=args.detach_critic)
                    if imitating:              # demonstration steps: imitation only
                        label = b_demo[idx]
                        shown = label >= 0     # -2: replayed without a label; -1: the policy's own step
                        own = label == -1
                        z_demo, z, idx = z[shown], z[own], idx[own]
                        logp, ent, val = logp[own], ent[own], val[own]
                    ratio = (logp - b_logp[idx]).exp()
                    a = b_adv[idx]
                    a = (a - a.mean()) / (a.std() + 1e-8)
                    pg = torch.max(-a * ratio, -a * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                    v_loss = 0.5 * ((val - b_ret[idx]) ** 2).mean()
                    entropy = ent.mean()
                    loss = pg + args.vf_coef * v_loss - args.ent_coef * entropy
                    if imitating and shown.any() and not warming:
                        lp = torch.log_softmax(agent.actor(z_demo), -1)
                        bc = nn.functional.nll_loss(lp, label[shown])
                        loss = loss + bc_coef * bc
                        bc_stats[0] += bc.item()
                        bc_stats[1] += (lp.argmax(-1) == label[shown]).float().mean().item()
                        bc_stats[2] += 1
                    if kick_coef:
                        with torch.no_grad():
                            t_logp = torch.log_softmax(
                                teacher.actor(teacher._features(b_grid[idx], b_vec[idx])), -1)
                        s_logp = torch.log_softmax(agent.actor(z), -1)
                        kick_kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()
                        loss = loss + kick_coef * kick_kl
                    if safety and not warming:
                        f = b_fatal[idx]
                        critical = f.any(-1)
                        if critical.any():
                            lp = torch.log_softmax(agent.actor(z[critical]), -1)
                            p_fatal = (lp.exp() * f[critical]).sum(-1).clamp(max=1 - 1e-6)
                            loss = loss - safety_coef * torch.log1p(-p_fatal).mean()
                            safety_stats[1] += p_fatal.mean().item()
                            safety_stats[2] += 1
                    if warming:
                        val = agent.critic(z.detach()).squeeze(-1)
                        loss = args.vf_coef * 0.5 * ((val - b_ret[idx]) ** 2).mean()
                    if rnd is not None:
                        intrinsic_z = z.detach() if args.detach_critic else z
                        novelty_value = rnd.critic(intrinsic_z).squeeze(-1)
                        intrinsic_loss = 0.5 * (novelty_value - intrinsic_return[idx]).square().mean()
                        loss = loss + args.vf_coef * intrinsic_loss
                    optim.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
                    optim.step()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - (logp - b_logp[idx])).mean().item()

            eval_train = eval_test = ''
            if args.eval_every and (update % args.eval_every == 0):
                if args.preset is not None:
                    eval_train = evaluate(agent, level_source(args), args.eval_episodes,
                                          args, device)['success_rate']
                    eval_test = evaluate(agent, level_source(args, test=True),
                                         args.eval_episodes, args, device)['success_rate']
                else:
                    eval_train = evaluate(agent, _parse_levels(args.levels),
                                          args.eval_episodes, args, device)['success_rate']
            steps = update * batch
            if update % args.log_every == 0 or update == updates or eval_train != '':
                sps = (update - start_update) * batch / (time.perf_counter() - start)
                r = np.array(recent, dtype=float) if recent else np.zeros((1, 3))
                row = [update, steps, round(sps), episodes, r[:, 0].mean(), r[:, 1].mean(),
                       r[:, 2].mean(), pg.item(), v_loss.item(), entropy.item(), approx_kl,
                       eval_train, eval_test]
                writer.writerow(row)
                log.flush()
                last_logged = update
                print(f'upd {update}/{updates} steps {steps} sps {sps:.0f} '
                      f'ret {r[:, 0].mean():.3f} win {r[:, 1].mean():.2f} gem {r[:, 2].mean():.2f} '
                      f'ent {entropy.item():.2f} kl {approx_kl:.4f}'
                      + (f' climb {np.mean([c for c, _ in recent_places]):.2f}'
                         f' places {np.mean([n for _, n in recent_places]):.0f}'
                         f' gems_seen {total_gem_events}' if recent_places else '')
                      + (f' kick {kick_coef:.3f}/{kick_kl.item():.3f}' if kick_kl is not None else '')
                      + (f' fatal {safety_stats[0]:.3f}/{safety_stats[1] / max(1, safety_stats[2]):.3f}'
                         f' safety {safety_coef:.3f}' if safety else '')
                      + (f' bc {bc_coef:.3f}/{bc_stats[0] / max(1, bc_stats[2]):.3f}'
                         f' acc {bc_stats[1] / max(1, bc_stats[2]):.2f}' if bc_demos is not None else '')
                      + (' warmup' if warming else '')
                      + (f' eval {eval_train}/{eval_test}' if eval_train != '' else ''),
                      flush=True)
                rec = dict(zip(header, row))
                rec.update({k: (None if v == '' else v) for k, v in
                            (('eval_train', eval_train), ('eval_test', eval_test))})
                rec.update(
                    t=round(seconds_before + time.perf_counter() - start, 3),
                    lr=optim.param_groups[0]['lr'],
                    ep_len_mean=float(np.mean(recent_len)) if recent_len else None,
                    action_hist=torch.bincount(buf_act.reshape(-1), minlength=6).tolist(),
                    train_gem_events=total_gem_events, first_gem_decision=first_gem_decision,
                    time_left_frac=float(buf_vec[:, :, 11].mean()))
                if rnd is not None:
                    rec.update(rnd_reward=novelty.mean().item(),
                               rnd_error=predictor_loss.item())
                if replay is not None:
                    rec.update(plr=replay.stats())
                if bc_demos is not None:
                    rec.update(demo_bc_coef=bc_coef, demo_bc_loss=bc_stats[2] and bc_stats[0] / bc_stats[2],
                               demo_bc_accuracy=bc_stats[2] and bc_stats[1] / bc_stats[2])
                if safety:
                    rec.update(safety_critical=safety_stats[0], safety_coef=safety_coef,
                               safety_p_fatal=safety_stats[1] / max(1, safety_stats[2]))
                if isinstance(training_levels, DoorLayoutSampler):
                    rec.update(route_starts=training_levels.route_count, total_starts=training_levels.total_count)
                append_jsonl(out / 'metrics.jsonl', [rec])
                write_status(update=update, env_steps=steps, sps=round(sps))

            ckpt_rel = None
            if args.ckpt_every and update % args.ckpt_every == 0:
                ckpt_rel = save_checkpoint(update)
            if args.replay_every and update % args.replay_every == 0 and replay_n > 0:
                if cpu_agent is None:
                    cpu_agent = Agent(grid_shape, vec_dim, 6, **architecture)
                t0 = time.perf_counter()
                _record_policy_replays(agent, cpu_agent, args, update, steps, out, runs_root,
                                       replay_n, ckpt_rel)
                replay_seconds += time.perf_counter() - t0
                elapsed = time.perf_counter() - start
                if replay_seconds > 0.03 * elapsed and replay_n > 2:
                    replay_n = max(2, replay_n // 2)
                    print(f'replays took {100 * replay_seconds / elapsed:.1f}% of training '
                          f'time; --replay-n reduced to {replay_n}', flush=True)
            if stop:
                break
    except BaseException as exc:
        log.close()
        envs.close()
        stop.restore()
        last = traceback.format_exception_only(type(exc), exc)[-1].strip()
        write_status(state='stopped' if isinstance(exc, KeyboardInterrupt) else 'failed',
                     error=last)
        raise

    stop.restore()
    log.close()
    envs.close()
    train_seconds = seconds_before + time.perf_counter() - start
    torch.save({'model': {k: v.cpu() for k, v in agent.state_dict().items()},
                'config': config}, out / 'model.pt')
    if stop:
        if status.get('last_ckpt') != f'ckpt/update_{update:06d}.pt':
            save_checkpoint(update)
        result = {'partial': True, 'stopped_at_update': update, 'updates_total': updates,
                  'env_steps': update * batch, 'train_seconds': train_seconds,
                  'last_logged_update': last_logged}
        (out / 'eval.json').write_text(json.dumps(result, indent=2))
        write_status(state='stopped', update=update, env_steps=update * batch)
        print(json.dumps(result, indent=2))
        return result
    result = evaluate_all(agent, args, device)
    result.update(train_gem_events=total_gem_events, first_gem_decision=first_gem_decision)
    result['train_seconds'] = train_seconds
    (out / 'eval.json').write_text(json.dumps(result, indent=2))
    write_status(state='finished')
    print(json.dumps(result, indent=2))
    return result


def _mark_failed(args, exc):
    """Record a failure that happened before the training loop owned
    ``status.json`` (bad arguments, environment construction, ...)."""
    runs_root = Path(args.runs_dir) if args.runs_dir else ROOT / 'runs'
    out = runs_root / _run_name(args)
    if not out.is_dir():
        return
    path = out / 'status.json'
    try:
        status = json.loads(path.read_text())
    except (OSError, ValueError):
        status = {'schema': 1, 'name': out.name, 'group': args.group, 'pid': os.getpid(),
                  'started_at': now_iso()}
    if status.get('state') in ('failed', 'stopped', 'finished') and status.get('pid') == os.getpid():
        return
    status.update(state='failed', updated_at=now_iso(), pid=os.getpid(),
                  error=traceback.format_exception_only(type(exc), exc)[-1].strip())
    atomic_write_json(path, status)


def main(argv=None):
    args = parse_args(argv)
    args._explicit = _explicit_flags(argv)
    try:
        train(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        _mark_failed(args, exc)
        raise


if __name__ == '__main__':
    main()
