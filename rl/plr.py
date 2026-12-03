"""Prioritised level replay (PLR) over a finite, cached level set.

Jiang, Grefenstette and Rocktäschel, "Prioritized Level Replay" (ICML 2021),
with the scoring of Robust PLR (Jiang et al., NeurIPS 2021): a level's score is
the *positive value loss* of its last episode, the mean over its decisions of
``max(GAE, 0)``. It is high where the agent did better than its critic expected,
which is where there is still something to learn. Levels it always wins or never
gets anywhere on score low.

The parent process keeps the scores (``LevelReplay``) and turns them into one
sampling distribution over the whole set:

* with probability ``replay_prob`` a level already played, by rank of score
  (temperature ``beta``) mixed with staleness (weight ``rho``), so that old
  scores are refreshed;
* otherwise a level never played, uniformly.

Until ``warmup`` levels have been scored only new levels are drawn. The
distribution is pushed to the environments (``ReplayLevels`` inside each worker)
once per update with ``envs.call('set_level_weights', w)`` (``GemEnv`` forwards
it to its level source). Training is plain
PPO on every episode; PLR only chooses which maps the agent plays.
"""
from __future__ import annotations

import numpy as np


class ReplayLevels:
    """A finite level source that samples indices from pushed weights
    (uniform until the first push). Same interface as ``LevelDistribution``."""

    def __init__(self, source):
        if not len(source):
            raise ValueError('prioritised replay needs a finite level set')
        self.source = source
        self.start_seed = source.start_seed
        self.num_levels = len(source)
        self.last_ref = None
        self._cdf = None

    def __len__(self):
        return self.num_levels

    def set_weights(self, weights):
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.num_levels,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError('level weights: expected one non-negative weight per level')
        cdf = np.cumsum(w)
        self._cdf = cdf / cdf[-1]

    def get(self, index):
        level = self.source.get(index)
        self.last_ref = self.source.last_ref
        return level

    def sample(self, rng):
        if self._cdf is None:
            index = int(rng.integers(self.num_levels))
        else:
            index = min(int(np.searchsorted(self._cdf, rng.random(), side='right')), self.num_levels - 1)
        return self.get(index)


class LevelReplay:
    def __init__(self, num_levels, *, replay_prob=0.5, beta=0.3, rho=0.3, warmup=200):
        self.num_levels = num_levels
        self.replay_prob = replay_prob
        self.beta = beta
        self.rho = rho
        self.warmup = warmup
        self.scores = np.zeros(num_levels)
        self.seen = np.zeros(num_levels, dtype=bool)
        self.plays = np.zeros(num_levels, dtype=np.int64)
        self.wins = np.zeros(num_levels, dtype=np.int64)
        self.last = np.zeros(num_levels, dtype=np.int64)    # episode clock at last start
        self.clock = 0

    def started(self, index):
        self.clock += 1
        self.last[index] = self.clock

    def finished(self, index, score, won):
        self.scores[index] = score
        self.seen[index] = True
        self.plays[index] += 1
        self.wins[index] += bool(won)

    def replay_distribution(self):
        """Over the levels already scored (zeros elsewhere)."""
        idx = np.flatnonzero(self.seen)
        p = np.zeros(self.num_levels)
        if not len(idx):
            return p
        order = np.argsort(-self.scores[idx], kind='stable')
        rank = np.empty(len(idx))
        rank[order] = np.arange(1, len(idx) + 1)
        h = (1.0 / rank) ** (1.0 / self.beta)
        score_p = h / h.sum()
        stale = (self.clock - self.last[idx]).astype(np.float64)
        stale_p = stale / stale.sum() if stale.sum() > 0 else np.full(len(idx), 1.0 / len(idx))
        p[idx] = (1 - self.rho) * score_p + self.rho * stale_p
        return p

    def weights(self):
        unseen = ~self.seen
        n_seen = int(self.seen.sum())
        if not unseen.any():
            p_new = 0.0
        elif n_seen < self.warmup:
            p_new = 1.0
        else:
            p_new = 1.0 - self.replay_prob
        w = (1 - p_new) * self.replay_distribution()
        if p_new:
            w[unseen] += p_new / unseen.sum()
        return w

    def stats(self):
        n_seen = int(self.seen.sum())
        s = self.scores[self.seen]
        return {'seen': n_seen, 'score_mean': float(s.mean()) if n_seen else 0.0,
                'score_max': float(s.max()) if n_seen else 0.0,
                'replayed_plays': int((self.plays - 1).clip(0).sum())}

    def state_dict(self):
        return {k: getattr(self, k).copy() if isinstance(getattr(self, k), np.ndarray) else getattr(self, k)
                for k in ('scores', 'seen', 'plays', 'wins', 'last', 'clock')}

    def load_state_dict(self, state):
        for k, v in state.items():
            setattr(self, k, np.array(v) if isinstance(v, np.ndarray) else v)


class EpisodeScores:
    """Accumulates ``max(GAE, 0)`` per environment across rollouts and closes
    an episode's score when it ends. Only the environments in ``envs`` (those
    playing the replayed level set) are tracked."""

    def __init__(self, replay: LevelReplay, envs, start_seed):
        self.replay = replay
        self.envs = list(envs)
        self.start_seed = start_seed
        self.level = {}                         # env -> index of the level it plays
        self.total = np.zeros(max(self.envs, default=-1) + 1)
        self.count = np.zeros_like(self.total)

    def index_of(self, seed):
        if seed is None:
            return None
        i = int(seed) - self.start_seed
        return i if 0 <= i < self.replay.num_levels else None

    def begin(self, env, seed):
        """Env ``env`` starts an episode on the level of generator seed ``seed``."""
        i = self.index_of(seed)
        self.level[env] = i
        self.total[env] = self.count[env] = 0.0
        if i is not None:
            self.replay.started(i)

    def rollout(self, advantages, dones, wins, next_seeds):
        """``advantages``/``dones``: (T, N) arrays of the rollout just played;
        ``wins[t][env]`` the outcome when ``dones[t, env]``; ``next_seeds[t][env]``
        the level seed of the episode that starts once step ``t`` ended one.
        Returns the finished (index, score, won) triples."""
        out = []
        positive = np.maximum(advantages, 0.0)
        for env in self.envs:
            start = 0
            for t in np.flatnonzero(dones[:, env]):
                self.total[env] += positive[start:t + 1, env].sum()
                self.count[env] += t + 1 - start
                i = self.level.get(env)
                if i is not None and self.count[env]:
                    score = self.total[env] / self.count[env]
                    won = bool(wins[t][env])
                    self.replay.finished(i, score, won)
                    out.append((i, float(score), won))
                self.begin(env, next_seeds[t][env])
                start = t + 1
            self.total[env] += positive[start:, env].sum()
            self.count[env] += len(positive) - start
        return out
