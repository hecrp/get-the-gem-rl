"""A dial for how much the agent fears dying: one network, several play styles.

With ``rl.ppo --risk-dial MAX`` every training episode draws a dial value ``d``
from ``--risk-dial-values``. A death costs ``d * MAX`` on top of the time it
loses, and the agent sees ``d`` in its vector observation. Trained with
``--room-respawn`` and a ``--step-penalty`` (time is the score), ``d = 0``
asks for the fastest expected run however often it dies, and ``d = 1`` makes a
death as costly as about two typical runs. At play time the dial is fixed
(``rl.expert_iteration evaluate --dial D``) and the same network plays boldly
or carefully.

The dial uses the ``gem_dx`` slot of the vector observation, which is always
0 under ``--no-goal-vector``. That keeps the network's input size, so a run
can start from a model trained without the dial.
"""
import gymnasium as gym
import numpy as np

DIAL_SLOT = 7          # rl.env.VEC_FIELDS[7] ('gem_dx'), zeroed by --no-goal-vector


class RiskDial(gym.Wrapper):
    def __init__(self, env, max_penalty, values, seed=0, fixed=None):
        super().__init__(env)
        self.max_penalty, self.values, self.fixed = float(max_penalty), tuple(values), fixed
        self.rng = np.random.default_rng(seed)
        self.dial = 0.0 if fixed is None else float(fixed)

    def _obs(self, obs):
        obs['vec'][DIAL_SLOT] = self.dial
        return obs

    def reset(self, *, seed=None, options=None):
        if self.fixed is None:
            self.dial = float(self.values[int(self.rng.integers(len(self.values)))])
        self.env.unwrapped.death_penalty = self.dial * self.max_penalty
        obs, info = self.env.reset(seed=seed, options=options)
        info['risk_dial'] = self.dial
        return self._obs(obs), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        return self._obs(obs), reward, term, trunc, info
