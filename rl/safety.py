"""Fatal-action labels from the simulator, for training only.

For the state the agent is about to act in, an action is *fatal* when after it no
sequence of actions survives the remaining ``horizon - 1`` decisions. The
decisions are frame-skipped, as the agent's are, and the search is depth-first
with states deduplicated. ``SafetyLabels`` puts the fatal mask in
``info['fatal']`` (uint8, one per action) after every reset and step. The mask
is all zeros when nothing is fatal, when everything is (nothing to learn), and
when no hazard or the bottom of the world is within reach of the horizon (no
search then).

``rl.ppo --safety-coef C`` adds ``-C * log(1 - P(fatal actions))`` on the
decisions with a non-empty mask. Probability moves off actions that are
certainly fatal, and the randomness the policy uses to explore stays as it
is everywhere else. The network never sees the labels at play time.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from game import Game
from game.player import Player


def state_of(game):
    """The player and the step number (movers are a function of it)."""
    p = game.player
    return (p.x, p.y, p.vx, p.vy, p.grounded, game.step_count)


def _set(sim, state):
    x, y, vx, vy, grounded, *t = state
    sim.player = Player(x, y, vx=vx, vy=vy, grounded=grounded)
    sim._won = sim._timeout = False
    # The gem never matters for survival. With an exit, holding it lets the
    # search end on a win at the exit; where the gem alone wins it must stay
    # uncollected, or every step would count as a win.
    sim._gem_collected = sim.level.win_condition != 'gem'
    sim.step_count = t[0] if t else 0


def _advance(sim, action, frame_skip):
    for _ in range(frame_skip):
        sim.step(action)
        if sim.is_done:
            break


def _key(state):
    x, y, vx, vy, g = state[:5]          # the step number is fixed by the depth
    return (round(x), round(y), round(vx, 1), round(vy, 1), g)


def safe_actions(sim, state, horizon, frame_skip, budget=20000):
    """First actions from ``state`` after which some continuation stays alive
    for ``horizon`` decisions in all: depth-first, states deduplicated per
    depth. A first action whose search exceeds ``budget`` expansions counts as
    safe (a doomed state has few reachable states)."""
    safe = []
    for first in range(6):
        _set(sim, state)
        _advance(sim, first, frame_skip)
        if sim.is_dead:
            continue
        seen = set()
        count = [0]

        def alive(st, depth):
            if depth == horizon or count[0] > budget:
                return True
            k = (depth, _key(st))
            if k in seen:
                return False
            seen.add(k)
            for a in (0, 3, 1, 2, 4, 5):
                count[0] += 1
                _set(sim, st)
                _advance(sim, a, frame_skip)
                if sim.is_won or (not sim.is_dead and alive(state_of(sim), depth + 1)):
                    return True
            return False

        if sim.is_won or alive(state_of(sim), 1):
            safe.append(first)
    return safe


def _floored(level, x0, x1, feet):
    """Solids between ``feet`` and the bottom of the world cover every column of
    ``[x0, x1)``, so nothing there can fall out of the world."""
    spans = sorted((level.platforms[i].x, level.platforms[i].x + level.platforms[i].w)
                   for i in level.solids_near(x0, feet, x1 - x0, level.height - feet)
                   if level.platforms[i].y + level.platforms[i].h > feet)
    at = max(x0, 0.0)
    for a, b in spans:
        if a > at:
            break
        at = max(at, b)
    return at >= min(x1, level.width)


def danger_within_reach(game, horizon, frame_skip):
    """A hazard, an enemy's path or the bottom of the world could be touched
    within ``horizon`` decisions (bounds from the physics: run speed, jump and
    fall speed)."""
    p, ph, level = game.player, game.physics, game.level
    frames = horizon * frame_skip
    dx = ph.move_speed * frames
    up = -ph.jump_velocity * frames
    down = ph.max_fall_speed * frames
    if p.y + p.h + down >= level.height and not _floored(level, p.x - dx, p.x + p.w + dx, p.y + p.h):
        return True
    if level.hazards_near(p.x - dx, p.y - up, p.w + 2 * dx, p.h + up + down):
        return True
    if not level.movers:
        return False
    # Enemies: the player's reach (a jump rises at most v^2/2g plus one step)
    # against the stretch each enemy can cover in the same frames.
    up = min(up, ph.jump_velocity ** 2 / (2 * ph.gravity) - ph.jump_velocity)
    x0, x1, y0, y1 = p.x - dx, p.x + p.w + dx, p.y - up, p.y + p.h + down
    t = game.step_count
    for m in level.movers:
        if m.kind != 'enemy':
            continue
        ex, ey = m.at(t)
        reach = m.speed * frames
        if (max(ex - reach, min(m.x0, m.x1)) < x1 and min(ex + reach, max(m.x0, m.x1)) + m.w > x0
                and max(ey - reach, min(m.y0, m.y1)) < y1
                and min(ey + reach, max(m.y0, m.y1)) + m.h > y0):
            return True
    return False


class SafetyLabels(gym.Wrapper):
    def __init__(self, env, horizon=6):
        super().__init__(env)
        self.horizon = horizon
        self.labelling = True
        self._sim = None
        self.searches = 0

    def set_labelling(self, on):
        """Turn the search off (every label then marks nothing fatal) or back on."""
        self.labelling = bool(on)

    def _label(self, info):
        mask = np.zeros(6, np.uint8)
        base = self.env.unwrapped
        game = base.game
        if self.labelling and not game.is_done and danger_within_reach(game, self.horizon, base.frame_skip):
            if self._sim is None or self._sim.level is not game.level:
                self._sim = Game(game.level, max_steps=None)
            self.searches += 1
            safe = safe_actions(self._sim, state_of(game), self.horizon, base.frame_skip)
            if safe:
                mask[:] = 1
                mask[safe] = 0
        info['fatal'] = mask
        return info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, self._label(info)

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        return obs, reward, term, trunc, self._label(info)
