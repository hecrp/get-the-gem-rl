"""Path integration and place novelty for ``GemEnv``.

A wrapper that gives the agent three things it could compute from its own
observations, without any information about where the gem or the door is:

* **Odometry.** Two extra ``vec`` fields hold the player's displacement from
  the level's spawn point, in screens (also when a curriculum starts the
  episode elsewhere). Tiles are exact symbols, so matching two
  consecutive crops recovers this displacement (visual odometry); the wrapper
  reads it from the engine instead of re-deriving it.
* **Place novelty.** An episodic bonus of ``coef`` the first time the player
  enters each ``cell`` x ``cell`` pixel region of the world. Unlike novelty
  of observations (RND on the crop), it does not confuse two places that look
  alike, and revisiting a place is never rewarded.
* **Altitude records** (optional, ``height_coef``). A bonus for every new
  ``cell``-pixel band climbed above the episode's highest point so far. It
  encodes a prior of the generator (gems sit above the spawn), much like
  rewarding rightward progress in a side-scroller.
* **Lifelong rarity** (optional, ``lifelong_cap``). NGU-style modulation of the
  place bonus: a second counter, kept for the wrapper's whole life, counts in
  how many episodes each *displacement from the spawn* (in cells) was reached.
  The bonus of an episodically new place is multiplied by
  ``clip(sqrt(mean_count / (count + 1)), 1, lifelong_cap)``, so displacements
  that every episode reaches pay the base bonus and rare ones pay up to
  ``lifelong_cap`` times more. It never mentions height: any direction that is
  rarely reached becomes attractive.
* **Breadcrumbs** (optional). A sixth grid channel marks, in the egocentric
  crop, the regions visited in this episode: the agent's own trail, so the
  feed-forward policy can tell explored from unexplored ground.
* **Explored map** (optional, ``explore_map``). Two more grid channels with the
  same shape as the crop but at a coarser scale: each cell covers
  ``map_cell`` x ``map_cell`` pixels (64 by default, so 31 x 21 cells span about
  eight screens each way, centred on the player). One marks cells where the
  player has been this episode, the other cells outside the world. The agent
  could build it from its own odometry and trail; it shows where unexplored
  ground lies beyond the crop.
* **Landmarks** (optional, ``landmarks``, needs ``explore_map``). Two more
  channels at the explored map's scale: cells where the door and the gem have
  been seen this episode (in any channel of the observation, local or coarse
  crop). The gem's mark is cleared once it is held. Only what the agent itself
  has observed is kept, as the frontier oracle remembers a door it has seen; a
  feed-forward policy can then go back to a door it passed long ago.
* **Bonus after the gem** (optional, ``after_gem``). Multiplier of the place
  bonus once the gem is held (1 keeps it; 0 stops paying for new places, so
  the way home competes only with the win reward).
* **Observed goal memory** (optional). With odometry and blind goal inputs,
  fill the four offset fields using remembered local or coarse crop sightings.
  The initial estimates are zero. Fine sightings take priority over coarse ones.

``info`` gains ``places`` (regions visited) and ``climb`` (highest point
reached above the spawn, in screens).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game.constants import SCREEN_HEIGHT, SCREEN_WIDTH, TILE_SIZE

from .env import COARSE_CELL_SIZE, GOAL_FIELDS, GRID_CHANNELS, MAX_SCREENS, VEC_FIELDS

ODOMETRY_FIELDS = ('odo_x', 'odo_y')   # displacement from spawn, in screens (+y is down)


class PlaceNovelty(gym.Wrapper):
    def __init__(self, env, coef=0.0, *, cell=32, odometry=True, breadcrumbs=False,
                 height_coef=0.0, lifelong_cap=0.0, explore_map=False, map_cell=64,
                 after_gem=1.0, landmarks=False, observed_goal_memory=False):
        super().__init__(env)
        if not 0 <= after_gem <= 1:
            raise ValueError('after_gem: expected a multiplier in [0, 1]')
        self.after_gem = float(after_gem)
        if cell < TILE_SIZE or cell % TILE_SIZE:
            raise ValueError('cell: expected a positive multiple of the tile size')
        if 'grid' not in env.observation_space.spaces:
            raise ValueError('PlaceNovelty needs grid observations')
        self.coef = float(coef)
        self.cell = cell
        self.odometry = odometry
        if observed_goal_memory and (not odometry or env.unwrapped.goal_vector):
            raise ValueError('observed goal memory requires odometry and disabled global goal offsets')
        self.observed_goal_memory = observed_goal_memory
        self.breadcrumbs = breadcrumbs
        self.height_coef = float(height_coef)
        if explore_map and (map_cell < cell or map_cell % cell):
            raise ValueError('map_cell: expected a positive multiple of cell')
        self.explore_map = explore_map
        self.map_cell = map_cell
        if landmarks and not explore_map:
            raise ValueError('landmarks: needs explore_map')
        self.landmarks = landmarks
        if lifelong_cap and lifelong_cap < 1:
            raise ValueError('lifelong_cap: expected 0 (off) or at least 1')
        self.lifelong_cap = float(lifelong_cap)
        self._lifelong: dict[tuple[int, int], int] = {}
        self._lifelong_total = 0
        grid = env.observation_space['grid']
        vec = env.observation_space['vec']
        n_vec = vec.shape[0] + (len(ODOMETRY_FIELDS) if odometry else 0)
        c, h, w = grid.shape
        k = len(GRID_CHANNELS)
        views = len(env.unwrapped._cell_sizes)          # local (and coarse) crops
        self._door_ch = [GRID_CHANNELS.index('door') + i * k for i in range(views)]
        self._gem_ch = [GRID_CHANNELS.index('gem') + i * k for i in range(views)]
        n_map = 2 * int(explore_map) + 2 * int(landmarks)
        self.observation_space = spaces.Dict({
            'grid': spaces.Box(0, 1, (c + int(breadcrumbs) + n_map, h, w), np.uint8),
            'vec': spaces.Box(-MAX_SCREENS, MAX_SCREENS, (n_vec,), np.float32),
        })

    # -- helpers -------------------------------------------------------------

    def _centre(self):
        p = self.env.unwrapped.game.player
        return p.x + p.w / 2, p.y + p.h / 2

    def _region(self, x, y):
        return int(x // self.cell), int(y // self.cell)

    def _visit(self) -> bool:
        x, y = self._centre()
        self._top = min(self._top, self.env.unwrapped.game.player.y)
        key = self._region(x, y)
        if key in self._visited:
            return False
        self._visited.add(key)
        if self.lifelong_cap:
            disp = self._region(x - self._spawn[0], y - self._spawn[1])
            count = self._lifelong.get(disp, 0)
            mean = self._lifelong_total / len(self._lifelong) if self._lifelong else 0.0
            self._rarity = min(self.lifelong_cap, max(1.0, (mean / (count + 1)) ** 0.5))
            self._lifelong[disp] = count + 1
            self._lifelong_total += 1
        if self.breadcrumbs:
            k = self.cell // TILE_SIZE
            cx, cy = key
            r0, c0 = cy * k + self._pad[1], cx * k + self._pad[0]
            if 0 <= r0 < self._trail.shape[0] and 0 <= c0 < self._trail.shape[1]:
                self._trail[r0:r0 + k, c0:c0 + k] = 1
        if self.explore_map:
            mr = int(y // self.map_cell) + self._map_pad[1]
            mc = int(x // self.map_cell) + self._map_pad[0]
            if 0 <= mr < self._map.shape[1] and 0 <= mc < self._map.shape[2]:
                self._map[0, mr, mc] = 1
        return True

    def _map_crop(self):
        cols, rows = self.env.unwrapped.grid_size
        x, y = self._centre()
        # The player's cell sits at (r0 + pad_r, c0 + pad_c) in the padded map and
        # pad = half the crop, so the crop starts at (r0, c0) and centres the player.
        r0, c0 = int(y // self.map_cell), int(x // self.map_cell)
        out = np.zeros((self._map.shape[0], rows, cols), np.uint8)
        out[1] = 1                                     # beyond the padded world: outside
        _, H, W = self._map.shape
        rr0, rr1 = max(r0, 0), min(r0 + rows, H)
        cc0, cc1 = max(c0, 0), min(c0 + cols, W)
        if rr0 < rr1 and cc0 < cc1:
            out[:, rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = self._map[:, rr0:rr1, cc0:cc1]
        return out

    def _mark(self, channel, rect):
        mc, (pc, pr) = self.map_cell, self._map_pad
        c0, c1 = int(rect.x // mc), int(-(-(rect.x + rect.w) // mc))
        r0, r1 = int(rect.y // mc), int(-(-(rect.y + rect.h) // mc))
        self._map[channel, pr + r0:pr + r1, pc + c0:pc + c1] = 1

    def _see(self, grid):
        """Remember the door and the gem once they appear in the observation."""
        base = self.env.unwrapped
        level = base.level
        if level.exit is not None and grid[self._door_ch].any():
            self._mark(2, level.exit)
        if base.game.has_gem:
            self._map[3] = 0
        elif grid[self._gem_ch].any():
            self._mark(3, level.gem)

    def _trail_crop(self):
        cols, rows = self.env.unwrapped.grid_size
        x, y = self._centre()
        pc, pr = int(x // TILE_SIZE), int(y // TILE_SIZE)
        out = np.zeros((rows, cols), np.uint8)
        H, W = self._trail.shape
        r0, r1 = max(pr, 0), min(pr + rows, H)
        c0, c1 = max(pc, 0), min(pc + cols, W)
        if r0 < r1 and c0 < c1:
            out[r0 - pr:r1 - pr, c0 - pc:c1 - pc] = self._trail[r0:r1, c0:c1]
        return out

    def _augment(self, obs):
        vec = obs['vec']
        if self.odometry:
            x, y = self._centre()
            odo = np.array([(x - self._spawn[0]) / SCREEN_WIDTH,
                            (y - self._spawn[1]) / SCREEN_HEIGHT], np.float32)
            vec = np.concatenate([vec, np.clip(odo, -MAX_SCREENS, MAX_SCREENS)])
            if self.observed_goal_memory:
                vec[GOAL_FIELDS] = self._observed_offsets(obs['grid'], odo, bool(vec[3]))
        grid = obs['grid']
        if self.breadcrumbs:
            grid = np.concatenate([grid, self._trail_crop()[None]])
        if self.explore_map:
            if self.landmarks:
                self._see(obs['grid'])
            grid = np.concatenate([grid, self._map_crop()])
        return {'grid': grid, 'vec': vec}

    def _observed_offsets(self, grid, odo, carrying):
        """Estimate positions from visible crop cells and displacement from spawn.

        A fine sighting supersedes a coarse one. Unseen objects have zero offsets.
        No level geometry or entity positions are consulted here.
        """
        offsets = np.zeros((2, 2), np.float32)
        for index, channels in enumerate((self._gem_ch, self._door_ch)):
            if index == 0 and carrying:
                continue
            best = self._remembered[index]
            for resolution, channel in enumerate(channels):
                if best is not None and resolution >= best[0]:
                    break
                rows, cols = np.nonzero(grid[channel])
                if rows.size:
                    cell = (TILE_SIZE, COARSE_CELL_SIZE)[resolution]
                    delta = np.array([(cols.mean()-grid.shape[2]//2)*cell / SCREEN_WIDTH,
                                      (rows.mean()-grid.shape[1]//2)*cell / SCREEN_HEIGHT])
                    best = self._remembered[index] = (resolution, odo + delta)
                    break
            if best is not None:
                offsets[index] = best[1] - odo
        return np.clip(offsets.ravel(), -MAX_SCREENS, MAX_SCREENS)

    def _annotate(self, info):
        info['places'] = len(self._visited)
        info['climb'] = (self._spawn_top - self._top) / SCREEN_HEIGHT
        info['rarity'] = self._rarity
        return info

    # -- gymnasium API -------------------------------------------------------

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.observed_goal_memory:
            self._remembered = [None, None]
        base = self.env.unwrapped
        level = base.level
        # Measured from the level's spawn (next to the door), not from where this
        # episode started: a curriculum start elsewhere keeps the same origin.
        p = base.game.player
        sx, sy = level.player_spawn
        self._spawn = (sx + p.w / 2, sy + p.h / 2)
        self._spawn_top = sy
        self._top = p.y
        self._visited = set()
        self._best_band = 0
        self._rarity = 1.0
        if self.breadcrumbs:
            cols, rows = base.grid_size
            self._pad = (cols // 2, rows // 2)
            self._trail = np.zeros((level.height // TILE_SIZE + 2 * self._pad[1],
                                    level.width // TILE_SIZE + 2 * self._pad[0]), np.uint8)
        if self.explore_map:
            cols, rows = base.grid_size
            self._map_pad = (cols // 2, rows // 2)
            mh = -(-int(level.height) // self.map_cell)
            mw = -(-int(level.width) // self.map_cell)
            self._map = np.zeros((2 + 2 * int(self.landmarks), mh + 2 * self._map_pad[1],
                                  mw + 2 * self._map_pad[0]), np.uint8)
            self._map[1] = 1
            self._map[1, self._map_pad[1]:self._map_pad[1] + mh, self._map_pad[0]:self._map_pad[0] + mw] = 0
        self._visit()
        return self._augment(obs), self._annotate(info)

    def _height_bonus(self) -> float:
        band = int((self._spawn_top - self._top) // self.cell)
        if band <= self._best_band:
            return 0.0
        gained, self._best_band = band - self._best_band, band
        return self.height_coef * gained

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info['game_reward'] = float(reward)
        self._rarity = 1.0
        if self._visit():
            scale = self.after_gem if self.env.unwrapped.game.has_gem else 1.0
            reward += self.coef * self._rarity * scale
        if self.height_coef:
            reward += self._height_bonus()
        return self._augment(obs), reward, terminated, truncated, self._annotate(info)


def wrap_places(env, config):
    """Build the same optional spatial observation channels for training and replay."""
    if not any(config.get(k) for k in ('odometry', 'place_coef', 'breadcrumbs',
                                       'height_coef', 'explore_map', 'observed_goal_memory')):
        return env
    return PlaceNovelty(env, config.get('place_coef', 0.), cell=config.get('place_cell', 32),
                        odometry=config.get('odometry', False), breadcrumbs=config.get('breadcrumbs', False),
                        height_coef=config.get('height_coef', 0.), lifelong_cap=config.get('lifelong_cap', 0.),
                        explore_map=config.get('explore_map', False), map_cell=config.get('map_cell', 64),
                        after_gem=config.get('place_after_gem', 1.), landmarks=config.get('landmarks', False),
                        observed_goal_memory=config.get('observed_goal_memory', False))


def vec_fields(odometry: bool) -> tuple[str, ...]:
    return VEC_FIELDS + (ODOMETRY_FIELDS if odometry else ())
