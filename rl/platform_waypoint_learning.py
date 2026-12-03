"""Imitate platform selection on large and intermediate maps and test transfer."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import heapq
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from game.constants import TILE_SIZE
from pcg import PRESETS, build_jump_table, generate_level
from .platform_experiment import MOVE_LIMIT, prepare_worker
from .platform_global_map import SEEDS, evaluate_level, level_raster, summarize
from .platform_lookahead import verify_episode
from .platform_policy import distance, make_model, on_waypoint, play, waypoint_goal


TRAIN_SEEDS = range(1_000, 1_128)
TEST_SEEDS = range(10_300_000, 10_300_024)
INTERMEDIATE = replace(PRESETS['large'], cols=180, rows=120)
PANELS = {
    'large': PRESETS['large'],
    'large_harder': replace(PRESETS['large'], difficulty=0.7),
    'huge_easier': replace(PRESETS['huge'], difficulty=0.5),
    'huge': PRESETS['huge'],
}
UPDATES = 900
EPSILON = 8
STALL = 8
MAX_ATTEMPT = 20
RETRY_DELAY = 32


class Ledges:
    """Platform candidates, geometry observations and an approximate jump graph."""

    def __init__(self, level):
        self.nodes = [(int(p.y / TILE_SIZE), int(p.x / TILE_SIZE),
                       int((p.x + p.w) / TILE_SIZE) - 1) for p in level.platforms]
        self.ids = {ledge: i for i, ledge in enumerate(self.nodes)}
        a = np.asarray(self.nodes)
        rows, left, right = a.T
        self.centers = np.column_stack(((left + right + 1) * TILE_SIZE / 2,
                                        rows * TILE_SIZE))
        gem_x = level.gem.x + level.gem.w / 2
        gem_y = level.gem.y + level.gem.h
        gap_to_gem = np.maximum(np.maximum(left * TILE_SIZE - gem_x,
                                          gem_x - (right + 1) * TILE_SIZE), 0)
        self.gem = int(np.argmin(np.where(rows * TILE_SIZE >= gem_y,
                                         gap_to_gem + rows * TILE_SIZE - gem_y, np.inf)))
        window = build_jump_table().window
        self.edges = []
        self.incoming = [[] for _ in a]
        self.edge_cost = {}
        for i, (row, lo, hi) in enumerate(a):
            gaps = np.maximum(np.maximum(left - hi - 1, lo - right - 1), 0)
            vertical = row - rows
            nearby = np.flatnonzero((gaps <= 6) & (vertical >= -8) & (vertical <= 5))
            options = [j for j in nearby if j != i and window.get((gaps[j], vertical[j]), 0)]
            self.edges.append(np.asarray(options, dtype=np.int64))
            for j in options:
                cost = abs(self.centers[i] - self.centers[j]).sum() + TILE_SIZE
                self.incoming[j].append((i, cost))
                self.edge_cost[i, j] = cost
        self.cost = self.distances_to_gem()

        native = level_raster(level).astype(np.float32)
        coarse = F.adaptive_avg_pool2d(torch.from_numpy(native), (20, 30)).numpy()
        features = []
        for grid in (native, coarse):
            _, h, w = grid.shape
            xs = (self.centers[:, 0] / level.width * w).astype(int)
            # Sample geometry around the space above the surface.
            ys = ((self.centers[:, 1] - TILE_SIZE) / level.height * h).astype(int)
            padded = np.pad(grid, ((0, 0), (1, 1), (1, 1)))
            features.append(np.stack([
                padded[:, np.clip(ys, 0, h - 1) + dy, np.clip(xs, 0, w - 1) + dx].T
                for dy in range(3) for dx in range(3)
            ], axis=1).reshape(len(a), -1))
        route_distance = np.abs(self.centers - [gem_x, gem_y]).sum(axis=1)
        self.static = np.column_stack((
            (right - left + 1) / 8,
            np.asarray([len(e) for e in self.edges]) / 8,
            route_distance / 640,
            np.minimum(self.cost / 640, 5),
            np.isfinite(self.cost),
            *features,
        )).astype(np.float32)
        self.rows = {}
        for i, node in enumerate(self.nodes):
            self.rows.setdefault(node[0], []).append(i)

    def distances_to_gem(self, penalties=None):
        costs = np.full(len(self.nodes), np.inf)
        costs[self.gem] = 0.
        queue = [(0., self.gem)]
        while queue:
            cost, j = heapq.heappop(queue)
            if cost != costs[j]:
                continue
            for i, step in self.incoming[j]:
                candidate = cost + step
                if penalties is not None:
                    candidate += penalties.get((i, j), 0)
                if candidate < costs[i]:
                    costs[i] = candidate
                    heapq.heappush(queue, (candidate, i))
        return costs

    def support(self, game):
        player = game.player
        if not player.grounded:
            return None
        return self.support_at(player.x, player.y + player.h, player.w)

    def support_at(self, x, foot, width):
        if foot % TILE_SIZE:
            return None
        matches = []
        for i in self.rows.get(int(foot / TILE_SIZE), []):
            _, left, right = self.nodes[i]
            overlap = min(x + width, (right + 1) * TILE_SIZE) - max(x, left * TILE_SIZE)
            if overlap > 0:
                matches.append((overlap, i))
        return max(matches)[1] if matches else None

    def features(self, ids, game, *, progress_from=None):
        pos = [game.player.x + game.player.w / 2, game.player.y + game.player.h]
        offsets = (self.centers[ids] - pos) / 128
        fields = [offsets, np.abs(offsets), self.static[ids]]
        if progress_from is not None:
            progress = np.zeros(len(ids))
            remaining = self.cost[ids]
            finite = np.isfinite(remaining)
            if np.isfinite(self.cost[progress_from]):
                progress[finite] = np.tanh((self.cost[progress_from] - remaining[finite]) / 128)
                progress[~finite] = -1.
            fields.append(progress)
        return np.column_stack(fields).astype(np.float32)


def collect(seed, *, relative_cost=False):
    index = seed - TRAIN_SEEDS.start
    config = PRESETS['large'] if index < 64 else INTERMEDIATE
    if index % 2:
        config = replace(config, difficulty=0.7)
    level = generate_level(seed, config)
    ledges = Ledges(level)
    route = [tuple(w) for w in level.metadata['waypoints']]
    next_target, last_pair = 0, None
    labels = []
    missing = 0

    def observe(game, moves, visits):
        nonlocal next_target, last_pair, missing
        while next_target < len(route) and on_waypoint(game, route[next_target]):
            next_target += 1
        if not game.has_gem and next_target < len(route):
            origin = ledges.support(game)
            goal = ledges.ids.get(route[next_target])
            pair = origin, next_target
            if pair != last_pair:
                last_pair = pair
                ids = ledges.edges[origin] if origin is not None else np.empty(0, dtype=int)
                target = np.flatnonzero(ids == goal) if goal is not None else []
                if len(target):
                    origin_feature = origin if relative_cost else None
                    labels.append((ledges.features(ids, game, progress_from=origin_feature),
                                   int(target[0])))
                else:
                    missing += 1
        return torch.empty(len(moves), 0)

    episode = play(level, 'waypoints', max_moves=MOVE_LIMIT, extra_features=observe)
    verify_episode(level, episode)
    return dict(seed=seed, tiles=[config.cols, config.rows], difficulty=config.difficulty,
                labels=len(labels), missing=missing, win=episode['win']), labels


def train(labels, out, *, relative_cost=False):
    width = max(len(x) for x, _ in labels)
    inputs = labels[0][0].shape[1]
    observations = torch.zeros(len(labels), width, inputs)
    targets = torch.tensor([label for _, label in labels])
    valid = torch.zeros(len(labels), width, dtype=torch.bool)
    for i, (rows, _) in enumerate(labels):
        observations[i, :len(rows)] = torch.from_numpy(rows)
        valid[i, :len(rows)] = True
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = make_model(inputs - int(relative_cost))
        if relative_cost:
            original = model[0]
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                expanded = torch.nn.Linear(inputs, original.out_features)
                expanded.weight[:, :-1].copy_(original.weight)
                expanded.weight[:, -1].zero_()
                expanded.bias.copy_(original.bias)
            model[0] = expanded
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        updates = 0
        while updates < UPDATES:
            for indices in torch.randperm(len(labels)).split(128):
                logits = model(observations[indices]).squeeze(-1)
                loss = F.cross_entropy(logits.masked_fill(~valid[indices], -torch.inf),
                                       targets[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                updates += 1
                if updates == UPDATES:
                    break
        checkpoint = dict(inputs=inputs, weights=model.state_dict())
        if relative_cost:
            checkpoint['relative_cost'] = True
        torch.save(checkpoint, out / f'waypoint_s{seed}.pt')
        print('trained waypoint', seed, flush=True)


class WaypointRoute:
    replan_on_deviation = False

    def __init__(self, ledges):
        self.ledges = ledges
        self.origin = self.target = None
        self.step = 0
        self.cooldown = {}
        self.failures = Counter()
        self.visits = Counter()
        self.last_support = None
        self.stats = Counter()

    def record_failure(self, edge):
        self.cooldown[edge] = self.step + RETRY_DELAY
        self.failures[edge] += 1
        self.stats['abandoned'] += 1

    def __call__(self, game):
        self.step += 1
        ledges = self.ledges
        source = ledges.support(game)
        if source != self.last_support:
            self.visits[source] += 1
            self.last_support = source
        if self.target is not None:
            waypoint = ledges.nodes[self.target]
            remaining = distance(game.player.x, game.player.y, waypoint_goal(game, waypoint))
            if on_waypoint(game, waypoint):
                self.stats['reached'] += 1
            else:
                if remaining <= self.best - EPSILON:
                    self.best, self.last_progress = remaining, self.step
                deviated = self.replan_on_deviation and source not in (None, self.origin)
                if (not deviated and self.step - self.last_progress < STALL
                        and self.step - self.start < MAX_ATTEMPT):
                    return waypoint
                self.record_failure((self.origin, self.target))
                self.stats['deviations'] += deviated
            self.target = None
        if source is None or source == ledges.gem:
            return None
        ids = [i for i in ledges.edges[source]
               if self.cooldown.get((source, i), 0) <= self.step]
        if not ids:
            return None
        self.target = self.choose(source, ids, game)
        if self.target is None:
            return None
        self.origin = source
        self.start = self.last_progress = self.step
        waypoint = ledges.nodes[self.target]
        self.best = distance(game.player.x, game.player.y, waypoint_goal(game, waypoint))
        self.stats['selected'] += 1
        return waypoint


class LearnedRoute(WaypointRoute):
    def __init__(self, ledges, checkpoint):
        super().__init__(ledges)
        data = torch.load(checkpoint, weights_only=True, map_location='cpu')
        self.relative_cost = data.get('relative_cost', False)
        self.model = make_model(data['inputs']).eval()
        self.model.load_state_dict(data['weights'])

    def choose(self, source, ids, game):
        origin_feature = source if self.relative_cost else None
        rows = self.ledges.features(ids, game, progress_from=origin_feature)
        logits = self.model(torch.from_numpy(rows)).flatten().tolist()
        return max(zip(logits, ids), key=lambda x: x[0] - min(self.visits[x[1]], 5))[1]


def evaluate(job, config):
    seed, frozen, trained = job
    level = generate_level(seed, config)
    ledges = Ledges(level)
    paths = {f'{variant}_s{s}': (variant, frozen / f'{variant}_s{s}.pt')
             for variant in ('map', 'guided') for s in SEEDS}
    rows = evaluate_level(seed, level, paths)
    for s in SEEDS:
        planner = LearnedRoute(ledges, trained / f'waypoint_s{s}.pt')
        name = f'learned_s{s}'
        row, = evaluate_level(seed, level, {name: ('guided', frozen / f'guided_s{s}.pt')},
                              waypoint_selector=planner)
        rows.append(dict(route=dict(planner.stats), **row))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
                        default=Path('runs/platform_global_transfer_v1/checkpoints'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    prepare_worker()
    labels = []
    summary = {}
    with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
        with (args.out / 'training.jsonl').open('x') as log:
            for i, (info, samples) in enumerate(pool.map(collect, TRAIN_SEEDS), 1):
                labels.extend(samples)
                print(json.dumps(info), file=log, flush=True)
                if i % 16 == 0:
                    print('collected', i, len(labels), flush=True)
        train(labels, args.out)
        jobs = [(seed, args.source, args.out) for seed in TEST_SEEDS]
        for panel, config in PANELS.items():
            episodes = []
            with (args.out / f'{panel}.jsonl').open('x') as log:
                for i, rows in enumerate(pool.map(partial(evaluate, config=config), jobs), 1):
                    for row in rows:
                        print(json.dumps(row), file=log)
                    log.flush()
                    episodes.extend(rows)
                    if i % 8 == 0:
                        print(panel, i, flush=True)
            summary[panel] = summarize(episodes, TEST_SEEDS,
                                       variants=('map', 'learned', 'guided'))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
