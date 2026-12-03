"""Compare local, global-map, and privileged waypoint observations by imitation."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from game.constants import TILE_SIZE
from pcg import PRESETS, generate_level
from .env import OUTSIDE, _rasterize
from .platform_experiment import MOVE_LIMIT, prepare_worker
from .platform_lookahead import Continuations, SEEDS, UPDATES, verify_episode
from .platform_policy import distance, make_model, on_waypoint, play, waypoint_goal

TRAIN_SEEDS = range(200, 328)
TEST_SEEDS = range(10_100_000, 10_100_096)
STRIDE = 2 * TILE_SIZE
VARIANTS = ('local', 'map', 'guided')
LOCAL = 15
GUIDED = 4
MAP_CHANNELS = 8


def level_raster(level):
    return _rasterize(level, 0, 0, STRIDE)[:OUTSIDE]


class Observations:
    def __init__(self, level, cost, *, guided=False, spatial=False, waypoint_selector=None):
        self.continuations = Continuations(level, cost)
        self.guided = guided
        self.spatial = spatial
        self.waypoint_selector = waypoint_selector
        self.waypoints = level.metadata['waypoints'] if guided and waypoint_selector is None else ()
        self.next_waypoint = 0

    def __call__(self, game, moves, visits):
        result = [self.continuations(game, moves, visits)]
        x, y = game.player.x, game.player.y
        if self.guided:
            i = self.next_waypoint
            while i < len(self.waypoints) and on_waypoint(game, self.waypoints[i]):
                i += 1
            self.next_waypoint = i
            waypoint = None
            if not game.has_gem:
                if self.waypoint_selector is not None:
                    waypoint = self.waypoint_selector(game)
                elif i < len(self.waypoints):
                    waypoint = self.waypoints[i]
            if waypoint is None:
                result.append(torch.zeros(len(moves), GUIDED))
            else:
                gx, gy = waypoint_goal(game, waypoint)
                before = distance(x, y, (gx, gy))
                result.append(torch.tensor([
                    ((gx - x) / 240, (gy - y) / 160,
                     (before - distance(*move.position, (gx, gy))) / 64, 1.)
                    for move in moves], dtype=torch.float32))
        if self.spatial:
            player = game.player

            def center(px, py):
                return ((2 * px + player.w) / game.level.width - 1,
                        (2 * py + player.h) / game.level.height - 1)

            result.append(torch.tensor([(*center(x, y), *center(*move.position))
                                        for move in moves], dtype=torch.float32))
        return torch.cat(result, dim=1)


class Selector(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.rank = make_model(LOCAL)
        extra = {'local': 0, 'guided': GUIDED, 'map': 3 * MAP_CHANNELS}[variant]
        if extra:
            first = self.rank[0]
            expanded = nn.Linear(LOCAL + extra, first.out_features)
            with torch.no_grad():
                expanded.weight[:, :LOCAL].copy_(first.weight)
                expanded.weight[:, LOCAL:].zero_()
                expanded.bias.copy_(first.bias)
            self.rank[0] = expanded
        if variant == 'map':
            layers = [nn.Conv2d(OUTSIDE + 1, MAP_CHANNELS, 2, stride=2), nn.ReLU()]
            for dilation in (1, 2, 4, 8):
                layers.extend([nn.Conv2d(MAP_CHANNELS, MAP_CHANNELS, 3, padding=dilation,
                                         dilation=dilation), nn.ReLU()])
            self.encoder = nn.Sequential(*layers)

    def forward(self, choices, geometry=None):
        if self.variant != 'map':
            return self.rank(choices).squeeze(-1)

        # Normalized coordinates of player and candidate centers. The player
        # is always the same across all candidates for this decision.
        player = choices[:, :1, LOCAL:LOCAL + 2]
        landings = choices[:, :, LOCAL + 2:LOCAL + 4]
        batch, _, height, width = geometry.shape
        size = player.new_tensor([width, height])
        xy = ((player[:, 0] + 1) * size / 2).long()
        positions = xy[:, 1].clamp(0, height - 1) * width + xy[:, 0].clamp(0, width - 1)
        marker = geometry.new_zeros(batch, height * width)
        marker.scatter_(1, positions[:, None], 1.)
        encoded = self.encoder(torch.cat((geometry, marker.view(batch, 1, height, width)), dim=1))
        points = torch.cat((player, landings), dim=1).unsqueeze(1)
        samples = F.grid_sample(encoded, points, padding_mode='border',
                                align_corners=False).squeeze(2).transpose(1, 2)
        context = torch.cat((samples[:, 0], encoded.amax(dim=(2, 3))), dim=1)
        context = context[:, None].expand(-1, choices.size(1), -1)
        return self.rank(torch.cat((choices[:, :, :LOCAL], samples[:, 1:], context),
                                   dim=-1)).squeeze(-1)


def collect(seed):
    level = generate_level(seed, PRESETS['large'])
    examples, cost = [], [0]
    teacher = play(level, 'waypoints', examples=examples, max_moves=MOVE_LIMIT,
                   effort=cost, extra_features=Observations(level, cost, guided=True, spatial=True))
    pickup = verify_episode(level, teacher)
    info = dict(seed=seed, win=teacher['win'], pickup=pickup, examples=len(examples),
                simulated_frames=cost[0])
    return info, level_raster(level), [(x.numpy(), label) for x, label in examples]


def train(out, data):
    maps = torch.from_numpy(np.stack([raster for raster, _ in data]))
    width = max(len(x) for _, examples in data for x, _ in examples)
    count = sum(len(examples) for _, examples in data)
    batch = torch.zeros(count, width, LOCAL + GUIDED + 4)
    valid = torch.zeros(count, width, dtype=torch.bool)
    labels, map_ids = [], []
    for map_id, (_, examples) in enumerate(data):
        for rows, target in examples:
            i = len(labels)
            batch[i, :len(rows)] = torch.from_numpy(rows)
            valid[i, :len(rows)] = True
            labels.append(target)
            map_ids.append(map_id)
    labels, map_ids = torch.tensor(labels), torch.tensor(map_ids)
    paths = {}
    for variant in VARIANTS:
        if variant == 'local':
            observations = batch[:, :, :LOCAL].contiguous()
        elif variant == 'guided':
            observations = batch[:, :, :LOCAL + GUIDED].contiguous()
        else:
            observations = torch.cat((batch[:, :, :LOCAL], batch[:, :, -4:]), dim=2)
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = Selector(variant)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
            order = torch.Generator().manual_seed(seed)
            updates = 0
            while updates < UPDATES:
                for indices in torch.randperm(count, generator=order).split(128):
                    geometry = maps[map_ids[indices]].float() if variant == 'map' else None
                    scores = model(observations[indices], geometry)
                    loss = F.cross_entropy(scores.masked_fill(~valid[indices], -torch.inf),
                                           labels[indices])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    updates += 1
                    if updates == UPDATES:
                        break
            name = f'{variant}_s{seed}'
            paths[name] = variant, out / f'{name}.pt'
            torch.save(model.state_dict(), paths[name][1])
            print('trained', name, flush=True)
    return paths


def evaluate(job, *, preset='large', max_moves=MOVE_LIMIT):
    seed, paths = job
    level = generate_level(seed, PRESETS[preset])
    return evaluate_level(seed, level, paths, max_moves=max_moves)


def evaluate_level(seed, level, paths, *, max_moves=MOVE_LIMIT, waypoint_selector=None):
    geometry = torch.from_numpy(level_raster(level)).unsqueeze(0).float()
    rows = []
    for name, (variant, path) in paths.items():
        model = Selector(variant).eval()
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        cost = [0]
        observations = Observations(level, cost, guided=variant == 'guided',
                                    spatial=variant == 'map', waypoint_selector=waypoint_selector)
        raster = geometry if variant == 'map' else None
        start = perf_counter()
        with torch.inference_mode():
            result = play(level, 'learned', max_moves=max_moves, effort=cost,
                          extra_features=observations,
                          select=lambda matrix: model(matrix.unsqueeze(0), raster).argmax().item())
        rows.append(dict(seed=seed, mode=name, seconds=perf_counter() - start,
                         pickup=verify_episode(level, result), clock=level.max_steps,
                         simulated_frames=cost[0], **result))
    return rows


def summarize(rows, seeds=TEST_SEEDS, *, variants=VARIANTS):
    panels = defaultdict(dict)
    for row in rows:
        panels[row['mode']][row['seed']] = row
    expected = set(seeds)
    if set(panels) != {f'{variant}_s{s}' for variant in variants for s in SEEDS} or any(
            set(panel) != expected for panel in panels.values()) or len(rows) != (
                len(variants) * len(SEEDS) * len(expected)):
        raise ValueError('Expected one episode per map, variant and initialization')

    results = {}
    for name, panel in panels.items():
        episodes = list(panel.values())
        results[name] = dict(
            wins=sum(row['win'] for row in episodes),
            pickups=sum(row['gem'] for row in episodes),
            capped=sum(len(row['choices']) == MOVE_LIMIT and not row['win'] for row in episodes),
            mean_pickup_clock_fraction=mean(
                (row['clock'] if row['pickup'] is None else row['pickup']) / row['clock']
                for row in episodes),
            simulated_frames=sum(row['simulated_frames'] for row in episodes),
            seconds=sum(row['seconds'] for row in episodes))

    comparisons = {}
    baseline, *alternatives = variants
    for variant in alternatives:
        pairs = [(panels[f'{baseline}_s{s}'][seed], panels[f'{variant}_s{s}'][seed])
                 for seed in seeds for s in SEEDS]
        deltas = [sum(int(b['win']) - int(a['win'])
                      for a, b in pairs[i:i + len(SEEDS)])
                  for i in range(0, len(pairs), len(SEEDS))]
        rng = random.Random(1)
        samples = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(pairs)
                         for _ in range(10_000))
        timings = [b['pickup'] - a['pickup'] for a, b in pairs if a['gem'] and b['gem']]
        comparisons[variant] = dict(
            wins_gained=sum(b['win'] and not a['win'] for a, b in pairs),
            wins_lost=sum(a['win'] and not b['win'] for a, b in pairs),
            pickups_gained=sum(b['gem'] and not a['gem'] for a, b in pairs),
            pickups_lost=sum(a['gem'] and not b['gem'] for a, b in pairs),
            shared_pickups=len(timings),
            median_shared_pickup_frame_change=median(timings) if timings else None,
            win_delta_bootstrap_95=[samples[250], samples[9750]])
    return dict(maps=len(expected), initialization_seeds=SEEDS, results=results,
                **{f'paired_vs_{baseline}': comparisons})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--training-threads', type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = []
    with (args.out / 'training.jsonl').open('x') as log:
        with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
            for info, raster, examples in pool.map(collect, TRAIN_SEEDS):
                print(json.dumps(info), file=log, flush=True)
                data.append((raster, examples))
                if len(data) % 16 == 0:
                    print('collected', len(data), flush=True)
    torch.set_num_threads(args.training_threads)
    paths = train(args.out, data)
    episodes = []
    with (args.out / 'episodes.jsonl').open('x') as log:
        with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
            for i, rows in enumerate(pool.map(evaluate, [(s, paths) for s in TEST_SEEDS]), 1):
                for row in rows:
                    print(json.dumps(row), file=log, flush=True)
                episodes.extend(rows)
                if i % 8 == 0:
                    print('evaluated', i, flush=True)
    (args.out / 'summary.json').write_text(json.dumps(summarize(episodes), indent=2) + '\n')


if __name__ == '__main__':
    main()
