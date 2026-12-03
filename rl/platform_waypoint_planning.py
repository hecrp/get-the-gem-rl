"""Compare explicit graph planning and relative-cost imitation on unseen maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import median

from game.constants import PLAYER_H, PLAYER_W
from pcg import PRESETS, generate_level
from .platform_experiment import prepare_worker
from .platform_global_map import SEEDS, evaluate_level, summarize
from .platform_waypoint_learning import TRAIN_SEEDS, LearnedRoute, Ledges, WaypointRoute, collect, train


TEST_SEEDS = range(10_400_000, 10_400_032)
VARIANTS = ('learned', 'planned', 'relative', 'guided')
FAILURE_COST = 128


class ShortestRoute(WaypointRoute):
    replan_on_deviation = True

    def __init__(self, ledges):
        super().__init__(ledges)
        self.penalties = {}
        self.cost = ledges.cost

    def record_failure(self, edge):
        super().record_failure(edge)
        self.penalties[edge] = FAILURE_COST * self.failures[edge]
        self.cost = self.ledges.distances_to_gem(self.penalties)

    def choose(self, source, ids, game):
        def route_cost(dest):
            edge = source, dest
            return self.ledges.edge_cost[edge] + self.penalties.get(edge, 0) + self.cost[dest]

        dest = min(ids, key=route_cost)
        return dest if math.isfinite(route_cost(dest)) else None


def count_revisits(ledges, choices):
    def platform(choice):
        x, y = choice['position']
        return ledges.support_at(x, y + PLAYER_H, PLAYER_W)

    before_pickup = (choice for choice in choices if not choice['gem'])
    entries = [node for node, _ in groupby(map(platform, before_pickup)) if node is not None]
    return dict(entries=len(entries), revisits=len(entries) - len(set(entries)))


def evaluate(job, *, preset, variants=VARIANTS):
    seed, frozen, baseline, trained = job
    level = generate_level(seed, PRESETS[preset])
    ledges = Ledges(level)
    rows = []
    for s in SEEDS:
        selectors = {
            'learned': lambda: LearnedRoute(ledges, baseline / f'waypoint_s{s}.pt'),
            'planned': lambda: ShortestRoute(ledges),
            'relative': lambda: LearnedRoute(ledges, trained / f'waypoint_s{s}.pt'),
            'guided': lambda: None,
        }
        for variant in variants:
            route = selectors[variant]()
            paths = {f'{variant}_s{s}': ('guided', frozen / f'guided_s{s}.pt')}
            row, = evaluate_level(seed, level, paths, waypoint_selector=route)
            row['outbound'] = count_revisits(ledges, row['choices'])
            if route is not None:
                row['route'] = dict(route.stats, failed_edges=len(route.failures),
                                    repeat_failures=sum(count - 1 for count in route.failures.values()))
            rows.append(row)
    return rows


def summarize_panel(rows, seeds=TEST_SEEDS, *, variants=VARIANTS):
    summary = summarize(rows, seeds, variants=variants)
    diagnostics = {}
    for variant in variants:
        subset = [row for row in rows if row['mode'].startswith(f'{variant}_')]
        misses = [r['outbound'] for r in subset if not r['gem'] and r['outbound']['entries']]
        failures = [row['route'] for row in subset if 'route' in row]
        diagnostics[variant] = dict(
            missed_gem_with_ledge_entries=len(misses),
            median_revisit_fraction_on_misses=median(
                r['revisits'] / r['entries'] for r in misses) if misses else None,
            abandoned_targets=sum(r.get('abandoned', 0) for r in failures),
            repeat_failures=sum(r['repeat_failures'] for r in failures))
    summary['diagnostics'] = diagnostics
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', type=Path,
                        default=Path('runs/platform_global_transfer_v1/checkpoints'))
    parser.add_argument('--baseline', type=Path, default=Path('runs/platform_waypoint_learning_v1'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    prepare_worker()
    labels, summary = [], {}
    with ProcessPoolExecutor(args.workers, initializer=prepare_worker) as pool:
        with (args.out / 'training.jsonl').open('x') as log:
            for i, (info, samples) in enumerate(
                    pool.map(partial(collect, relative_cost=True), TRAIN_SEEDS), 1):
                labels.extend(samples)
                print(json.dumps(info), file=log, flush=True)
                if i % 32 == 0:
                    print('collected', i, len(labels), flush=True)
        train(labels, args.out, relative_cost=True)
        jobs = [(s, args.frozen, args.baseline, args.out) for s in TEST_SEEDS]
        for preset in ('large', 'huge'):
            episodes = []
            with (args.out / f'{preset}.jsonl').open('x') as log:
                for i, rows in enumerate(pool.map(partial(evaluate, preset=preset), jobs), 1):
                    for row in rows:
                        print(json.dumps(row), file=log)
                    log.flush()
                    episodes.extend(rows)
                    if i % 8 == 0:
                        print(preset, i, flush=True)
            summary[preset] = summarize_panel(episodes)
            (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
