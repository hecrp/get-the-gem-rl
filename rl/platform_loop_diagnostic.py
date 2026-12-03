"""Replay held-out episodes with one change at the first detected loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from pcg import PRESETS, generate_level
from .platform_experiment import MOVE_LIMIT, load, prepare_worker
from .platform_policy import play
from .platform_targeted import LoopLabels


class FirstLoop:
    def __init__(self):
        self.labels = LoopLabels()
        self.event = None

    def __call__(self, step, waypoint, start, moves, picked, matrix, label):
        if self.event is not None:
            return None
        self.labels(step, waypoint, start, moves, picked, matrix, label)
        if self.labels.targeted:
            self.event = dict(selection=step + 1, frame=start.step_count,
                              waypoint=waypoint, carrying=start.gem_collected,
                              origin=[start.player_x, start.player_y],
                              original_destination=moves[picked].position,
                              expert_destination=moves[label].position)
            return label


def compare(job):
    panel, checkpoint, original = job
    seed = original['seed']
    level = generate_level(seed, PRESETS['large'])
    observer = FirstLoop()
    result = play(level, 'learned', load(checkpoint), max_moves=MOVE_LIMIT,
                  correction_observer=observer)
    prefix = observer.event['frame'] if observer.event else len(original['actions'])
    assert result['actions'][:prefix] == original['actions'][:prefix]
    if observer.event is None:
        assert result['actions'] == original['actions']
    control = {key: original[key] for key in ('win', 'gem', 'timeout')}
    control.update(frames=len(original['actions']), moves=len(original['choices']))
    return dict(panel=panel, seed=seed, clock=level.max_steps, event=observer.event,
                control=control, intervention=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = []
    for panel, mode in [('platform_v3', 'expert_s3'), ('platform_v4', 'expert_s1')]:
        run = args.runs / panel
        checkpoint = run / f'{mode}.pt'
        for line in (run / 'episodes.jsonl').read_text().splitlines():
            row = json.loads(line)
            if row['mode'] == mode:
                jobs.append((panel, checkpoint, row))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker) as workers:
        with (args.out / 'episodes.jsonl').open('x') as log:
            for i, row in enumerate(workers.map(compare, jobs), 1):
                print(json.dumps(row), file=log, flush=True)
                if i % 16 == 0:
                    print(f'{i}/{len(jobs)}', flush=True)


if __name__ == '__main__':
    main()
