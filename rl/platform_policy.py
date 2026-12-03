"""Select simulator-validated moves between grounded states."""
import argparse
from collections import Counter, defaultdict
import heapq
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn

from game import Action, Game
from game.constants import TILE_SIZE
from pcg import PRESETS, generate_level

MAX_MOVES = 180


@dataclass(frozen=True)
class Move:
    actions: tuple
    state: object

    @property
    def position(self):
        return self.state.player_x, self.state.player_y


def simulate(game, start, lead, move, jump, coast):
    """Stop the move at its first landing, at pickup, or after walking."""
    game.load_state(start)
    airborne = False
    actions = []
    if jump is None:
        schedule = [move] * lead + [move] * 64
    else:
        schedule = [move] * lead + [jump] + [move] * coast + [Action.NOOP] * 63
    for i, action in enumerate(schedule):
        game.step(action)
        actions.append(int(action))
        if game.is_done:
            return Move(tuple(actions), game.save_state()) if game.is_won else None
        airborne |= not game.player.grounded
        if game.player.grounded and (airborne or
                (jump is None and (i + 1 >= lead or game.has_gem != start.gem_collected))):
            return Move(tuple(actions), game.save_state())
        if jump is not None and i < lead and airborne:
            return None
    return None


def candidates(game, start, *, probes=False, effort=None):
    options = {}

    def add(move):
        if effort is not None:
            effort[0] += game.step_count - start.step_count
        if move is None:
            return
        state = move.state
        key = (*move.position, state.gem_collected, state.won)
        if key == (start.player_x, start.player_y, start.gem_collected, start.won):
            return
        if key not in options or len(move.actions) < len(options[key].actions):
            options[key] = move

    for walk, jump in ((Action.LEFT, Action.LEFT_JUMP), (Action.RIGHT, Action.RIGHT_JUMP)):
        timings = ((0, 45), (10, 45)) if probes else (
            (lead, coast) for lead in (0, 5, 10, 15) for coast in (7, 15, 24, 45)
        )
        for lead, coast in timings:
            add(simulate(game, start, lead, walk, jump, coast))
        for stride in ((16,) if probes else (8, 16, 24)):
            add(simulate(game, start, stride, walk, None, 0))
    add(simulate(game, start, 0, Action.NOOP, Action.JUMP, 0))
    game.load_state(start)
    return list(options.values())


def distance(x, y, goal):
    gx, gy = goal
    return abs(x - gx) + abs(y - gy)


def objective(game):
    rect = game.level.exit if game.has_gem else game.level.gem
    return rect.x + (rect.w - game.player.w) / 2, rect.y + rect.h - game.player.h


def waypoint_goal(game, waypoint):
    row, left, right = waypoint
    return ((left + right + 1) * TILE_SIZE - game.player.w) / 2, row * TILE_SIZE - game.player.h


def on_waypoint(game, waypoint):
    row, left, right = waypoint
    p = game.player
    return (p.y + p.h == row * TILE_SIZE and
            p.x < (right + 1) * TILE_SIZE and p.x + p.w > left * TILE_SIZE)


def position_key(x, y, carrying):
    return round(x / TILE_SIZE), round(y / TILE_SIZE), carrying


def features(game, moves, visits):
    x, y = game.player.x, game.player.y
    gx, gy = objective(game)
    rows = []
    for move in moves:
        mx, my = move.position
        state = move.state
        rows.append([(mx-x)/64, (my-y)/64, abs(mx-x)/64, abs(my-y)/64,
                     len(move.actions)/64, (gx-x)/240, (gy-y)/160,
                     (distance(x, y, (gx, gy)) - distance(mx, my, (gx, gy)))/64,
                     min(5, visits[position_key(mx, my, state.gem_collected)])/5,
                     float(game.has_gem), float(state.gem_collected), float(state.won)])
    return torch.tensor(rows, dtype=torch.float32)


class ReturnGraph:
    """Directed connections discovered by simulating the available moves."""

    def __init__(self):
        self.incoming = defaultdict(dict)
        self.traversals = Counter()

    def select(self, game, moves, scores):
        origin = position_key(game.player.x, game.player.y, False)[:2]
        destinations = [position_key(*move.position, False)[:2] for move in moves]
        for move, dest in zip(moves, destinations):
            if origin != dest:
                incoming = self.incoming[dest]
                incoming[origin] = min(incoming.get(origin, float('inf')), len(move.actions))
        index = max(range(len(moves)), key=scores.__getitem__)
        if game.has_gem:
            winning = next((i for i, move in enumerate(moves) if move.state.won), None)
            if winning is not None:
                return winning
            cost = self.return_costs(objective(game))
            planned = [
                (cost[dest] + len(move.actions) + 32*self.traversals[origin, dest], -scores[i], i)
                for i, (dest, move) in enumerate(zip(destinations, moves))
                if dest != origin and dest in cost and cost[dest] < cost.get(origin, float('inf'))
            ]
            if planned:
                index = min(planned)[2]
            else:
                index = max(range(len(moves)), key=lambda i:
                            scores[i] - self.traversals[origin, destinations[i]])
            self.traversals[origin, destinations[index]] += 1
        return index

    def return_costs(self, goal):
        costs = {node: 2 * distance(node[0]*TILE_SIZE, node[1]*TILE_SIZE, goal)
                 for node in self.incoming
                 if distance(node[0]*TILE_SIZE, node[1]*TILE_SIZE, goal) <= 3*TILE_SIZE}
        queue = [(cost, node) for node, cost in costs.items()]
        heapq.heapify(queue)
        while queue:
            cost, node = heapq.heappop(queue)
            if costs[node] != cost:
                continue
            for parent, frames in self.incoming.get(node, {}).items():
                candidate = cost + frames
                if candidate < costs.get(parent, float('inf')):
                    costs[parent] = candidate
                    heapq.heappush(queue, (candidate, parent))
        return costs


def teacher_choice(game, moves, goal, visits):
    scores = [-distance(*move.position, goal) - len(move.actions)*0.08
              - 32*visits[position_key(*move.position, move.state.gem_collected)]
              + 2000*(move.state.won or (move.state.gem_collected and not game.has_gem))
              for move in moves]
    return max(range(len(moves)), key=scores.__getitem__)


def play(level, mode, model=None, examples=None, *, max_moves=None, memory=False,
         corrections=None, correction_observer=None, extra_features=None, effort=None, select=None,
         rank_moves=None):
    game = Game(level, seed=0)
    scratch = Game(level, seed=0)
    visits = Counter()
    actions = []
    choices = []
    track_learner = corrections is not None or correction_observer is not None
    route = level.metadata['waypoints'] if mode == 'waypoints' or track_learner else []
    if rank_moves is None and memory:
        rank_moves = ReturnGraph().select
    waypoint = 0
    for step in range(MAX_MOVES if max_moves is None else max_moves):
        if game.is_done:
            break
        start = game.save_state()
        visits[position_key(start.player_x, start.player_y, game.has_gem)] += 1
        while waypoint < len(route) and on_waypoint(game, route[waypoint]):
            waypoint += 1
        if track_learner and not game.has_gem:
            for i in range(waypoint, len(route)):
                if on_waypoint(game, route[i]):
                    waypoint = i + 1
        moves = candidates(scratch, start, effort=effort)
        if not moves:
            break
        goal = objective(game)
        if waypoint < len(route) and not game.has_gem:
            goal = waypoint_goal(game, route[waypoint])
        matrix = features(game, moves, visits)
        if extra_features is not None:
            matrix = torch.cat((matrix, extra_features(game, moves, visits)), dim=1)
        if select is not None:
            index = select(matrix)
        elif model is None:
            index = teacher_choice(game, moves, goal, visits)
        else:
            with torch.no_grad():
                scores = model(matrix).flatten().tolist()
            index = (rank_moves(game, moves, scores) if rank_moves is not None
                     else max(range(len(moves)), key=scores.__getitem__))
        if corrections is not None and step % 4 == 0:
            corrections.append((matrix, teacher_choice(game, moves, goal, visits)))
        if correction_observer is not None:
            label = teacher_choice(game, moves, goal, visits)
            override = correction_observer(step, waypoint, start, moves, index, matrix, label)
            if override is not None:
                index = override
        if examples is not None:
            examples.append((matrix, index))
        picked = moves[index]
        actions.extend(picked.actions)
        choices.append(dict(position=picked.position, frames=len(picked.actions), options=len(moves),
                            gem=picked.state.gem_collected, waypoint=waypoint))
        game.load_state(picked.state)
    return dict(win=game.is_won, gem=game.has_gem, timeout=game.is_timeout,
                actions=actions, choices=choices)


def make_model(inputs=12):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 1))


def fit(examples, *, updates=None):
    inputs = examples[0][0].shape[1]
    model = make_model(inputs)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    width = max(len(x) for x, _ in examples)
    batch = torch.zeros(len(examples), width, inputs)
    valid = torch.zeros(len(examples), width, dtype=torch.bool)
    labels = torch.tensor([index for _, index in examples])
    for i, (matrix, _) in enumerate(examples):
        batch[i, :len(matrix)] = matrix
        valid[i, :len(matrix)] = True
    batches = (len(examples) + 127) // 128
    epochs = 12 if updates is None else (updates + batches - 1) // batches
    for _ in range(epochs):
        for indices in torch.randperm(len(examples)).split(128):
            logits = model(batch[indices]).squeeze(-1).masked_fill(~valid[indices], -torch.inf)
            optimizer.zero_grad()
            nn.functional.cross_entropy(logits, labels[indices]).backward()
            optimizer.step()
            if updates is not None:
                updates -= 1
                if updates == 0:
                    return model.eval()
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train-maps', type=int, default=32)
    parser.add_argument('--test-maps', type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(1)
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    samples = []
    with (args.out / 'training.jsonl').open('w') as output:
        for seed in range(200, 200 + args.train_maps):
            level = generate_level(seed, PRESETS['large'])
            result = play(level, 'waypoints', examples=samples)
            print(json.dumps(dict(seed=seed, **result)), file=output, flush=True)
    print('Training examples', len(samples), flush=True)
    model = fit(samples)
    torch.save(model.state_dict(), args.out / 'model.pt')
    with (args.out / 'episodes.jsonl').open('w') as output:
        for seed in range(9_300_000, 9_300_000 + args.test_maps):
            level = generate_level(seed, PRESETS['large'])
            for mode in ('greedy', 'waypoints', 'learned'):
                result = play(level, mode, model if mode == 'learned' else None)
                print(json.dumps(dict(seed=seed, mode=mode, **result)), file=output, flush=True)
            print(seed, flush=True)


if __name__ == '__main__':
    main()
