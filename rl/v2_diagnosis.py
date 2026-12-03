"""Reproducible, paired evaluation of saved policies on Get the Gem levels.

panel: freeze naturally sampled or equally stratified levels.
play: evaluate one checkpoint, save per-decision traces and verify witnesses.
branch: replay a policy prefix and let the partial-map explorer attempt the return.
doors: compare the same policies on two witnessed door placements per map.
"""
import argparse
import hashlib
import json
import os
from argparse import Namespace
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from game import Game, Level
from game.constants import PLAYER_H, TILE_SIZE
from game.level import level_hash
from game.replay import rle_encode, simulate_replay
from game.replay_store import _locked, atomic_write_json as write_json, atomic_write_text, read_jsonl
from pcg import ALL_PRESETS, LevelDistribution
from rl.env import GRID_CHANNELS
from rl.oracle_explorer import Explorer
from rl.ppo import Agent, make_vec_env


def layout(level):
    rooms = level.metadata.get('rooms')
    if isinstance(rooms, list):                        # pcg.rooms: by exits, e.g. 'rooms 2up/1right'
        up = sum(r['exit'] == 'up' for r in rooms)
        return f"rooms {up}up/{len(rooms) - 1 - up}right"
    start = 'floor' if level.player_spawn[1] + PLAYER_H == level.height - 2 * TILE_SIZE else 'ledge'
    door = 'route' if level.metadata.get('door_waypoint', 0) else 'spawn'
    return f'{start}/{door}'


def make_panel(args):
    dist = LevelDistribution(ALL_PRESETS[args.preset], args.start_seed)
    counts, maps = Counter(), []
    args.out.mkdir(parents=True, exist_ok=False)
    for i in range(args.count * 100):
        level = dist.get(i)
        group = layout(level)
        if args.balanced and counts[group] >= args.count // 4:
            continue
        seed = args.start_seed + i
        write_json(args.out / f'{seed}.json', level.to_dict())
        maps.append(dict(seed=seed, file=f'{seed}.json', layout=group, hash=level_hash(level)))
        counts[group] += 1
        if len(maps) == args.count:
            break
    if len(maps) != args.count:
        raise RuntimeError(f'insufficient maps in strata: {counts}')
    write_json(args.out / 'panel.json', dict(preset=args.preset, balanced=args.balanced, maps=maps))
    print(f'{len(maps)} maps: {counts}', flush=True)


def load_map(folder, entry):
    level = Level.from_json(folder / entry['file'])
    if level_hash(level) != entry['hash']:
        raise ValueError(f"map changed: {entry['file']}")
    return level


def load_agent(folder, config, space):
    agent = Agent(space['grid'].shape, space['vec'].shape[0], 6,
                  recurrent=config.recurrent, compact=config.compact_encoder)
    weights = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    agent.load_state_dict(weights['model'])
    return agent.eval()


def play_batch(agent, config, entries, levels, out, action_seed):
    # A fresh exploration wrapper per episode also resets lifelong reward counters.
    vec = make_vec_env(levels, len(levels), config)
    envs = vec.envs
    obs, metadata, actions, traces, logits, digests = [], [], [], [], [], []
    generators = []
    for env, level, entry in zip(envs, levels, entries):
        seed = entry['seed']
        ob, _ = env.reset(seed=seed, options={'level': level})
        obs.append(ob)
        generators.append(np.random.default_rng([action_seed, seed]))
        metadata.append(dict(seed=seed, layout=entry['layout'], hash=entry['hash'],
                             first_door=None, first_gem=None, pickup=None, door_at_pickup=None,
                             return_to_spawn=None, game_reward=0., novelty_reward=0.))
        actions.append([])
        traces.append([])
        logits.append([])
        digests.append(hashlib.sha256())
    memory = agent.initial_memory(len(envs))
    active = list(range(len(envs)))
    n_base = len(GRID_CHANNELS)
    coarse = int(config.coarse_view)
    door_channels = [GRID_CHANNELS.index('door') + j*n_base for j in range(1 + coarse)]
    gem_channels = [GRID_CHANNELS.index('gem') + j*n_base for j in range(1 + coarse)]
    while active:
        grids = torch.from_numpy(np.stack([obs[i]['grid'] for i in active]))
        vectors = torch.from_numpy(np.stack([obs[i]['vec'] for i in active]))
        features, next_mem = agent.step_features(grids, vectors, None if memory is None else memory[active])
        if memory is not None:
            memory[active] = next_mem
        scores = agent.actor(features)
        probabilities = scores.softmax(-1).numpy()
        live = []
        for j, i in enumerate(active):
            env, level, row = envs[i], levels[i], metadata[i]
            g = env.unwrapped.game
            grid = obs[i]['grid']
            digests[i].update(grid.tobytes())
            digests[i].update(obs[i]['vec'].tobytes())
            door, gem = bool(grid[door_channels].any()), bool(grid[gem_channels].any())
            mark = int(grid[-2].any()) if getattr(config, 'landmarks', False) else -1
            if door and row['first_door'] is None:
                row['first_door'] = g.step_count
            if gem and row['first_gem'] is None:
                row['first_gem'] = g.step_count
            if g.has_gem and row['door_at_pickup'] is None:
                row['door_at_pickup'] = ('unseen' if row['first_door'] is None else
                                         {1:'in_crop', 0:'off_crop', -1:'seen_without_marker'}[mark])
            x, y = g.player.x, g.player.y
            if g.has_gem and row['return_to_spawn'] is None and np.hypot(
                    x-level.player_spawn[0], y-level.player_spawn[1]) <= 3*TILE_SIZE:
                row['return_to_spawn'] = g.step_count
            traces[i].append((g.step_count, x, y, g.player.grounded, g.has_gem, door, gem, mark))
            # A separate stream for each map is independent of batching and episode duration.
            action = min(5, int(np.searchsorted(np.cumsum(probabilities[j], dtype=float),
                                                generators[i].random(), side='right')))
            actions[i].append(action)
            logits[i].append(scores[j].numpy().copy())
            obs[i], reward, term, trunc, info = env.step(action)
            base_reward = info.get('game_reward', reward)
            row['game_reward'] += base_reward
            row['novelty_reward'] += reward - base_reward
            if info['gem_collected_event']:
                row['pickup'] = g.step_count
            if not (term or trunc):
                live.append(i)
                continue
            row.update(outcome=g.end_reason, frames=g.step_count, max_frames=g.max_steps,
                       end_xy=[g.player.x, g.player.y], obs_sha256=digests[i].hexdigest())
            trace = out / f"{row['seed']}.npz"
            temp = trace.with_suffix('.tmp.npz')
            np.savez_compressed(temp, actions=np.asarray(actions[i], np.uint8),
                                decisions=np.asarray(traces[i], np.float64), logits=logits[i])
            os.replace(temp, trace)
            row['trace'] = trace.name
        active = live
    vec.close()
    return metadata


def verify_episode(level, row, trace):
    g = Game(level, seed=row['seed'])
    for action, state in zip(trace['actions'], trace['decisions'], strict=True):
        if (g.step_count, g.player.x, g.player.y, g.player.grounded, g.has_gem) != tuple(state[:5]):
            raise AssertionError(f"divergent replay at {g.step_count}")
        for _ in range(4):
            g.step(int(action))
            if g.is_done:
                break
    if (g.end_reason, g.step_count, [g.player.x, g.player.y]) != (
            row['outcome'], row['frames'], row['end_xy']):
        raise AssertionError('divergent final state')


def verify_policy(agent, config, level, row, trace):
    """Independent single-slot reconstruction, including GRU and all map channels."""
    vec = make_vec_env([level], 1, config)
    env = vec.envs[0]
    obs, _ = env.reset(seed=row['seed'], options={'level':level})
    mem = agent.initial_memory(1)
    digest = hashlib.sha256()
    for action, scores in zip(trace['actions'], trace['logits'], strict=True):
        digest.update(obs['grid'].tobytes())
        digest.update(obs['vec'].tobytes())
        features, mem = agent.step_features(torch.from_numpy(obs['grid'][None]),
                                            torch.from_numpy(obs['vec'][None]), mem)
        np.testing.assert_allclose(agent.actor(features)[0].numpy(), scores, rtol=2e-5, atol=2e-4)
        obs, *_ = env.step(int(action))
    vec.close()
    if digest.hexdigest() != row['obs_sha256']:
        raise AssertionError('observation reconstruction differs')


def play(args):
    with _locked(args.out / '.evaluation.lock'):
        _play(args)


@torch.inference_mode()
def _play(args):
    manifest = json.loads((args.panel / 'panel.json').read_text())
    entries = manifest['maps']
    model_file = args.model / 'model.pt'
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    config = Namespace(**json.loads((args.model / 'config.json').read_text()))
    if config.frame_skip != 4:
        raise ValueError('this experiment requires four frames per decision')
    if not entries:
        raise ValueError('empty evaluation panel')
    settings = dict(model=str(args.model.resolve()), model_sha256=digest,
               panel=str(args.panel.resolve()), action_seed=args.action_seed, batch=args.batch,
               torch=str(torch.__version__), trace_columns=['frame','x','y','grounded','has_gem',
                                                          'door_visible','gem_visible','door_marker'])
    provenance = args.out / 'config.json'
    if provenance.exists() and json.loads(provenance.read_text()) != settings:
        raise ValueError(f'{args.out}: incompatible prior evaluation')
    write_json(provenance, settings)
    path = args.out / 'episodes.jsonl'
    rows, _ = read_jsonl(path)
    for row, entry in zip(rows, entries):
        if (row.get('seed'), row.get('hash')) != (entry['seed'], entry['hash']):
            raise ValueError(f'{args.out}: panel differs from recorded episodes')
    if len(rows) > len(entries):
        raise ValueError('recorded more episodes than requested')
    if len(rows) != len(entries):
        # Recreate an interrupted batch with exactly its original inference shape.
        rows = rows[:len(rows) // args.batch * args.batch]
    atomic_write_text(path, ''.join(json.dumps(r) + '\n' for r in rows))
    torch.set_num_threads(1)
    probe = make_vec_env([load_map(args.panel, entries[0])], 1, config)
    agent = load_agent(args.model, config, probe.single_observation_space)
    probe.close()
    with path.open('a', buffering=1) as results:
        for start in range(len(rows), len(entries), args.batch):
            batch = entries[start:start + args.batch]
            levels = [load_map(args.panel, entry) for entry in batch]
            records = play_batch(agent, config, batch, levels, args.out, args.action_seed)
            for j, (level, row) in enumerate(zip(levels, records)):
                with np.load(args.out / row['trace']) as trace:
                    verify_episode(level, row, trace)
                    if j == 0:
                        verify_policy(agent, config, level, row, trace)
                row['policy_replay_checked'] = j == 0
                results.write(json.dumps(row)+'\n')
                rows.append(row)
            print(f'{args.model.name}: {len(rows)}/{len(entries)}', flush=True)
    groups = {}
    for name in ['all', *sorted({r['layout'] for r in rows})]:
        sample = [r for r in rows if name == 'all' or r['layout'] == name]
        groups[name] = dict(n=len(sample), outcomes=dict(Counter(r['outcome'] for r in sample)),
                            gem_seen=sum(r['first_gem'] is not None for r in sample),
                            picked_up=sum(r['pickup'] is not None for r in sample),
                            pickup_door=dict(Counter(r['door_at_pickup'] for r in sample
                                                     if r['door_at_pickup'] is not None)))
    write_json(args.out / 'summary.json', groups)


class WitnessExplorer(Explorer):
    """Keep the buttons the planner actually executed, including partial final blocks."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.buttons = []

    def _execute(self, frames):
        start = self.game.step_count
        ended = super()._execute(frames)
        used = frames[:self.game.step_count - start]
        for i in range(0, len(used), self.frame_skip):
            block = used[i:i+self.frame_skip]
            if len(set(block)) != 1 or (len(block) != self.frame_skip and not self.game.is_done):
                raise AssertionError('oracle used a sub-decision movement')
            self.buttons.append(int(block[0]))
        return ended


def advance(game, action):
    for _ in range(4):
        game.step(int(action))
        if game.is_done:
            break


def oracle_return(args):
    settings = json.loads((args.episodes / 'config.json').read_text())
    folder = Path(settings['panel'])
    panel = {m['seed']:m for m in json.loads((folder / 'panel.json').read_text())['maps']}
    failures = [r for r in map(json.loads, (args.episodes / 'episodes.jsonl').read_text().splitlines())
                if r['pickup'] is not None and r['outcome'] != 'won' and r['pickup'] < r['frames']]
    np.random.default_rng(71).shuffle(failures)
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for row in failures[:args.count]:
        level = load_map(folder, panel[row['seed']])
        with np.load(args.episodes / row['trace']) as trace:
            verify_episode(level, row, trace)
            actions = trace['actions']
        explorer = WitnessExplorer(level, game=Game(level, seed=row['seed']))
        prefix = []
        for a in actions:
            advance(explorer.game, a)
            prefix.append(int(a))
            explorer._look()
            if explorer.game.has_gem:
                break
        if explorer.game.step_count != row['pickup']:
            raise AssertionError('pickup replay differs')
        result = explorer.run()
        if result['outcome'] == 'won':
            game = Game(level, seed=row['seed'])
            for a in prefix + explorer.buttons:
                advance(game, a)
            if not game.is_won or game.step_count != result['steps']:
                raise AssertionError('oracle return witness does not replay')
        record = dict(seed=row['seed'], layout=row['layout'], original=row['outcome'],
                      pickup=row['pickup'], door_at_pickup=row['door_at_pickup'],
                      oracle=result, prefix=prefix, continuation=explorer.buttons)
        write_json(args.out / f"{row['seed']}.json", record)
        results.append(result['outcome'])
    write_json(args.out / 'summary.json', dict(eligible=len(failures), tested=len(results),
                                               outcomes=dict(Counter(results))))


def spawn_door(level):
    """Move the door of a v2 route layout to its original spawn ledge."""
    data = level.to_dict()
    tiles = [s.replace('D', '.') for s in data['tiles']]
    r, c = next((i, s.index('P')-3) for i, s in enumerate(tiles) if 'P' in s)
    if c < 0 or tiles[r][c] != '.' or tiles[r+1][c] != '#':
        raise ValueError('invalid spawn door')
    tiles[r] = tiles[r][:c] + 'D' + tiles[r][c+1:]
    data['tiles'] = tiles
    data['metadata']['door_waypoint'] = 0
    other = Level.from_dict(data)
    if (other.player_spawn, other.gem, other.platforms, other.hazards, other.max_steps) != (
            level.player_spawn, level.gem, level.platforms, level.hazards, level.max_steps):
        raise AssertionError('door intervention altered another game variable')
    return other


def paired_doors(args):
    maps = json.loads((args.panel / 'panel.json').read_text())['maps']
    panels = {'route':[], 'spawn':[]}
    args.out.mkdir(parents=True, exist_ok=False)
    for name in panels:
        (args.out / name).mkdir()
    attempts = []
    for entry in maps:
        if not entry['layout'].endswith('/route'):
            continue
        level = load_map(args.panel, entry)
        other = spawn_door(level)
        if np.hypot(level.exit.x-other.exit.x, level.exit.y-other.exit.y) < 120:
            continue
        witnessed = []
        for name, variant in [('route', level), ('spawn', other)]:
            oracle = WitnessExplorer(variant)
            result = oracle.run()
            attempts.append(dict(seed=entry['seed'], placement=name, result=result))
            if result['outcome'] != 'won':
                break
            game = Game(variant)
            for a in oracle.buttons:
                advance(game, a)
            if not game.is_won or game.step_count != result['steps']:
                raise AssertionError('paired door witness does not replay')
            witnessed.append((name, variant, oracle.buttons))
        if len(witnessed) == 2:
            for name, variant, buttons in witnessed:
                dest = args.out / name
                write_json(dest / entry['file'], variant.to_dict())
                write_json(dest / f"{entry['seed']}_witness.json", buttons)
                panels[name].append(dict(entry, layout=layout(variant), hash=level_hash(variant)))
            if len(panels['route']) == args.count:
                break
    for name, entries in panels.items():
        write_json(args.out / name / 'panel.json', dict(preset='v2_huge', intervention=name, maps=entries))
    write_json(args.out / 'attempts.json', attempts)
    if not panels['route']:
        raise RuntimeError('no matched pair solved under the normal game clock')


def behavior_summary(args):
    """Group losses by phase and export one exact replay for each observed case."""
    models = {}
    for folder in sorted(args.episodes.iterdir()):
        settings = json.loads((folder / 'config.json').read_text())
        complete = json.loads((folder / 'summary.json').read_text())
        rows = [json.loads(s) for s in (folder / 'episodes.jsonl').read_text().splitlines()]
        if len(rows) != complete['all']['n']:
            raise ValueError(f'incomplete episodes for {folder}')
        panel = Path(settings['panel'])
        maps = {m['seed']: m for m in json.loads((panel/'panel.json').read_text())['maps']}
        phases, examples = Counter(), {}
        for row in rows:
            if row['outcome'] == 'won':
                phase = 'won'
            elif row['pickup'] is None:
                phase = 'gem_unseen' if row['first_gem'] is None else 'gem_seen_not_collected'
            else:
                phase = f"carrying_{row['door_at_pickup'] or 'terminal_at_pickup'}"
            phases[phase] += 1
            if phase in examples:
                continue
            entry = maps[row['seed']]
            level = load_map(panel, entry)
            with np.load(folder / row['trace']) as data:
                replay = dict(actions=rle_encode(data['actions'].tolist()),
                              level_file=str((panel / entry['file']).resolve()),
                              level_hash=entry['hash'], model_sha256=settings['model_sha256'],
                              env=dict(frame_skip=4, max_steps=level.max_steps))
            result = simulate_replay(replay, level, record=False)
            if (result.end_reason, result.engine_steps) != (row['outcome'], row['frames']):
                raise AssertionError('example replay differs')
            replay['outcome'] = result.outcome()
            example = folder / f'example_{phase}.json'
            write_json(example, replay)
            examples[phase] = str(example.relative_to(args.episodes.parent))
        models[folder.name] = dict(phases=phases, examples=examples)
    write_json(args.out, models)


def compare_doors(args):
    """Pair decisions for the two witnessed placements on the same underlying map."""
    models = {}
    for folder in sorted((args.episodes / 'route').iterdir()):
        records = {}
        for placement in ('spawn', 'route'):
            run = args.episodes / placement / folder.name
            episodes = [json.loads(s) for s in (run/'episodes.jsonl').read_text().splitlines()]
            if len(episodes) != json.loads((run/'summary.json').read_text())['all']['n']:
                raise ValueError(f'incomplete door trial in {run}')
            records[placement] = {r['seed']:r for r in episodes}
        if records['route'].keys() != records['spawn'].keys():
            raise ValueError('unpaired door interventions')
        pairs = []
        for seed, route in records['route'].items():
            spawn = records['spawn'][seed]
            if route['max_frames'] != spawn['max_frames']:
                raise ValueError('different time budgets in a door pair')
            pairs.append(dict(seed=seed, route=route['outcome'], spawn=spawn['outcome'],
                              route_gem=route['pickup'], spawn_gem=spawn['pickup'],
                              route_door_seen=route['first_door'], route_return_to_spawn=route['return_to_spawn']))
        models[folder.name] = dict(pairs=pairs, wins_route=sum(p['route']=='won' for p in pairs),
                                   wins_spawn=sum(p['spawn']=='won' for p in pairs))
    write_json(args.out, models)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    cmds = ap.add_subparsers(dest='cmd', required=True)
    panel = cmds.add_parser('panel')
    panel.add_argument('--preset', choices=['v2_huge','huge'], default='v2_huge')
    panel.add_argument('--start-seed', type=int, default=1610000)
    panel.add_argument('--count', type=int, default=64)
    panel.add_argument('--balanced', action='store_true')
    run = cmds.add_parser('play')
    run.add_argument('--model', type=Path, required=True)
    run.add_argument('--panel', type=Path, required=True)
    run.add_argument('--batch', type=int, default=16)
    run.add_argument('--action-seed', type=int, default=20261130)
    branch = cmds.add_parser('branch')
    branch.add_argument('--episodes', type=Path, required=True)
    branch.add_argument('--count', type=int, default=8)
    doors = cmds.add_parser('doors')
    doors.add_argument('--panel', type=Path, required=True)
    doors.add_argument('--count', type=int, default=6)
    summary = cmds.add_parser('summary')
    summary.add_argument('--episodes', type=Path, required=True)
    compare = cmds.add_parser('compare-doors')
    compare.add_argument('--episodes', type=Path, required=True)
    for p in [panel, run, branch, doors, summary, compare]:
        p.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    if getattr(args, 'count', 1) < 1 or getattr(args, 'batch', 1) < 1:
        ap.error('count and batch must be positive')
    if args.cmd == 'panel' and args.balanced and (args.count % 4 or args.preset != 'v2_huge'):
        ap.error('a balanced panel needs v2_huge and a count divisible by four')
    {'panel':make_panel, 'play':play, 'branch':oracle_return, 'doors':paired_doors,
     'summary':behavior_summary, 'compare-doors':compare_doors}[args.cmd](args)


if __name__ == '__main__':
    main()
