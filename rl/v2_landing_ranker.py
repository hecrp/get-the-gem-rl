"""Train a local landing selector from partial-map plans on learner trajectories.

The hybrid uses the frozen GRU until it has seen its current objective. It can
then compare physics-validated moves in observed terrain with one-step lookahead.
The greedy control receives exactly the same memory, candidates and move budget.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from game.constants import TILE_SIZE
from game.level import level_hash
from game.replay_store import _locked, atomic_write_json
from pcg import ALL_PRESETS, LevelDistribution
from rl.oracle_explorer import Explorer
from rl.ppo import make_vec_env
from rl.v2_diagnosis import load_agent, layout
from rl.v2_exploration import Discovery, MODES as DISCOVERY_MODES

PARENT = Path('runs/places_combo_v2/gru_win6_ks_s4')
TRAIN_START, TEST_START = 36_200_000, 38_200_000
FIT_SEEDS = (11, 12, 13)
MOVE_BUDGET = 96  # per phase; fall back to the original policy afterwards
FEATURES = 29
CACHE = {}


def network():
    return nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(), nn.Linear(64, 32),
                         nn.Tanh(), nn.Linear(32, 1))


class Selector(Explorer):
    def __init__(self, env, obs):
        self.env, self.obs = env, obs
        game = env.unwrapped.game
        super().__init__(game.level, game=game)
        self.visits = Counter()
        self.examples = []

    def known(self):
        return self.door_known if self.game.has_gem else self.gem_known

    def options(self):
        state = self.game.save_state()
        table = self._unseen_table()
        return [e for e in self._expand(state) if not self._count(table, *e.box)]

    def features(self, edges):
        g, p = self.game, self.game.player
        rect = self.level.exit if g.has_gem else self.level.gem
        gx, gy = rect.x + (rect.w-p.w)/2, rect.y + rect.h-p.h
        cols = []
        for e in edges:
            s = e.state
            dx, dy = s.player_x-p.x, s.player_y-p.y
            progress = (abs(gx-p.x)+abs(gy-p.y)-abs(gx-s.player_x)-abs(gy-s.player_y))/128
            hit = s.won or (s.gem_collected and not g.has_gem)
            values = [dx/128, dy/128, np.clip((gx-p.x)/512,-4,4),
                      np.clip((gy-p.y)/512,-4,4), progress, len(e.actions)/64,
                      min(self.visits[e.child],4)/4, hit, g.has_gem, p.grounded,
                      np.clip((g.max_steps-g.step_count)/5000,0,1)]
            # Sample coarse solid and hazard around the candidate landing.
            cell = 4*TILE_SIZE
            col = 15 + int((s.player_x+p.w/2)//cell)-int((p.x+p.w/2)//cell)
            row = 10 + int((s.player_y+p.h/2)//cell)-int((p.y+p.h/2)//cell)
            for ch in (5,6):
                for yy in range(row-1,row+2):
                    for xx in range(col-1,col+2):
                        values.append(self.obs['grid'][ch,yy,xx] if 0<=yy<21 and 0<=xx<31 else 0)
            cols.append(values)
        return np.array(cols, np.float32)

    def button(self, action):
        self.obs, _, term, trunc, _ = self.env.step(int(action))
        self._look()
        return term or trunc

    def _execute(self, frames):
        # Called once per edge actually followed by the full planner.
        record = self.known()
        if record:
            edges = self.options()
            features = self.features(edges)
        for i in range(0,len(frames),self.frame_skip):
            ended = self.button(frames[i])
            if ended:
                break
        state = self.game.save_state()
        key = self._key(state)
        if record:
            matches = [i for i,e in enumerate(edges) if
                       (e.state.player_x,e.state.player_y,e.state.won,e.state.gem_collected) ==
                       (state.player_x,state.player_y,state.won,state.gem_collected)]
            if matches and len(edges)>1:
                self.examples.append((features, matches[0]))
        self.visits[key] += 1
        return ended


def prior(features):
    # Same greedy goal, cost and revisitation preferences in both hybrid arms.
    return 15*features[:,7] + features[:,4] - 0.1*features[:,5] - 2*features[:,6]



def return_lookahead(selector, edges, scores):
    """Score one or two feasible moves on the current map, execute only the first."""
    best = int(scores.argmax())
    if edges[best].state.won:
        return best
    g = selector.game
    goal_x = selector.level.exit.x + (selector.level.exit.w - g.player.w) / 2
    goal_y = selector.level.exit.y + selector.level.exit.h - g.player.h
    unseen = selector._unseen_table()
    best_score = float(scores[best])
    for index, first in enumerate(edges):
        start = first.state
        if start.step_count >= g.max_steps or start.won:
            continue
        distance = abs(goal_x - start.player_x) + abs(goal_y - start.player_y)
        for second in selector._expand(start):
            end = second.state
            if end.step_count > g.max_steps or selector._count(unseen, *second.box):
                continue
            progress = distance - abs(goal_x - end.player_x) - abs(goal_y - end.player_y)
            visits = selector.visits[second.child] + int(first.child == second.child)
            continuation = (15 * end.won + progress / 128 - 0.1 * len(second.actions) / 64
                            - 0.5 * min(visits, 4))
            score = float(scores[index]) + continuation
            if score > best_score:
                best, best_score = index, score
    return best


class PlanningExtension:
    """An extra allowance after the ordinary selector exhausts its current phase budget."""
    def __init__(self, mode):
        self.mode = mode
        self.frame = None
        self.signature = None
        self.teacher = None
        self.used = 0
        self.stuck = False

    def begin(self, selector, memory):
        if self.frame is not None:
            return
        game = selector.game
        self.frame = game.step_count
        digest = hashlib.sha256(selector.seen.tobytes())
        digest.update(repr((game.get_state(), sorted(selector.visits.items()))).encode())
        if memory is not None:
            digest.update(memory.numpy().tobytes())
        self.signature = digest.hexdigest()
        if self.mode == 'route_extra':
            from rl.oracle_dagger import Teacher
            self.teacher = Teacher(game, frame_skip=selector.frame_skip)
            self.teacher.seen[:] = selector.seen
            self.teacher.door_known = selector.door_known
            self.teacher.gem_known = selector.gem_known

    def plan_button(self):
        action = self.teacher.label()
        if action is None:
            self.stuck = True
        elif self.teacher.queue[0][1] is not None:
            # Final decision of one verified edge, even if the game ends mid-block.
            self.used += 1
        return action


def worker_init():
    torch.set_num_threads(1)


@torch.no_grad()
def episode(job, *, actions=None):
    out, mode, preset, seed, fit_seed = job
    dest = out / ('data' if mode=='collect' else f'eval/{preset}/{mode}{fit_seed or ""}')
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/f'{seed}.json'
    if path.exists() and actions is None:
        return json.loads(path.read_text())
    cfg = argparse.Namespace(**json.loads((PARENT/'config.json').read_text()))
    level = LevelDistribution(ALL_PRESETS[preset], seed).get(0)
    vec = make_vec_env([level], 1, cfg)
    env = vec.envs[0]
    obs, _ = env.reset(seed=seed, options={'level':level})
    if 'agent' not in CACHE:
        CACHE['agent'] = load_agent(PARENT,cfg,vec.single_observation_space)
    agent = CACHE['agent']
    ranker = None
    if mode=='ranker':
        if fit_seed not in CACHE:
            net = network()
            net.load_state_dict(torch.load(out/f'ranker_{fit_seed}.pt', weights_only=True))
            CACHE[fit_seed] = net.eval()
        ranker = CACHE[fit_seed]
    selector = Selector(env, obs)
    g = env.unwrapped.game
    mem = agent.initial_memory(1)
    rng = np.random.default_rng([233,seed])
    moves = Counter()
    queue = []
    branch = None
    discovery = Discovery(mode, MOVE_BUDGET) if mode in DISCOVERY_MODES else None
    return_extension = approach_extension = None
    if mode in ('greedy_extra', 'route_extra', 'both_route', 'approach_local') or discovery is not None:
        return_extension = PlanningExtension('greedy_extra' if mode == 'greedy_extra' else 'route_extra')
    if mode in ('both_route', 'approach_local') or discovery is not None:
        approach_extension = PlanningExtension('greedy_extra' if mode == 'approach_local' else 'route_extra')
    measure = mode in ('greedy', 'two_return') or return_extension is not None
    first_gem_view = pickup_frame = first_door_view = None
    return_choices = different_choices = detours = 0
    second_level_seconds = 0.0
    collection_phase = 'return' if seed%2 else 'approach'
    while not g.is_done:
        if measure:
            if first_gem_view is None and selector.gem_known:
                first_gem_view = g.step_count
            if first_door_view is None and selector.door_known:
                first_door_view = g.step_count
        if mode=='collect' and selector.known() and (collection_phase=='approach' or g.has_gem):
            branch = g.step_count
            selector.run()
            break
        z, mem = agent.step_features(torch.from_numpy(selector.obs['grid'][None]),
                                     torch.from_numpy(selector.obs['vec'][None]), mem)
        probs = agent.actor(z)[0].softmax(0).numpy()
        a = min(5,int(np.searchsorted(np.cumsum(probs,dtype=float),rng.random(),side='right')))
        extension = return_extension if g.has_gem else approach_extension
        extend = (extension is not None and selector.known() and not queue
                  and moves[g.has_gem] >= MOVE_BUDGET and extension.used < MOVE_BUDGET and not extension.stuck)
        planned_button = None
        if extend:
            extension.begin(selector, mem)
            if extension.teacher is not None:
                planned_button = extension.plan_button()
            else:
                extension.used += 1
        local_turn = moves[g.has_gem] < MOVE_BUDGET or (extend and extension.mode == 'greedy_extra')
        if (measure or mode == 'ranker') and not queue and selector.known() and local_turn:
            edges = selector.options()
            if edges:
                x = torch.from_numpy(selector.features(edges))
                scores = prior(x)
                if ranker is not None:
                    scores = scores + ranker(x).squeeze(-1)
                choice = int(scores.argmax())
                if measure and g.has_gem:
                    return_choices += 1
                    if mode == 'two_return':
                        started = perf_counter()
                        deeper = return_lookahead(selector, edges, scores)
                        second_level_seconds += perf_counter() - started
                        different_choices += int(deeper != choice)
                        detours += int(deeper != choice and x[deeper, 4] < 0)
                        choice = deeper
                edge = edges[choice]
                queue.extend(edge.actions[::4])
                selector.visits[edge.child] += 1
            moves[g.has_gem] += 1
        explore_button = discovery.choose(selector, a, probs) if discovery is not None else None
        if explore_button is not None:
            a = explore_button
        elif planned_button is not None:
            a = int(planned_button)
        elif queue:
            a = queue.pop(0)
        if actions is not None:
            actions.append(a)
        selector.button(a)
        if explore_button is not None:
            discovery.advance(a)
        if planned_button is not None:
            extension.teacher.advance(a)
        if measure and g.has_gem and pickup_frame is None:
            pickup_frame = g.step_count
    row = dict(seed=seed,layout=layout(level),hash=level_hash(level),outcome=g.end_reason or 'stuck',
               gem=bool(g.has_gem),frames=g.step_count,mode=mode,preset=preset,
               fit_seed=fit_seed, moves=sum(moves.values()))
    if mode == 'both_route' or discovery is not None:
        row.update(gem_seen=bool(selector.gem_known), discovery_buttons=discovery.buttons if discovery else 0,
                   discovery_moves=discovery.moves if discovery else 0,
                   discovery_stuck=discovery.stuck if discovery else False,
                   discovery_nodes=discovery.teacher.nodes if discovery and discovery.teacher else 0)
    if measure:
        row.update(first_gem_view=first_gem_view, pickup_frame=pickup_frame,
                   first_door_view=first_door_view, return_choices=return_choices,
                   different_choices=different_choices, detours=detours,
                   second_level_seconds=second_level_seconds, expanded_states=selector.nodes)
    for prefix, phase_extension in [('extension', return_extension), ('approach', approach_extension)]:
        if phase_extension is not None:
            row.update({f'{prefix}_frame': phase_extension.frame,
                        f'{prefix}_signature': phase_extension.signature,
                        f'{prefix}_moves': phase_extension.used,
                        f'{prefix}_stuck': phase_extension.stuck,
                        f'{prefix}_nodes': phase_extension.teacher.nodes if phase_extension.teacher else 0})
    if mode=='collect':
        examples = selector.examples
        row.update(phase=collection_phase,branch=branch,labels=len(examples))
        if examples:
            x, y = zip(*examples)
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,x=np.concatenate(x),sizes=[len(v) for v in x],y=y)
            os.replace(tmp,path.with_suffix('.npz'))
    vec.close()
    atomic_write_json(path,row)
    return row


def fit(out, seed, rows):
    examples = []
    for row in sorted(rows,key=lambda r:r['seed']):
        if row['labels']:
            with np.load(out/'data'/f"{row['seed']}.npz") as f:
                offsets = np.r_[0,f['sizes'].cumsum()]
                x = torch.from_numpy(f['x'])
                examples.extend((x[a:b],int(y)) for a,b,y in zip(offsets[:-1],offsets[1:],f['y']))
    if not examples:
        raise RuntimeError('No learner branches produced labels')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network()
    opt = torch.optim.Adam(model.parameters(),lr=0.002)
    for epoch in range(12):
        for ids in np.array_split(rng.permutation(len(examples)),max(1,(len(examples)+31)//32)):
            xs,ys=zip(*(examples[i] for i in ids))
            x=nn.utils.rnn.pad_sequence(xs,batch_first=True)
            logits=(model(x).squeeze(-1)+prior(x.flatten(0,1)).reshape(x.shape[:2]))
            mask=torch.arange(x.shape[1])[None,:]>=torch.tensor([len(t) for t in xs])[:,None]
            loss=nn.functional.cross_entropy(logits.masked_fill(mask,-1e9),torch.tensor(ys))
            opt.zero_grad()
            loss.backward()
            opt.step()
    path=out/f'ranker_{seed}.pt'
    torch.save(model.state_dict(),path.with_suffix('.tmp'))
    os.replace(path.with_suffix('.tmp'),path)
    print(f'trained seed={seed}, labels={len(examples)}',flush=True)


def evaluate_panel(pool, out, presets, start_seed, count):
    arms = [('parent', None), ('greedy', None), *(('ranker', seed) for seed in FIT_SEEDS)]
    jobs = [(out, mode, preset, seed, fit_seed)
            for seed in range(start_seed, start_seed + count)
            for preset in presets for mode, fit_seed in arms]
    results = []
    for result in pool.map(episode, jobs):
        results.append(result)
        if len(results) % 50 == 0:
            print(f'evaluated {len(results)}/{len(jobs)}', flush=True)
    return summarize(results, presets)


def summarize(results, presets):
    summary = {}
    for preset in presets:
        groups = {}
        for row in results:
            if row['preset'] == preset:
                arm = row['mode'] + str(row['fit_seed'] or '')
                groups.setdefault(arm, []).append(row)
        reference = sorted(groups['parent'], key=lambda r: r['seed'])
        keys = [(r['seed'], r['hash']) for r in reference]
        wins, totals = {}, {}
        for name, rows in groups.items():
            rows.sort(key=lambda r: r['seed'])
            if [(r['seed'], r['hash']) for r in rows] != keys:
                raise ValueError(f'unmatched maps in {name}')
            wins[name] = np.array([r['outcome'] == 'won' for r in rows], dtype=int)
            totals[name] = dict(maps=len(rows), wins=int(wins[name].sum()),
                                gem=sum(r['gem'] for r in rows),
                                by_layout={k:dict(Counter(r['outcome'] for r in rows if r['layout'] == k))
                                           for k in sorted({r['layout'] for r in rows})})
        # Re-sample maps as matched blocks across arms. Fits share the same training corpus.
        learned = np.stack([wins[f'ranker{seed}'] for seed in FIT_SEEDS])
        rng = np.random.default_rng(449)
        maps = rng.integers(len(keys), size=(5000, 1, len(keys)))
        fits = rng.integers(len(FIT_SEEDS), size=(5000, len(FIT_SEEDS), 1))
        comparisons = {}
        for control in ('parent', 'greedy'):
            delta = learned - wins[control]
            sample = delta[fits, maps].mean(axis=(1, 2))
            comparisons[control] = dict(delta_pp=float(100 * delta.mean()),
                                        paired_95_pp=(100 * np.quantile(sample, [.025, .975])).tolist())
        summary[preset] = dict(arms=totals, learned_minus=comparisons)
    return summary


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'experiment.json'
    parent_sha = hashlib.sha256((PARENT / 'model.pt').read_bytes()).hexdigest()
    worker_init()
    with ProcessPoolExecutor(args.workers, initializer=worker_init) as pool:
        if args.confirm:
            manifest = json.loads(manifest_path.read_text())
            if manifest['sha256'] != parent_sha or not (out / 'summary.json').is_file():
                raise ValueError('confirmation requires the completed pilot and its original parent')
            start = TEST_START + 1_000_000
            if start < manifest['test_start'] + manifest['test_maps']:
                raise ValueError('confirmation maps overlap the pilot')
            checkpoints = {str(s): hashlib.sha256((out / f'ranker_{s}.pt').read_bytes()).hexdigest()
                           for s in FIT_SEEDS}
            config = dict(start_seed=start, maps=args.test_maps, preset='v2_huge', models=checkpoints)
            config_path = out / 'confirmation_config.json'
            if config_path.exists() and json.loads(config_path.read_text()) != config:
                raise ValueError('confirmation configuration changed')
            atomic_write_json(config_path, config)
            summary = evaluate_panel(pool, out, ['v2_huge'], start, args.test_maps)
            path = out / 'confirmation.json'
        else:
            manifest = dict(parent=str(PARENT), sha256=parent_sha, train_start=TRAIN_START,
                            test_start=TEST_START, train_maps=args.train_maps, test_maps=args.test_maps,
                            fit_seeds=list(FIT_SEEDS), move_budget=MOVE_BUDGET)
            if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
                raise ValueError('experiment configuration changed')
            atomic_write_json(manifest_path, manifest)
            jobs = [(out, 'collect', 'v2_huge', seed, None)
                    for seed in range(TRAIN_START, TRAIN_START + args.train_maps)]
            rows = []
            for row in pool.map(episode, jobs):
                rows.append(row)
                print('collect', len(rows), row['seed'], row['labels'], flush=True)
            for seed in FIT_SEEDS:
                fit(out, seed, rows)
            summary = evaluate_panel(pool, out, ['v2_huge', 'huge'], TEST_START, args.test_maps)
            path = out / 'summary.json'
    atomic_write_json(path, summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--train-maps', type=int, default=96)
    parser.add_argument('--test-maps', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--confirm', action='store_true', help='evaluate frozen fits on new v2 maps')
    args = parser.parse_args()
    if min(args.train_maps, args.test_maps, args.workers) < 1:
        parser.error('map and worker counts must be positive')
    with _locked(args.out / '.run.lock'):
        run(args)
