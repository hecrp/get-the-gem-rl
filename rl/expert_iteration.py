"""Expert iteration: DAgger from the PPO GRU with the fair frontier planner as teacher.

The student is a recurrent PPO agent. In each round it plays fresh maps (with
probability ``beta`` a decision is the planner's instead), the planner labels
every state the student reaches (``rl.oracle_dagger.Teacher``: same partial map,
exact physics), and the student is retrained on all labels gathered so far.
The network is then evaluated alone: no planner, no simulator at play time.

Two losses are compared:

* ``full``: cross-entropy on the planner's button (classic DAgger).
* ``direction``: the six buttons factor into a horizontal direction (none, left,
  right) and a jump bit. The student imitates the planner's direction only. Its
  jump given the direction is kept close to the anchor (the PPO GRU it started
  from) with a KL term, because the planner jumps at the last possible decision
  and earlier imitators failed to reproduce that timing.

Recurrent training uses stored states: each episode keeps the student's GRU
state at every decision; chunks of ``--chunk`` decisions start from the stored
state, unroll ``--burn-in`` decisions without loss, and train on the rest.

    python -m rl.expert_iteration collect --student runs/x/r0 --out runs/x/d1 ...
    python -m rl.expert_iteration train --data runs/x/d1 --init runs/x/r0 --out runs/x/r1 ...
    python -m rl.expert_iteration evaluate --model runs/x/r1 --out runs/x/eval/r1 ...
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from game.level import level_hash
from game.replay import rle_encode
from game.rules import RoomTimes

DIRECTION = torch.tensor([0, 1, 2, 0, 1, 2])          # NOOP LEFT RIGHT JUMP LJUMP RJUMP
JUMP = torch.tensor([0, 0, 0, 1, 1, 1])
_CACHE = {}


def _config(run):
    return argparse.Namespace(**json.loads((Path(run) / 'config.json').read_text()))


def _agent(run, space=None):
    """A cached eval-mode agent for a run folder (config.json + model.pt)."""
    key = str(run)
    if key not in _CACHE:
        from rl.v2_diagnosis import load_agent
        _CACHE[key] = load_agent(Path(run), _config(run), space)
    return _CACHE[key]


def _setup(run, preset, seed, dial=None, level=None):
    from rl.ladder import level_for
    from rl.ppo import make_vec_env
    cfg = _config(run)
    if dial is not None:                    # a run trained with --risk-dial plays at this setting
        cfg.risk_dial_fixed = dial
    if level is None:
        level = level_for(preset, seed)
    vec = make_vec_env([level], 1, cfg)
    env = vec.envs[0]
    obs, _ = env.reset(seed=seed, options={'level': level})
    return level, vec, env, obs


def _probs(agent, obs, mem):
    z, mem = agent.step_features(torch.from_numpy(obs['grid'][None]),
                                 torch.from_numpy(obs['vec'][None]), mem)
    return agent.actor(z)[0].log_softmax(0), mem


def _outcome(game):
    return game.end_reason or ('won' if game.is_won else 'stuck')


# -- collection -----------------------------------------------------------------

@torch.no_grad()
def collect_episode(job):
    """One student episode labelled by the planner; saved as ``{preset}_{seed}.npz``."""
    from rl.oracle_dagger import Teacher
    from rl.v2_diagnosis import layout
    student_run, anchor_run, preset, seed, beta, out = job
    path = Path(out) / f'{preset}_{seed}.npz'
    if path.exists():
        return None
    torch.set_num_threads(1)
    start = time.time()
    level, vec, env, obs = _setup(student_run, preset, seed)
    space = vec.single_observation_space
    student, anchor = _agent(student_run, space), _agent(anchor_run, space)
    game = env.unwrapped.game
    teacher = Teacher(game, env.unwrapped.frame_skip)
    rng = np.random.default_rng([97, seed])
    smem, amem = student.initial_memory(1), anchor.initial_memory(1)
    grids, vecs, mems, labels, anchor_logp, actions = [], [], [], [], [], []
    agree = labelled = teacher_moves = 0
    while True:
        label = teacher.label()
        grids.append(obs['grid'])
        vecs.append(obs['vec'])
        mems.append(smem[0].numpy().astype(np.float16))
        logp, smem = _probs(student, obs, smem)
        alogp, amem = _probs(anchor, obs, amem)
        anchor_logp.append(alogp.numpy().astype(np.float16))
        p = logp.exp().double().numpy()
        a = int(rng.choice(6, p=p / p.sum()))
        labels.append(-1 if label is None else int(label))
        if label is not None:
            labelled += 1
            agree += a == label
            if rng.random() < beta:
                a, teacher_moves = int(label), teacher_moves + 1
        actions.append(a)
        obs, _, term, trunc, _ = env.step(a)
        teacher.advance(a)
        if term or trunc:
            break
    row = dict(seed=seed, preset=preset, layout=layout(level), hash=level_hash(level),
               outcome=_outcome(game), gem=bool(game.has_gem), decisions=len(actions),
               labelled=labelled, agree=round(agree / max(labelled, 1), 3),
               teacher_moves=teacher_moves, replans=teacher.replans,
               seconds=round(time.time() - start, 1))
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, grid=np.asarray(grids, np.uint8), vec=np.asarray(vecs, np.float32),
                        mem=np.asarray(mems), label=np.asarray(labels, np.int8),
                        anchor_logp=np.asarray(anchor_logp), action=np.asarray(actions, np.int8),
                        meta=json.dumps(row))
    tmp.rename(path)
    vec.close()
    return row


def collect(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.student, a.anchor, preset, seed, a.beta, str(out))
            for preset, start, count in _panels(a.panel) for seed in range(start, start + count)]
    with ProcessPoolExecutor(a.workers) as pool, (out / 'log.jsonl').open('a') as log:
        for row in pool.map(collect_episode, jobs):
            if row is not None:
                log.write(json.dumps(row) + '\n')
                log.flush()
                print(json.dumps(row), flush=True)


def _panels(specs):
    panels = []
    for spec in specs:
        preset, start, count = spec.split(':')
        panels.append((preset, int(start), int(count)))
    return panels


# -- training -------------------------------------------------------------------

def load_chunks(folders, chunk, max_per_episode):
    """Episodes cut into chunks of ``chunk`` decisions (the last one padded).

    Long episodes (timeouts run to ~8000 decisions) are capped at
    ``max_per_episode`` random chunks, so every map weighs about the same and
    memory stays bounded. Arrays are preallocated and filled in place.
    """
    rng = np.random.default_rng(0)
    files = [f for folder in folders for f in sorted(Path(folder).glob('*.npz'))
             if not f.name.endswith('.tmp.npz')]
    plan = []
    for f in files:
        with np.load(f) as d:
            n = len(d['label'])
        starts = np.arange(0, n, chunk)
        if max_per_episode and len(starts) > max_per_episode:
            starts = np.sort(rng.choice(starts, max_per_episode, replace=False))
        plan.append((f, n, starts))
    total = sum(len(st) for _, _, st in plan)
    with np.load(files[0]) as d:
        g, v, m, an = d['grid'].shape[1:], d['vec'].shape[1], d['mem'].shape[1], d['anchor_logp'].shape[1]
    out = dict(grid=np.zeros((total, chunk, *g), np.uint8), vec=np.zeros((total, chunk, v), np.float32),
               mem=np.zeros((total, m), np.float16), label=np.full((total, chunk), -1, np.int64),
               anchor=np.zeros((total, chunk, an), np.float16), valid=np.zeros((total, chunk), bool))
    i = decisions = 0
    for f, n, starts in plan:
        with np.load(f) as d:
            ep = {k: d[k] for k in ('grid', 'vec', 'mem', 'label', 'anchor_logp')}
        for s in starts:
            e = min(s + chunk, n)
            k = e - s
            out['grid'][i, :k] = ep['grid'][s:e]
            out['vec'][i, :k] = ep['vec'][s:e]
            out['anchor'][i, :k] = ep['anchor_logp'][s:e]
            if k < chunk:     # padding repeats the last decision; it carries no loss
                out['grid'][i, k:] = ep['grid'][e - 1]
                out['vec'][i, k:] = ep['vec'][e - 1]
                out['anchor'][i, k:] = ep['anchor_logp'][e - 1]
            out['mem'][i] = ep['mem'][s]
            out['label'][i, :k] = ep['label'][s:e]
            out['valid'][i, :k] = True
            decisions += k
            i += 1
        del ep
    print(f'{len(plan)} episodes, {decisions} decisions, {total} chunks, '
          f'{sum(x.nbytes for x in out.values()) / 1e9:.1f} GB', flush=True)
    return out


def losses(logits, label, anchor_logp, valid, loss):
    """Per-decision imitation and anchoring terms (time-major tensors)."""
    logp = logits.log_softmax(-1)
    labelled = valid & (label >= 0)
    safe = label.clamp(min=0)
    pa = anchor_logp.exp()
    if loss == 'full':
        imitation = -logp.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
        kl = (pa * (anchor_logp - logp)).sum(-1)
        anchor = kl
    else:
        index = DIRECTION.to(logits.device)
        jump = JUMP.to(logits.device)
        # log p(direction) for the student and the anchor
        dir_logp = torch.stack([torch.logsumexp(logp[..., index == k], -1) for k in range(3)], -1)
        dir_alogp = torch.stack([torch.logsumexp(anchor_logp[..., index == k], -1) for k in range(3)], -1)
        imitation = -dir_logp.gather(-1, DIRECTION.to(logits.device)[safe].unsqueeze(-1)).squeeze(-1)
        # KL between jump-given-direction distributions, weighted by the anchor's direction
        cond = logp - dir_logp[..., index]
        acond = anchor_logp - dir_alogp[..., index]
        anchor = (pa * (acond - cond)).sum(-1)
        kl = (pa * (anchor_logp - logp)).sum(-1)
        del jump
    # Unlabelled decisions: stay close to the anchor on the full distribution.
    anchor = torch.where(label >= 0, anchor, kl)
    agree = (logits.argmax(-1) == label).float()
    m = valid.float()
    return (imitation * labelled).sum(), (anchor * m).sum(), labelled.sum(), m.sum(), (agree * labelled).sum()


def train(a):
    from rl.ppo import Agent
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    data = load_chunks(a.data, a.chunk, a.max_chunks)
    config = json.loads((Path(a.init) / 'config.json').read_text())
    agent = Agent(data['grid'].shape[2:], data['vec'].shape[2], 6, recurrent=True,
                  compact=config.get('compact_encoder', False))
    agent.load_state_dict(torch.load(Path(a.init) / 'model.pt', map_location='cpu',
                                     weights_only=True)['model'])
    agent = agent.to(a.device)
    params = [p for n, p in agent.named_parameters() if not n.startswith('critic')]
    optim = torch.optim.Adam(params, lr=a.lr)
    n = len(data['label'])
    order = rng.permutation(n)
    val = order[:max(1, int(n * a.val_frac))]
    tr = order[len(val):]
    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, a.lr, total_steps=max(steps, 1))
    dev = a.device

    def batch(idx):
        t = lambda k, dt=None: torch.as_tensor(data[k][idx], device=dev).transpose(0, 1) \
            if k != 'mem' else torch.as_tensor(data[k][idx], device=dev).float()
        return (t('grid'), t('vec'), t('mem'), t('label'), t('anchor').float(), t('valid'))

    def run(idx, train_mode):
        grid, vec, mem, label, anchor_logp, valid = batch(idx)
        resets = torch.zeros(grid.shape[:2], dtype=torch.bool, device=dev)
        z = agent.sequence_features(grid, vec, mem, resets)
        logits = agent.actor(z)
        valid = valid.clone()
        valid[:a.burn_in] = False
        return losses(logits, label, anchor_logp, valid, a.loss)

    @torch.no_grad()
    def validate():
        agent.eval()
        tot = np.zeros(5)
        for i in range(0, len(val), a.batch):
            tot += [x.item() for x in run(val[i:i + a.batch], False)]
        agent.train()
        return dict(imitation=tot[0] / tot[2], anchor=tot[1] / tot[3], button_agree=tot[4] / tot[2])

    history = [dict(epoch=0, **validate())]
    print(history[-1], flush=True)
    for epoch in range(a.epochs):
        start = time.time()
        rng.shuffle(tr)
        tot = np.zeros(5)
        for i in range(0, len(tr), a.batch):
            imi, anc, nl, nv, agr = run(tr[i:i + a.batch], True)
            loss = imi / nl.clamp(min=1) + a.anchor_coef * anc / nv.clamp(min=1)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            optim.step()
            sched.step()
            tot += [imi.item(), anc.item(), nl.item(), nv.item(), agr.item()]
        history.append(dict(epoch=epoch + 1, train_imitation=tot[0] / tot[2], train_anchor=tot[1] / tot[3],
                            **validate(), seconds=round(time.time() - start)))
        print(history[-1], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config.update(name=out.name, expert_iteration=dict(init=a.init, data=a.data, loss=a.loss,
                                                       anchor_coef=a.anchor_coef, epochs=a.epochs))
    (out / 'config.json').write_text(json.dumps(config, indent=1))
    torch.save({'model': {k: v.cpu() for k, v in agent.state_dict().items()}, 'config': config},
               out / 'model.pt')
    (out / 'history.json').write_text(json.dumps(history, indent=1))


# -- evaluation (the network alone) --------------------------------------------

RESPAWN_BACK = 15         # decisions: respawn on a grounded state at least 1 s before the death


@torch.no_grad()
def evaluate_episode(job, level=None):
    """One panel episode of the network alone. ``job`` is ``(run, preset, seed,
    out[, temperature[, respawn[, clock[, dial[, save_actions]]]]])``; ``out``
    None writes no row file, ``level`` is the map of ``(preset, seed)`` when the
    caller already has it (generated here otherwise); ``clock`` scales the level's
    engine-step limit (1 = as generated). With ``respawn`` a death does not end the
    episode: the player is put back, still alive and keeping the gem, and
    plays on against the same clock. ``'back'`` (or True) puts it on the last
    grounded state at least ``RESPAWN_BACK`` decisions before the death;
    ``'room'`` at the entry of the room it died in (room-chain levels,
    ``rl.env.respawn_in_room``). The row then counts ``deaths`` and records
    ``deaths_before_win``, so the win rate with N lives is the share of wins
    with fewer than N deaths. Room-chain rows also record ``rooms`` and
    ``rooms_reached`` (the furthest room entered, counted from 1). With
    ``save_actions`` the row ends with ``actions`` (RLE of the decisions),
    ``frame_skip`` and ``room_frames`` (the engine step of the first entry into
    each room, ``game.rules.RoomTimes``)."""
    from dataclasses import replace

    from pcg import GenerationError
    from pcg.generator_v2 import GenerationError as GenerationErrorV2
    from pcg.rooms import GenerationError as GenerationErrorRooms
    from rl.v2_diagnosis import layout
    run, preset, seed, out, *rest = job
    temperature = rest[0] if rest else 1.0
    respawn = rest[1] if len(rest) > 1 else False
    respawn = 'back' if respawn is True else (respawn or None)
    clock = rest[2] if len(rest) > 2 else 1.0
    dial = rest[3] if len(rest) > 3 else None
    save_actions = bool(rest[4]) if len(rest) > 4 else False
    path = None if out is None else Path(out) / f'{preset}_{seed}.json'
    if path is not None and path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(1)
    try:
        if run == 'planner':
            return _planner_episode(preset, seed, path)
        if run == 'route':
            return _route_episode(preset, seed, path)
        given = {} if level is None else {'level': level}
        level, vec, env, obs = _setup(run, preset, seed, dial, **given)
    except (GenerationError, GenerationErrorV2, GenerationErrorRooms) as e:
        row = dict(seed=seed, preset=preset, outcome='unbuildable', gem=False, error=str(e))
        if path is not None:
            path.write_text(json.dumps(row))
        return row
    agent = _agent(run, vec.single_observation_space)
    game = env.unwrapped.game
    if clock != 1.0:
        game.max_steps = max(1, round(game.max_steps * clock))
    # the rule is the evaluation's, not the run's (a run trained with --room-respawn)
    env.unwrapped.respawn = respawn if respawn in ('room', 'start') else None
    from rl.env import room_of
    rooms = level._metadata['rooms'] if room_of(level, 0, 0) is not None else None
    reached = 0
    rng = np.random.default_rng([233, seed])
    mem = agent.initial_memory(1)
    gem_frame = None
    grounded = []                   # (decision, snapshot) of grounded states
    deaths = 0
    t = 0
    if save_actions:
        actions = []
        times = RoomTimes(game)
        engine_step = game.step

        def observed_step(a):               # room entries are per engine frame
            result = engine_step(a)
            times.observe(game)
            return result
        game.step = observed_step
    while True:
        logp, mem = _probs(agent, obs, mem)
        if temperature == 0:
            action = int(logp.argmax())
        elif temperature == 1:              # bit-identical to earlier panel rows
            p = logp.exp().double().numpy()
            action = int(rng.choice(6, p=p / p.sum()))
        else:
            p = (logp.double() / temperature).softmax(0).numpy()
            action = int(rng.choice(6, p=p / p.sum()))
        if respawn == 'back' and game.player.grounded and (not grounded or grounded[-1][0] <= t - 2):
            grounded.append((t, game.save_state()))
            del grounded[:-64]
        obs, _, term, trunc, info = env.step(action)
        t += 1
        if save_actions:
            actions.append(action)
        if rooms:
            pl = game.player
            reached = max(reached, room_of(level, pl.x + pl.w / 2, pl.y + pl.h / 2))
        deaths += bool(info.get('respawned'))
        if gem_frame is None and game.has_gem:
            gem_frame = game.step_count
        if respawn == 'back' and game.is_dead and not trunc:
            deaths += 1
            back = [s for d, s in grounded if d <= t - RESPAWN_BACK] or [s for _, s in grounded[:1]]
            if back:
                game.load_state(replace(back[-1], step_count=game.step_count, alive=True,
                                        gem_collected=game.has_gem, exit_open=game.is_exit_open,
                                        won=False, timeout=False))
                obs, _, term, trunc, _ = env.step(0)        # observe from the new place
                t += 1
                if save_actions:
                    actions.append(0)
        if term or trunc:
            break
    row = dict(seed=seed, preset=preset, layout=layout(level), hash=level_hash(level),
               outcome=_outcome(game), gem=bool(game.has_gem), gem_frame=gem_frame,
               frames=game.step_count)
    if respawn:
        row.update(deaths=deaths, deaths_before_win=deaths if game.is_won else None)
    if dial is not None:
        row['dial'] = dial
    if rooms:
        row.update(rooms=len(rooms), rooms_reached=reached + 1)
    if save_actions:
        row.update(actions=rle_encode(actions), frame_skip=env.unwrapped.frame_skip,
                   room_frames=times.frames)
        game.step = engine_step
    vec.close()
    if path is not None:
        path.write_text(json.dumps(row))
    return row


def _planner_episode(preset, seed, path):
    """The fair frontier planner alone on the same map (the ceiling reference)."""
    from pcg import ALL_PRESETS, LevelDistribution
    from rl.oracle_explorer import Explorer
    from rl.v2_diagnosis import layout
    level = LevelDistribution(ALL_PRESETS[preset], seed).get(0)
    explorer = Explorer(level)
    result = explorer.run()
    row = dict(seed=seed, preset=preset, layout=layout(level), hash=level_hash(level),
               outcome=explorer.game.end_reason or result['outcome'], gem=result['gem_step'] is not None,
               gem_frame=result['gem_step'], frames=result['steps'])
    path.write_text(json.dumps(row))
    return row


def _route_episode(preset, seed, path):
    """The full-map, time-aware route planner (``rl.route_planner``) alone on
    the same map: an upper reference that knows the whole level."""
    from pcg import ALL_PRESETS, LevelDistribution
    from rl.route_planner import solve
    from rl.v2_diagnosis import layout
    level = LevelDistribution(ALL_PRESETS[preset], seed).get(0)
    result = solve(level)
    row = dict(seed=seed, preset=preset, layout=layout(level), hash=level_hash(level),
               outcome=result['outcome'], gem=result['gem_frame'] is not None,
               gem_frame=result['gem_frame'], frames=result['frames'],
               expanded=result['expanded'], seconds=result['seconds'])
    path.write_text(json.dumps(row))
    return row


def evaluate(a):
    from collections import Counter
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.model, preset, seed, str(out), a.temperature, a.respawn, a.clock, a.dial,
             a.save_actions)
            for preset, start, count in _panels(a.panel) for seed in range(start, start + count)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(evaluate_episode, jobs))
    summary = {}
    for preset in sorted({r['preset'] for r in rows}):
        rs = [r for r in rows if r['preset'] == preset]
        summary[preset] = dict(maps=len(rs), wins=sum(r['outcome'] == 'won' for r in rs),
                               gems=sum(r['gem'] for r in rs),
                               outcomes=dict(Counter(r['outcome'] for r in rs)))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--student', required=True)
    c.add_argument('--anchor', required=True)
    c.add_argument('--panel', nargs='+', required=True, help='PRESET:START_SEED:COUNT')
    c.add_argument('--beta', type=float, default=0.0)
    c.add_argument('--workers', type=int, default=8)
    c.add_argument('--out', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', nargs='+', required=True)
    t.add_argument('--init', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--loss', choices=('full', 'direction'), required=True)
    t.add_argument('--anchor-coef', type=float, default=1.0)
    t.add_argument('--chunk', type=int, default=48)
    t.add_argument('--burn-in', type=int, default=16)
    t.add_argument('--max-chunks', type=int, default=16, help='per episode; 0 keeps all')
    t.add_argument('--epochs', type=int, default=2)
    t.add_argument('--batch', type=int, default=64)
    t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--val-frac', type=float, default=0.05)
    t.add_argument('--device', default='mps')
    t.add_argument('--seed', type=int, default=1)
    e = sub.add_parser('evaluate')
    e.add_argument('--model', required=True, help="run folder, 'planner' for the fair planner alone, or 'route' for the "
                   "full-map route planner")
    e.add_argument('--panel', nargs='+', required=True, help='PRESET:START_SEED:COUNT')
    e.add_argument('--workers', type=int, default=8)
    e.add_argument('--temperature', type=float, default=1.0,
                   help='sample from softmax(logits / T); 0 = greedy (argmax)')
    e.add_argument('--respawn', nargs='?', const='back', default=None, choices=('back', 'room', 'start'),
                   help="a death does not end the episode (same clock): 'back' (the default when "
                        "given bare) puts the player on an earlier grounded state, 'room' at the "
                        "entry of its room in room-chain levels, 'start' back at the spawn with the "
                        "gem in place (the restart rule)")
    e.add_argument('--dial', type=float, default=None,
                   help='risk dial of a run trained with --risk-dial (rl.risk_dial)')
    e.add_argument('--save-actions', action='store_true',
                   help="end each network row with 'actions' (RLE of the decisions), 'frame_skip' "
                        "and 'room_frames' (engine step of the first entry into each room)")
    e.add_argument('--clock', type=float, default=1.0,
                   help="scale every level's engine-step limit (network episodes only)")
    e.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    {'collect': collect, 'train': train, 'evaluate': evaluate}[a.cmd](a)


if __name__ == '__main__':
    main()
