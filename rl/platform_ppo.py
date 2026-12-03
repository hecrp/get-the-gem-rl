"""Fine-tune the imitation selector with clipped PPO on complete episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from pcg import PRESETS, generate_level
from .platform_experiment import MOVE_LIMIT, prepare_worker
from .platform_lookahead import Continuations, SEEDS, evaluate
from .platform_policy import make_model, play

TARGET = 30000
GAMMA_FRAME = 0.9999


def returns(durations, won):
    value = float(won)
    targets = []
    for duration in reversed(durations):
        value *= GAMMA_FRAME ** duration
        targets.append(value)
    return targets[::-1]


def rollout(job):
    checkpoint, seed, temperature, save_data = job
    model = make_model(15)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    rng = torch.Generator().manual_seed(seed + 100000)
    matrices, picks, logps = [], [], []
    explore = 0

    @torch.no_grad()
    def select(matrix):
        nonlocal explore
        scores = model(matrix).flatten()
        greedy = int(scores.argmax())
        if temperature:
            logits = (scores / temperature).log_softmax(0)
            action = int(torch.multinomial(logits.exp(), 1, generator=rng))
            explore += action != greedy
            if save_data:
                matrices.append(matrix.numpy())
                picks.append(action)
                logps.append(float(logits[action]))
        else:
            action = greedy
        return action

    level = generate_level(seed, PRESETS['large'])
    effort = [0]
    result = play(level, 'learned', max_moves=MOVE_LIMIT, select=select, effort=effort,
                  extra_features=Continuations(level, effort))
    durations = [c['frames'] for c in result['choices']]
    info = dict(seed=seed, win=result['win'], gem=result['gem'], moves=len(durations),
                explored=explore, frames=sum(durations), simulated_frames=effort[0])
    data = []
    if save_data:
        data = list(zip(matrices, picks, logps, returns(durations, result['win'])))
    return info, data


def calibration(pool, paths, out):
    rows = []
    for temp in (0., .25, .6):
        jobs = [(path, seed, temp, False) for path in paths.values()
                for seed in range(8_500_000, 8_500_012)]
        for i, (info, _) in enumerate(pool.map(rollout, jobs)):
            rows.append(dict(info, temperature=temp, initialization=1+i//12))
    (out/'calibration.json').write_text(json.dumps(rows))
    wins = {t:sum(r['win'] for r in rows if r['temperature']==t) for t in (0., .25, .6)}
    eligible = [t for t in (.25, .6) if wins[t] >= wins[0.] - 4]
    chosen = max(eligible) if eligible else max((.25,.6), key=lambda t: (wins[t], -t))
    print('calibration', wins, 'selected', chosen, flush=True)
    return chosen


def update(actor, critic, optimizer, samples, temperature):
    matrices, picks, old, targets = zip(*samples)
    matrices = [torch.from_numpy(matrix) for matrix in matrices]
    pooled = torch.stack([matrix.mean(0) for matrix in matrices])
    grid = nn.utils.rnn.pad_sequence(matrices, batch_first=True)
    valid = torch.arange(grid.shape[1])[None,:] < torch.tensor([len(m) for m in matrices])[:,None]
    old, targets, picks = torch.tensor(old), torch.tensor(targets), torch.tensor(picks)
    with torch.no_grad():
        advantage = targets - critic(pooled).flatten()
        advantage = (advantage-advantage.mean()) / (advantage.std(unbiased=False)+1e-8)
    for _ in range(3):
        for idx in torch.randperm(len(samples)).split(128):
            logits = actor(grid[idx]).squeeze(-1) / temperature
            dist = Categorical(logits=logits.masked_fill(~valid[idx], -torch.inf))
            ratio = (dist.log_prob(picks[idx]) - old[idx]).exp()
            surrogate = torch.minimum(ratio*advantage[idx], ratio.clamp(.8, 1.2)*advantage[idx])
            value_loss = (critic(pooled[idx]).flatten()-targets[idx]).square().mean()
            loss = -surrogate.mean() + .5*value_loss - .001*dist.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], .5)
            optimizer.step()


def train(pool, seed, source, temperature, out, *, initial_moves=0, first_map=50000,
          target=TARGET, milestones=()):
    torch.manual_seed(seed)
    actor = make_model(15)
    actor.load_state_dict(torch.load(source, weights_only=True, map_location='cpu'))
    critic = nn.Sequential(nn.Linear(15,64),nn.Tanh(),nn.Linear(64,1))
    optimizer = torch.optim.Adam([{'params':actor.parameters(),'lr':0.00005},
                                  {'params':critic.parameters(),'lr':0.001}])
    checkpoint = out/f'ppo_s{seed}.pt'
    torch.save(actor.state_dict(), checkpoint)
    moves = initial_moves
    next_map = first_map
    with (out/f'train_s{seed}.jsonl').open('x') as log:
        while moves < target:
            samples = []
            jobs = [(checkpoint, s, temperature, True) for s in range(next_map,next_map+12)]
            next_map += 12
            for info, data in pool.map(rollout, jobs):
                samples.extend(data)
                print(json.dumps(info), file=log, flush=True)
            update(actor, critic, optimizer, samples, temperature)
            torch.save(actor.state_dict(), checkpoint)
            before = moves
            moves += len(samples)
            for milestone in milestones:
                if before < milestone <= moves:
                    path = out / f'stage_{milestone}_s{seed}.pt'
                    torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(),
                                    optimizer=optimizer.state_dict(), moves=moves, next_map=next_map,
                                    rng_state=torch.get_rng_state()), path)
                    torch.save(actor.state_dict(), out / f'actor_{milestone}_s{seed}.pt')
                    print('checkpoint', seed, milestone, moves, flush=True)
    print('trained',seed,moves,flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/platform_lookahead_v2'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    prepare_worker()
    args.out.mkdir(parents=True, exist_ok=False)
    sources = {s:args.source/f'lookahead_128_s{s}.pt' for s in SEEDS}
    paths = {f'parent_s{s}':(p,15) for s,p in sources.items()}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker) as pool:
        temperature = calibration(pool, sources, args.out)
        for seed, source in sources.items():
            paths[f'ppo_s{seed}'] = (train(pool,seed,source,temperature,args.out),15)
        (args.out/'config.json').write_text(json.dumps(dict(temperature=temperature,
            gamma_frame=GAMMA_FRAME, target_moves=TARGET, source=str(args.source))))
        for group, seeds in [('validation', range(8_500_000,8_500_012)),
                             ('test', range(9_800_000,9_800_128))]:
            with (args.out/f'{group}.jsonl').open('x') as log:
                for i, rows in enumerate(pool.map(evaluate, [(s,paths) for s in seeds]),1):
                    for row in rows:
                        print(json.dumps(row),file=log,flush=True)
                    if i%16==0:
                        print(group,i,flush=True)


if __name__=='__main__':
    main()
