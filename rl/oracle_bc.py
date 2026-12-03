"""Behaviour cloning of the fair frontier oracle into the PPO agent.

Reads the ``.npz`` episodes written by ``rl.oracle_data``, trains the agent's
actor (same architecture and observations as the PPO run whose config the data
used) with cross-entropy on the oracle's buttons, and writes a run folder that
the PPO tools understand (``config.json`` + ``model.pt``), so it can be
evaluated or used with ``--init-from``. The critic is left as initialised.

    python -m rl.oracle_bc --data runs/oracle_bc_v1/data \
        --config runs/places_night_v1/huge_only/config.json \
        --init-from runs/places_night_v1/huge_only/model.pt --out runs/oracle_bc_v1/bc
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl.ppo import Agent


def load(files):
    grids, vecs, acts = [], [], []
    for f in files:
        d = np.load(f)
        if str(d['outcome']) != 'won' and 'dagger' not in d:
            continue              # oracle episodes: winners only; DAgger labels: all
        grids.append(d['grid'])
        vecs.append(d['vec'])
        acts.append(d['action'].astype(np.int64))
    return np.concatenate(grids), np.concatenate(vecs), np.concatenate(acts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True, nargs='+',
                    help='folders of .npz episodes; FOLDER:K repeats that folder K times')
    ap.add_argument('--config', required=True)
    ap.add_argument('--init-from', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--val-frac', type=float, default=0.05)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--device', default='mps')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    folders = [(d.rsplit(':', 1)[0], int(d.rsplit(':', 1)[1])) if ':' in d else (d, 1)
               for d in a.data]
    files = sorted(f for d, _ in folders for f in Path(d).glob('*.npz'))
    if a.max_files:
        files = files[:a.max_files]
    rng.shuffle(files)
    n_val = max(1, int(len(files) * a.val_frac))
    repeat = {str(f): k for d, k in folders for f in Path(d).glob('*.npz')}
    t = time.time()
    vg, vv, va = load(files[:n_val])
    tg, tv, ta = load([f for f in files[n_val:] for _ in range(repeat[str(f)])])
    print(f'{len(files) - n_val} train levels, {len(ta)} decisions; {n_val} val levels, '
          f'{len(va)} decisions; loaded in {time.time() - t:.0f}s', flush=True)
    print('action frequencies', np.round(np.bincount(ta, minlength=6) / len(ta), 3), flush=True)

    config = json.loads(Path(a.config).read_text())
    agent = Agent(tg.shape[1:], tv.shape[1], 6, recurrent=config.get('recurrent', False))
    if a.init_from:
        agent.load_state_dict(torch.load(a.init_from, map_location='cpu',
                                         weights_only=True)['model'])
    agent = agent.to(a.device)
    params = [p for n, p in agent.named_parameters() if not n.startswith('critic')]
    optim = torch.optim.Adam(params, lr=a.lr)
    loss_fn = nn.CrossEntropyLoss()

    def batches(g, v, act, shuffle):
        idx = rng.permutation(len(act)) if shuffle else np.arange(len(act))
        for i in range(0, len(idx), a.batch):
            j = idx[i:i + a.batch]
            yield (torch.as_tensor(g[j], device=a.device), torch.as_tensor(v[j], device=a.device),
                   torch.as_tensor(act[j], device=a.device))

    @torch.no_grad()
    def validate():
        agent.eval()
        loss = correct = n = 0
        for g, v, act in batches(vg, vv, va, False):
            z, _ = agent.step_features(g, v)
            logits = agent.actor(z)
            loss += loss_fn(logits, act).item() * len(act)
            correct += (logits.argmax(1) == act).sum().item()
            n += len(act)
        agent.train()
        return loss / n, correct / n

    history = []
    steps = a.epochs * ((len(ta) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, a.lr, total_steps=steps)
    print('before: val loss %.3f acc %.3f' % validate(), flush=True)
    for epoch in range(a.epochs):
        t = time.time()
        tot = cnt = 0
        for g, v, act in batches(tg, tv, ta, True):
            z, _ = agent.step_features(g, v)
            loss = loss_fn(agent.actor(z), act)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            optim.step()
            sched.step()
            tot += loss.item() * len(act)
            cnt += len(act)
        vl, vacc = validate()
        history.append(dict(epoch=epoch + 1, train_loss=tot / cnt, val_loss=vl, val_acc=vacc,
                            seconds=round(time.time() - t)))
        print(history[-1], flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config.update(name=out.name, init_from=a.init_from, bc_data=[str(d) for d in a.data])
    (out / 'config.json').write_text(json.dumps(config, indent=1))
    torch.save({'model': {k: v.cpu() for k, v in agent.state_dict().items()}, 'config': config},
               out / 'model.pt')
    (out / 'bc_history.json').write_text(json.dumps(history, indent=1))


if __name__ == '__main__':
    main()
