# Reinforcement learning (`rl/`)

`rl.GemEnv` is a [Gymnasium](https://gymnasium.farama.org/) environment over the engine. Rewards, observations, frame skipping and level sampling live only in `rl/`; `game/` and `pcg/` never import it (or Gymnasium). `terminated = won or dead`, `truncated = timeout`.

```python
from rl import GemEnv
from pcg import PRESETS, LevelDistribution

train = LevelDistribution(PRESETS["small"], start_seed=0, num_levels=200)
env = GemEnv(levels=train, frame_skip=4, gem_reward=0.5)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## The final network

The network the game races against is `ft_s12`. It is a recurrent PPO policy (GRU) that sees only its local view, its own odometry and memory channels; no planner or simulator runs at play time. It plays chains of up to eight rooms with enemies and lifts under the game's restart rule: a death sends the player back to the first room and only the clock keeps running ([Restarting from the first room](#restarting-from-the-first-room)).

On 1,764 fresh maps, never used for any choice, it wins 96.0 % ("Fresh maps: the final figure" under [Restarting from the first room](#restarting-from-the-first-room)):

| Network | All presets | `rooms_mv_8_hard` |
|---|---|---|
| PPO with route imitation (`bc_anneal`) | 88.8 % | 79.1 % |
| DAgger on deaths, round 2 | 91.3 % | 81.1 % |
| **Round 2 fine-tuned with the restart rule (`ft_s12`)** | **96.0 %** | **91.6 %** |

A second seed of the whole last stage, `ft_s13`, wins 95.7 % and 92.4 %.

### Lineage

Each run starts from the weights of the one before (`--init-from`). About 565M environment steps in all.

| Runs | Maps | Steps | What it added |
|---|---|---|---|
| `places_large_v1/lifelong_s1` to `places_combo_v2/gru_win6_ks_s4` (10 runs) | `large`, then `huge` | 430M | Exploration from place novelty and path integration, then GRU memory ([Place novelty with path integration](#place-novelty-with-path-integration)) |
| `ppo_demo_20261201/lm_control` | `v2_huge` | 20M | Landmark channels; the control arm of [starts from planner demonstrations](#starts-from-planner-demonstrations) |
| `ppo_plr_20261201/uniform` | `v2_huge`, with 8 of 32 environments on `huge` | 20M | Uniform level sampling; the control arm of [prioritised level replay](#prioritised-level-replay) |
| `ppo_rooms_20261203/rooms_hardmix` | `rooms_train` | 20M | [Room chains](#training-on-room-chains) |
| `ppo_rooms_hard_20261203/hard_plain` | `rooms_train_hard` | 20M | [Harder room chains](#harder-room-chains) |
| `ppo_rooms_mv_20261204/mv_plain` | `rooms_mv_train` | 25M | [Enemies and lifts](#rooms-with-enemies-and-lifts) |
| `ppo_rooms_dagger2_20261207/dagger2_s12` | `rooms_mv_train` | 20M | [Route imitation](#imitating-the-route-planner) and [DAgger on deaths](#dagger-on-deaths) |
| `ppo_rooms_start_20261208/ft_s12` | `rooms_mv_train` | 10M | The restart rule |

### Recipe from `mv_plain`

The steps after `mv_plain` (`runs/` is not in the repository). All training runs share these flags:

```bash
CACHE=runs/level_cache/rooms_mv_train_3000000_8000.levels
COMMON=(--preset rooms_mv_train --start-seed 3000000 --num-levels 8000 --level-cache $CACHE
  --no-goal-vector --coarse-view --mover-view --enemy-ahead --recurrent --sequence-length 16
  --odometry --place-coef 0.02 --place-cell 32 --breadcrumbs --lifelong-cap 5 --explore-map --map-cell 64
  --landmarks --place-after-gem 1 --win-reward 6 --gem-reward 3 --gamma 0.999 --lr 1.5e-4
  --value-warmup 25 --threads 2 --env-workers 6 --log-every 25 --eval-every 1000
  --eval-episodes 32 --ckpt-every 500)
ROUTES=runs/route_demos_20261206/rooms_mv_train
R1=runs/ppo_rooms_dagger_20261207/recovery          # round-1 recoveries
R2=runs/ppo_rooms_dagger2_20261207/recovery_s12     # round-2 recoveries
IMITATE=(--total-steps 20000000 --init-from runs/ppo_rooms_mv_20261204/mv_plain/model.pt
  --safety-horizon 8 --safety-coef 1.0 --safety-steps 10000000
  --demo-bc-envs 4 --demo-bc-coef 1.0 --demo-bc-steps 10000000)
```

1. Build the level cache:
   `python -m pcg.level_cache build --preset rooms_mv_train --start-seed 3000000 --count 8000 --out $CACHE`.
2. Collect route demonstrations from the planner. Seeds from 3,000,000 were stopped after about 1,500 levels, with 1,478 wins:
   `python -m rl.route_planner --preset rooms_mv_train --start-seed 3000000 --count 3000 --out $ROUTES`.
3. Train `bc_anneal`, which imitates the routes. It is only needed to collect the first round of recoveries:
   `python -m rl.ppo "${COMMON[@]}" "${IMITATE[@]}" --seed 12 --demo-bc $ROUTES --runs-dir runs/ppo_rooms_bc_20261206 --name bc_anneal`.
4. DAgger, round 1:
   * `bc_anneal` plays 4,000 other training levels, and the planner plans a win from 8 and 24 decisions before each death:
     `python -m rl.death_recovery --model runs/ppo_rooms_bc_20261206/bc_anneal --preset rooms_mv_train --start-seed 3002000 --count 4000 --level-cache $CACHE --cuts 8 24 --demos --out $R1`.
   * Train `dagger_s12` the same way as step 3, with `--demo-bc $ROUTES $R1/demos`.
5. DAgger, round 2:
   * Collect recoveries again, this time with `--model` set to `dagger_s12` and `--out $R2`.
   * Train `dagger2_s12` with `--demo-bc $ROUTES $R1/demos $R2/demos --demo-bc-weights 0.4 0.3 0.3`.
6. Fine-tune with the restart rule. There is no imitation and no safety labels at this stage:
   `python -m rl.ppo "${COMMON[@]}" --env-workers 4 --start-respawn --total-steps 10000000 --seed 12 --init-from runs/ppo_rooms_dagger2_20261207/dagger2_s12/model.pt --name ft_s12`.
7. Evaluate on fresh seeds:
   `python -m rl.expert_iteration evaluate --model runs/ppo_rooms_start_20261208/ft_s12 --respawn start --panel rooms_mv_4:76000000:256 rooms_mv_8:76000000:512 rooms_mv_8_hard:76000000:512 rooms_var_8:76000000:256 rooms_8_max:76000000:256 --out OUT`.

On a 14-core Apple M4 Pro, two 20M runs side by side take about 4 hours, the 10M fine-tune about 1.3 hours, and a recovery collection about an hour.

### Dead ends

These experiments are kept below as part of the record. None of them is on the path above.

* **[A risk dial](#a-risk-dial).** The network ignores the dial.
* **Round 1 of DAgger alone.** It gave no clear gain; round 2, with more recoveries in the mix, did.
* **The whole round-2 recipe retrained with the restart rule** (`start_s12`, `start_s13`). It does as well as the 10M fine-tune, for twice the steps.
* **[Starts from planner demonstrations](#starts-from-planner-demonstrations)** on `v2_huge`. They added nothing over the control arm; the landmark channels were what helped.
* **[Prioritised level replay](#prioritised-level-replay).** It tied uniform sampling, so the uniform arm went forward.

## `GemEnv`

```python
GemEnv(levels=1, *, obs_mode='grid', grid_size=(31, 21), view='follow',
       goal_vector=True, frame_skip=4, win_reward=1.0, gem_reward=0.0,
       death_penalty=0.0, step_penalty=0.0, distance_shaping=0.0,
       max_steps=FROM_LEVEL, shaping_gamma=None, coarse_view=False,
       render_mode=None, level_cache_size=64)
```

### Levels

`levels` can be a built-in number (1–9), a path, a `Level`, a list of those, or anything with `sample(rng)` (`LevelDistribution`, `LevelPack`). A level is drawn from `env.np_random` on each `reset`. `reset(options={"level": ...})` forces one, which is useful to evaluate on held-out seeds.

### Observation

With `obs_mode="grid"` (the default) the observation is a dict:

- `grid`: `(5, 21, 31)` `uint8`, an egocentric tile crop centred on the player with channels `solid, hazard, gem, door, outside`. Side walls count as solid, and the gem channel clears once the gem is carried.
- `vec`: `(12,)` `float32`: velocity, `grounded`, `has_gem`, `needs_door`, the player's offset inside its tile, the gem and door offsets in screens, and the fraction of time left. `goal_vector=False` zeroes the gem/door offsets so the agent must find them by looking.

With `coarse_view=True` (PPO flag `--coarse-view`), the grid has shape `(10, 21, 31)`. The first five channels retain single tiles for jump timing. The next five repeat the same features over a larger area. Each coarse cell marks features overlapping its 4 × 4 tile block. Both crops centre on the cell containing the player. At a world edge part of the view extends outside the map. During transfer from a local model, the additional input weights start at zero and train alongside the original weights.

With `mover_view=True` (PPO flag `--mover-view`), four more channels follow the local and coarse crops, aligned with the local crop: `enemy` and `lift` mark the tiles a mover covers now, and `enemy_soon` and `lift_soon` the tiles it covers `MOVER_SOON` (16) steps later, which shows where it is heading. A level without movers leaves them empty. With `enemy_ahead=True` as well (`--enemy-ahead`), two more channels mark the tiles each enemy covers `ENEMY_AHEAD` (8 and 32) steps later; a jump onto a ledge lasts about 20 to 36 steps. When `--init-from` loads a model without these channels, their input weights start at zero, so the model starts out behaving as before.

With `obs_mode="pixels"`, `grid` is replaced by `pixels`, a `(160, 240, 3)` frame:

- `view="follow"`: camera on the player (partial observability).
- `view="full_small"`: the whole world, for worlds up to 480×320.

Both have the same shape, so the same network can compare partial and full observability. Grid mode never imports pygame. See [Rendering](rendering.md) for the views.

### Actions

`Discrete(6)`: `NOOP, LEFT, RIGHT, JUMP, LEFT_JUMP, RIGHT_JUMP`, held for `frame_skip` engine steps (default 4). The repeat stops at a terminal step, and `info["engine_steps"]` says how many ran.

### Reward

Sparse by default: `+win_reward` (1.0) on victory. Optional terms:

| Parameter | Effect |
| --- | --- |
| `gem_reward` | once, on pickup, only in door levels |
| `death_penalty` | applied on death |
| `step_penalty` | applied per engine step |
| `distance_shaping` | potential-based shaping, described below |

**Distance shaping** uses the negative remaining straight-line distance via the gem to the door, measured in screens. Earlier experiments used `c·(Φ(s′) − Φ(s))`, which can change the objective under discounting. Pass `--discounted-shaping` to PPO (or set `GemEnv(shaping_gamma=gamma)`) to use `c·(γΦ(s′) − Φ(s))` once per decision. Victory and death have zero final potential. A timeout keeps its potential for the trainer's time-limit bootstrap. Both modes use straight-line distance, so a necessary detour can initially take the agent further from the goal.

### `info`

`is_success`, `has_gem`, `gem_collected_event`, `step_count`, `level_name`, `engine_steps`, and `level_ref`: where the level came from, as a JSON-native dict (`{"kind": "builtin", "n": 7}`, `{"kind": "pcg", "preset": "tiny", "seed": …, "config": {…}, "generator_version": 1}` or `{"kind": "custom", "hash": "sha256:…"}`), on every `reset` and `step`. It comes from `LevelDistribution.last_ref`/`LevelPack.last_ref` or from the number, path or `Level` given, and never touches an RNG. The generator's `metadata` (in particular `waypoints`, the level's solution) is never exposed.

## Baselines and speed

```bash
python -m rl.evaluate --levels 1-9 --per-level --episodes 30      # uniform random policy
python -m rl.evaluate --policy right --levels 1-9 --per-level --episodes 1
python -m rl.evaluate --preset small --start-seed 1000000 --num-levels 100
```

Measured on an Apple M4 Pro (one core, `frame_skip=4`):

- A uniformly random policy wins only level 1, 10 % of the time, and none of the generated `small` levels. Holding RIGHT_JUMP wins level 3 and nothing else.
- Throughput is about 38 000 env steps/s (≈150 000 engine steps/s) in grid mode, 3 400 env steps/s with `pixels`/`follow` and 490 env steps/s with `pixels`/`full_small`.

## PPO baseline (`rl/ppo.py`)

A single-file PPO in the style of CleanRL: a small CNN reads the tile grid, an MLP the feature vector, and a shared actor-critic head sits on top. Timeouts are bootstrapped from the value of the final observation. It uses Apple-silicon `mps` (or CUDA) when available; on the CPU the convolutions are about 15× slower. It needs the packages in `requirements-train.txt`.

```bash
python -m rl.ppo --levels 1-6 --total-steps 3000000 --eval-every 50
python -m rl.ppo --levels 1-6 --total-steps 3000000 --eval-every 50 --distance-shaping 1.0
python -m rl.ppo --preset tiny --num-levels 100 --total-steps 5000000 --distance-shaping 1.0 --eval-every 100
```

To fine-tune on larger maps, pass `--init-from runs/<small-run>/model.pt --preset large --name <new-run>`. This loads the actor and critic into a fresh run with a new optimizer, learning-rate schedule and step count. The new run uses its own level and reward settings. Use `--resume` to continue an existing run from its full checkpoint.

`--start-curriculum` changes the reset distribution during training on procedurally generated levels. Half of reset attempts use the normal spawn. The others sample a safe, grounded position on the approach to the gem, falling back to the normal spawn if needed. The eligible range grows from the last two approach ledges to the entire approach over the training run. Every episode still requires picking up the gem and returning it on door levels. Evaluation and policy replays use the standard spawn.

`--preset large --mix-preset small` dedicates half of the vector environments (rounded down) to the secondary preset throughout training. This controls the proportion of decisions. Shorter episodes can contribute more completed games to the training metrics. PPO evaluation and recorded replays target the primary preset.

`--win-reward W` sets the reward for a victory (default 1.0); with `--gem-reward` it scales the task signal against intrinsic bonuses. When a `GRU` run (`--recurrent`) starts `--init-from` a feed-forward model, the GRU's candidate block starts at zero, so the memory contributes nothing and the policy is unchanged until training moves those weights.

Evaluation (`--eval-every`, `eval.json`) gives every evaluation env a fixed quota of episodes and counts all of them, from a fixed seed, so each evaluation plays the same levels. Earlier versions counted the first `--eval-episodes` episodes to finish, which over-represented short games (quick wins and early deaths); numbers before this change are not comparable with later ones.

`--kickstart MODEL` adds `KL(teacher || agent)` to the loss, computed on the agent's own rollout states with a frozen feed-forward teacher (Schmitt et al., 2018). `--kickstart-coef` sets its weight at the start, and `--kickstart-steps` anneals that weight linearly to zero over the given number of env steps (0 keeps it constant). `--value-warmup N` trains only the critic head for the first `N` updates, with the policy and encoder frozen. This is meant for starting from a behaviour-cloned actor whose critic was never trained.

`--detach-critic` trains the linear value head on features detached from the value loss. The policy and entropy losses still update the shared encoder. This changes gradient flow during training and keeps the saved model compatible with existing rollout tools.

Each run writes `runs/<name>/`:

| File | Contents |
| --- | --- |
| `config.json` | the run's configuration |
| `progress.csv` | training curve, plus train/test success at each evaluation |
| `eval.json` | final success per level, or on training seeds vs held-out seeds (from 1 000 000 on) |
| `model.pt` | the trained model |
| `status.json` | state (`running`, `finished`, `failed`, `stopped`), pid, heartbeat and progress |
| `metrics.jsonl` | the `progress.csv` columns plus elapsed time, learning rate, episode length, action histogram and time left |
| `ckpt/update_NNNNNN.pt` | resumable checkpoints, with `--ckpt-every` |
| `replays.jsonl` | numbered replays of the policy, with `--replay-every` or `rl.rollout` |

Opt-in flags (without them the run is bit-identical to before): `--ckpt-every`, `--ckpt-keep`, `--ckpt-thin`, `--replay-every`, `--replay-n`, `--resume [CKPT]`, `--group`, `--runs-dir`. `SIGTERM`/`SIGINT` stop after the current update with a checkpoint, `model.pt`, a partial `eval.json` and `state: "stopped"`. `python -m rl.rollout` records replays or evaluation sweeps from any checkpoint. See [Dashboard](dashboard.md#observable-training).

## First results

Apple M4 Pro, one seed per setting, 64 evaluation episodes per set; 32 envs × 128 steps, `frame_skip=4`, `gem_reward=0.5`:

| Setting | Steps | Wall time | Result |
| --- | --- | --- | --- |
| Levels 1–6, sparse reward | 3 M | 11 min | 100 % on every level. Evaluation success 2 % at 0.2 M steps, 53 % at 0.6 M, 100 % from 1.0 M. |
| Levels 1–6, `distance_shaping=1.0` | 3 M | 11 min | 100 % on every level, 97 % already at 0.2 M steps (≈5× faster). |
| `tiny`, 10 training levels, shaped | 5 M | 28 min | 100 % on training levels, **31 %** on unseen levels (20 % greedy): memorisation. |
| `tiny`, 100 training levels, shaped | 5 M | 27 min | 100 % train, 98 % unseen (83 % greedy). |
| `tiny`, 1 000 training levels, shaped | 5 M | 29 min | 100 % train, 100 % unseen. |
| `tiny`, unbounded levels, shaped | 5 M | 29 min | 100 % train, 100 % unseen. |

The results reproduce, in miniature, the Procgen/CoinRun finding that agents trained on few levels memorise them instead of generalising. A uniformly random policy wins 2 % of unseen `tiny` levels. The four `tiny` runs ran concurrently.

These are single-seed results. `tiny` is one screen at difficulty 0.2, so generalisation saturates by 100 levels; harder presets, `goal_vector=False` or no shaping should spread the curve out.

### Transfer to four-by-four-screen maps

We adapted one `small` model pretrained for about 10M steps. Each run on `large` used 524,288 additional decisions, a learning rate of 0.0002, distance shaping of 1.0, and training level seeds in [0, 1,000,000). We used three training seeds (1, 2, 3) for each setting. Evaluation sampled actions on the same 64 maps (seeds 4,000,000 through 4,000,063), one complete episode per map per policy.

The three policies trained from scratch won 0, 0 and 0 episodes. Starting from the `small` weights gave 3, 4 and 5 wins with the original shaping and 5, 3 and 5 with discounted shaping. The source model itself won 7 of 64 episodes before adaptation. All six fine-tuned policies finished below that observed score. Across their 384 episodes, they reached the gem 32 times and won 25 of those games.

### Wider field of view on large maps

Three runs fine-tuned the same `small` model with `--coarse-view --discounted-shaping`. Each used 524,288 decisions on `large`. The local-view controls used the same parent weights, training seeds and hyperparameters. We evaluated all six models and the original `small` model on a fresh panel of 96 maps (seeds 5,000,000 through 5,000,095), with one sampled episode per model and map.

The local models won 4, 4 and 4 episodes. The two-scale models won 1, 1 and 2. The source model won 7 of its 96 episodes. Across 288 episodes per view, the local models collected 12 gems and the two-scale models collected 9. We counted a local timeout when the player's positions during the final 128 decisions spanned less than one screen on both axes. This occurred in 215 local-view episodes and 231 two-scale episodes. The additional view remains an experimental option.

### Training starts and critic gradients

We fine-tuned the local policy from the same `small` weights with discounted shaping and 524,288 decisions per seed. All evaluations used the standard spawn and sampled actions. On 96 fresh `large` maps (seeds 6,000,000 through 6,000,095), the control won 2, 1 and 3 games across three training seeds. With `--detach-critic` it won 5, 7 and 4. The start curriculum alone gave 1, 4 and 1 wins. Combining both options gave 2, 1 and 2. The source policy won 9 of 96 before fine-tuning.

Across 64 fresh `small` maps per seed, the control won 161 of 192 games, the detached critic 157, the curriculum 113 and the combination 116. The source policy won 62 of 64. Detaching the critic improved observed success on `large` relative to ordinary fine-tuning in all three seeds. The source model still had the highest observed success rate on both presets.

## Notes for building on `GemEnv`

- **Keep `Level` objects stable per worker.** The renderer caches its static layer by `Level` identity; `LevelDistribution.get(i)` returns the same object for a given seed.
- **Use fixed-shape views to batch pixels.** `follow` and `full_small` both give `(160, 240, 3)`; `FULL` with `canvas_size=None` changes shape with the level.
- **Never expose `metadata.waypoints`.** It is the critical path of the level, and handing it to the agent gives the route away.
- **Frames cost far more than steps.** With pixel observations, drawing dominates throughput (see [Rendering](rendering.md#frame-cost)).

## Research log

The experiments in the order they were run, dead ends included. [The final network](#the-final-network) gives the path that worked.

### Mixed-size fine-tuning

Using the same parent, seeds, detached critic and budget of 524,288 decisions, we allocated 16 training environments each to `small` and `large`. On the previous 96 large maps, the mixed runs won 4, 5 and 8 episodes versus 5, 7 and 4 for large-only training. On the 64 small maps, the mixed runs won 165 of 192 episodes in total, compared with 157 for large-only training and 62 of 64 for the parent.

On an additional 192 large maps (seeds 7,000,000 through 7,000,191), mixed training won 7, 7 and 11 episodes, large-only training won 6, 10 and 5, and the parent won 16. Each policy played one sampled episode per map from the standard spawn. Mixed training preserved more small-map performance in aggregate. Neither fine-tuning condition outperformed the parent on large maps at this budget.

### Bounded goal offsets

The optional `--bounded-goal` flag in PPO and rollout scales each gem and door offset pair by the larger of one and its largest absolute component, in screen units. The policy retains the bearing to a distant target and the original offsets for nearby targets. For example, evaluate the original weights with `python -m rl.rollout --run small_n0_shaped_s1 --preset large --sampled --bounded-goal`.

With the same pretrained weights and sampled actions, bounding raised wins from 16 to 27 on the previous 192 large maps and from 8 to 20 on 128 additional maps starting at seed 8,000,000. Both encodings won 62 of 64 small maps. The previous large panel informed the experiment. Each policy played one episode per map.

Three mixed-size PPO runs with the bounded encoding and otherwise identical fine-tuning settings won 6, 4 and 4 of the 128 additional maps, compared with 5, 10 and 11 for the previous mixed runs. They won 38, 31 and 22 of the 64 small maps. The gain was observed when changing the input to the original weights. All runs share one pretrained parent.

### Imitating landings on the solver route

Run `python -m rl.subgoals --out runs/subgoals_s1` with the pretrained small checkpoint in place and a fresh output directory. The guided solver held each action for four engine ticks and searched up to 10,000 nodes per map. Of 32 large training maps (seeds 0–31), 31 yielded demonstrations that replayed successfully with the ordinary time limit. These provided 17,286 decisions. We trained the controller and target predictor jointly for six epochs by imitation, starting from the small PPO weights. The autonomous selector projects its predicted offset onto a visible landing or goal candidate at each decision. The guide supplies successive target coordinates from a verified demonstration.

For each preset we evaluated 12 fresh maps starting at seed 9,000,000, with two sampled episodes per map and policy. On large, the original bounded-goal policy won 1/24, autonomous control won 0/24 and guided control won 0/22 (one map lacked a solver trace). On small, the corresponding counts were 22/24, 6/24 and 4/24. From expert snapshots the controller reached 47/55 sampled large landing targets and 47/60 small targets within twice the recorded segment duration plus eight decisions. Landing acceptance requires a grounded player within eight horizontal pixels and two vertical pixels of the recorded point. The guided controller follows a fixed sequence even after deviating. Local probes start on the demonstration and therefore measure a different state distribution from full episodes.

### Recovery after a missed landing

`python -m rl.recovery --model runs/subgoals_s1/model.pt --out runs/recovery_v1/episodes.jsonl` compares two continuations from the first observed airborne-to-grounded transition that misses the guided landing target. Both branches start from the same snapshot and use the same action-sampling seed. The replanner uses the generated map's waypoints and verifies its proposed actions under the remaining episode clock. It replans once.

We tested 20 new large maps from seed 9,100,000 with two episodes per map. The experiment captured 39 missed landings, and search found a winning continuation in all 39. The fixed guide reached its next target in 18 cases and the replanned guide in 26. Each guide can assign a different target. The learned controller collected zero gems in either branch.

`python -m rl.recovery_train --model runs/subgoals_s1/model.pt --pairs runs/recovery_v1/episodes.jsonl --out runs/recovery_v1/training` compares one epoch of rehearsal with one epoch in which half the examples are replaced with expert actions from missed landings. Both variants use 11,096 examples and start from the same controller. The recovery examples came from 21 separate training maps in the range 100–123. Both variants reached the first recalculated target in 26/39 cases and collected zero gems. Evaluation starts at the recorded miss and uses the recalculated guidance.

### Bounded simulator assistance

Run `python -m rl.rescue --out runs/rescue_v1/episodes.jsonl` with the controller trained in the landing imitation experiment. The comparison starts at the usual spawn on 24 large maps from seed 9,200,000, with two sampled episodes per map. Each pair shares the same checkpoint, action-sampling seed, time limit and ordered list of landing targets. A map without a verified initial demonstration is recorded as such and skipped by both branches.

The assisted branch requests a rescue after an airborne-to-grounded transition that misses the current landing target. Each request searches up to 1,200 expanded states and 32 decisions of four engine frames from the current snapshot. Search aims for the pending target using the usual landing tolerance. When it finds a sequence, the simulator executes it in the live episode and returns control to the learned policy. An unsuccessful search consumes one of the three requests and leaves the live state intact. The log records all played actions, intervention locations, executed rescue sequences and the number of learned decisions between requests. Both branches use privileged guidance from the same demonstrated route.

Of 24 maps, 23 yielded a verified demonstration, giving 46 paired episodes. Each branch collected zero gems and won zero games. The median was four targets reached with either branch. The median ordinal position of the gem target in the expert route was 54. All 92 action traces replayed with the recorded outcome and every executed rescue reached its target. Assistance increased the number of targets reached in five pairs, decreased it in five and left it equal in 36. The controller requested assistance 133 times. The bounded search found 51 executable recoveries, and 43 episodes used all three requests. The median gap between consecutive requests was ten learned decisions. Both rapid retries and the bounded search's coverage limit the interpretation of this comparison. In particular, an unsuccessful search may reflect its node or time budget, or the requirement to return to the pending target.

### Selecting simulator-validated landings

Run `python -m rl.platform_policy --out runs/platform_v1`. At each grounded state the simulator tries short walks and jumps with different takeoff positions and horizontal travel. It retains winning moves and live landings, deduplicates their endpoints, and executes the selected sequence under the ordinary episode clock. Each rollout allows up to 180 selections. These actions can change at a single engine frame, whereas the earlier PPO baseline holds each action for four frames.

The pilot compares three selectors over the same candidates. The greedy selector ranks progress toward the gem or door and penalizes revisits. The waypoint teacher uses the generator's next waypoint on the outward trip and the door on the return trip. The learned selector is a small MLP trained by imitation on candidate rankings from 32 teacher rollouts (large seeds 200–231). It receives candidate displacement, duration, progress toward the game objective, pickup and win flags from simulation, and local visit counts. Generator waypoints remain available to the teacher during evaluation. The learned and greedy selectors use the objective coordinates and simulator state.

The teacher produced 2,041 labeled choices, picked up all 32 training gems and won 31 training games. The held-out panel starts at seed 9,300,000 and contains 20 large maps. The three selectors each play one deterministic episode per map. The original PPO policy with bounded goal offsets is also evaluated on these maps with two sampled episodes per map.

On the 20 held-out maps, the greedy selector collected 1 gem and won 1 game. The learned selector collected 12 gems and won 10 games. The waypoint teacher collected 20 gems and won 17 games. The learned selector hit the 180-selection budget in 10 episodes, compared with 19 for the greedy selector and 3 for the teacher. PPO with bounded goal offsets collected 5 gems and won 5 of its 40 sampled episodes. The strongest controlled comparison is among the three selectors, which share simulator access, action timing and the selection limit. All 60 macro-action traces replayed under the standard clock with their recorded endpoints and outcomes.

A follow-up evaluated the 180-selection losses on the same 20-map panel with the selection limit raised to 360, using the original checkpoint, selectors and episode clock. Every reevaluated trace reproduced its original prefix. Four learned-policy losses became wins and needed 252–352 selections. The learned totals rose to 16 pickups and 14 wins. The waypoint teacher converted one loss, reaching 18 wins and 20 pickups. Both selectors still failed to deliver the gem on seeds 9,300,004 and 9,300,016. The longer selection limit was chosen after reviewing the original panel, so this is a paired budget diagnostic on that panel.

### Return memory and correction data

Run `python -m rl.platform_experiment --out runs/platform_v2 --workers 6` with the original landing selector at `runs/platform_v1/model.pt`. The experiment uses 128 training maps (large seeds 200–327) and a fresh panel of 48 evaluation maps (large seeds 9,400,000–9,400,047). Every policy starts at the ordinary spawn and can select up to 360 maneuvers under the level's standard clock.

The return-memory variant uses the original weights. It records directed destinations offered by the simulator throughout the episode, grouping endpoints at tile resolution and recording the shortest observed duration per connection. After pickup it searches backward from observed positions near the door, prefers live candidates that reduce the estimated route cost, and penalizes repeated directed transitions. It takes a candidate that reaches the door whenever one is available. The graph can merge different takeoff positions, so the executed move always comes from the candidates validated at the current exact state.

For the data comparison, the waypoint teacher plays each training map and labels every move. The original model also plays each map, and the teacher labels the same available candidates at every fourth decision in these rollouts. The teacher advances past waypoints actually reached by the learner and uses the door as its target after pickup. These are local correction labels from one frozen learner rollout per map. Two models start from the same initialization and train for 12 epochs with equal numbers of examples. Both use one shared subset of teacher examples. The rest come either from additional teacher rollouts or from the correction labels. The checkpoint, seed ranges and evaluation mode are fixed across the paired comparisons.

The training rollouts produced 9,467 teacher labels and 5,614 correction labels. Each new model trained on 9,466 examples, of which 4,733 expert examples were shared. The expert-only model collected 32 gems and won 32 of 48 evaluation games. The model with correction data collected 40 gems and won 39 games. On paired maps, the correction model won nine games the expert-only model lost and lost two games the expert-only model won. Among the 30 maps both models won, the median paired frame difference was 99 fewer frames with corrections. The median over all wins was 6,321 frames with corrections and 4,769 with expert-only data. The two sets of won maps differ.

The original model collected 36 gems and won 34 games. Adding return memory kept all 36 pickups, converted one more to a win, and changed the median completion time on the 34 shared wins by nine additional frames. The waypoint teacher won all 48 games. All 240 trajectories replayed with their recorded landing positions and outcomes. This comparison uses one training initialization and a single round of correction labels.

### A second round of correction data

Run `python -m rl.platform_corrections --out runs/platform_v3` with the first selector at `runs/platform_v1/model.pt` and the previously corrected selector at `runs/platform_v2/corrections.pt`. On the same 128 training maps (large seeds 200–327), the waypoint teacher labels every decision of its own rollouts and every fourth decision of the two frozen learner rollouts. The first frozen learner supplies round-one labels. The previously corrected learner supplies round-two labels. Each teacher label chooses among the simulated candidates available at the learner's actual state.

The experiment trains three datasets with equal numbers of examples. The control uses only teacher rollouts. The round-one dataset uses half teacher rollouts and half round-one labels. The round-two dataset replaces half of the round-one labels with round-two labels, retaining the other examples. For each dataset, three models train from scratch with initialization and shuffle seeds 1, 2 and 3 and identical optimization settings. All three initializations share the sampled datasets and the two frozen policies used to collect their labels.

All nine resulting policies play 48 new large maps (seeds 9,500,000–9,500,047) with the standard spawn, engine clock and limit of 360 maneuvers.

The rollouts provided 9,467 expert labels, 5,614 first-round labels and 5,033 second-round labels. Every model used 9,466 examples. The second-round dataset replaced 2,366 labels from the first round. With 48 episodes per model, the expert-only runs won 38, 36 and 39 games. The first-round runs won 33, 32 and 35. The second-round runs won 34, 32 and 34. The second round changed the win count by +1, 0 and −1 across the three seeds.

As a check on panel sensitivity, we played the two saved checkpoints from `runs/platform_v2` on the same 48 new maps, using the same rollout settings. The original expert-only checkpoint won 38 games and the corrected checkpoint won 36, versus 32 and 39 on the previous panel. The loss of the correction advantage therefore also occurred with the exact earlier weights. The newer seed repeats vary initialization and shuffling while holding the collected data fixed.

All 432 trajectories from the nine new runs replayed at their recorded landing positions with the same outcomes. On maps won by both rounds, their median paired completion-time differences for seeds 1–3 were 0, −101 and 0 engine frames.

### Correction labels triggered by repeated transitions

Run `python -m rl.platform_targeted --out runs/platform_v4` using the expert-only checkpoint at `runs/platform_v3/expert_s3.pt` as the frozen learner. On large training seeds 200–327, the waypoint teacher labels its own rollouts and ranks available moves on the learner's rollouts. The collector records directed transitions between tile-rounded positions, with the current waypoint and gem status included in the key. An eligible targeted label occurs when the learner proposes a transition seen within the last 24 decisions and the teacher proposes a different transition outside that recent history. The collector takes at most one targeted label per transition and waypoint per episode. The periodic control samples every fourth decision with the same eligibility check for the teacher's alternative, independent of whether the learner's transition was repeated.

For each initialization seed (1, 2 and 3), three policies train from scratch on equal numbers of examples. The expert-only control uses all expert demonstrations. Each corrected version replaces the same subset of the demonstrations, using either periodic or targeted labels. The replacement budget is at most one eighth of the expert dataset, capped by the number of available labels in both correction pools. Each resulting policy plays 48 new large maps (seeds 9,600,000–9,600,047), with the same initialization settings, normal spawn and engine clock, and a budget of 360 maneuvers during evaluation.

Across 128 learner rollouts, the collector found 185 targeted labels and 3,334 eligible periodic labels. It recorded at least one targeted label on 24 of 29 learner losses and 28 of 99 wins. Each model trained on 9,467 examples. The two correction variants replaced 185 expert examples each, approximately 2% of the dataset.

On the 48 held-out maps, the expert-only models won 42, 33 and 38 games. Periodic correction won 37, 33 and 37 games. Targeted correction won 38, 32 and 36 games. Targeted sampling changed the win count relative to periodic sampling by +1, −1 and −1. This measures the effect of a small replacement with labels from this specific detector and one frozen learner.

All 432 evaluation trajectories replayed with their recorded endpoints and outcomes. On the maps won by both correction variants, the median paired frame changes for targeted versus periodic across seeds 1–3 were 0, −473 and −14.

### Changing one decision at the first detected loop

Run `python -m rl.platform_loop_diagnostic --out runs/platform_loop_v1`. This retrospective diagnostic uses the expert-only checkpoint with the most wins from each of the two preceding 48-map panels (`platform_v3/expert_s3.pt` and `platform_v4/expert_s1.pt)). The saved decisions serve as the control. The intervention uses the same loop detector as the label-collection experiment. At its first trigger, the waypoint teacher substitutes a single simulator-validated move. The learned selector makes all remaining decisions and retains its visit history. Both versions have the usual engine clock and the same limit of 360 maneuvers.

Each intervention trace is checked against the corresponding saved action prefix. If the detector never triggers, the entire action trace must match. The comparison includes wins as well as losses. The teacher's access to generator waypoints and the retrospective checkpoint selection make this a diagnostic for the effect of one correction, using the existing panels.

The detector fired in 39 of 96 episodes, including all 15 control losses and 24 of 81 control wins. It fired before pickup in 35 episodes and while carrying the gem in four. The control and intervention each collected 84 gems and won 81 games. On seed 9,500,021, changing selection 80 converted a loss into a win. On seed 9,600,029, changing selection 50 converted a win into a loss before pickup. All other win outcomes were identical. All 96 intervention traces replayed with their recorded positions and outcomes.

### Training-map count and second-maneuver observations

Run `python -m rl.platform_lookahead --out runs/platform_lookahead_v2`. The waypoint teacher generates trajectories on 512 large maps (seeds 200–711). The 128-map condition uses the first 128 of those maps. Both feature conditions use the same teacher actions and candidate order. Each of the four conditions trains three models from scratch with initialization and shuffle seeds 1, 2 and 3, a batch size of up to 128 and 900 optimizer updates per model.

The augmented selector receives three additional features per candidate landing. They indicate a continuation with a vertical displacement of at least one tile, the maximum upward displacement and whether a continuation reaches an unvisited position or wins. The probe set uses two jump timings and one walk in each direction plus a vertical jump. Continuations are simulated under the level clock and cached by endpoint, vertical velocity, possession of the gem and remaining time up to the maximum probe schedule. The probe set estimates continuation geometry. All selected moves come from the full first-maneuver candidate set.

The 12 checkpoint evaluations use the same 128 new large maps (seeds 9,700,000–9,700,127), normal spawn and engine clock, and a 360-maneuver limit. Each log row includes the exact gem pickup frame, evaluation wall time and actual simulator frames used to generate candidates, including failed probes. Evaluation checks every played trajectory's landing positions and outcome by replaying its engine actions.

The 128- and 512-map datasets contained 9,467 and 36,625 labeled choices. Across the three seeds, the local selector won 92, 84 and 105 games with 128 maps and 95, 93 and 83 with 512 maps. The augmented selector won 96, 99 and 103 games with 128 maps and 103, 100 and 90 with 512 maps. At the fixed update count, increasing the map count reduced total wins by 10 for local features and five for augmented features. Each model made fewer passes through the larger dataset.

Adding the continuation features converted 50 losses to wins and 33 wins to losses with 128 training maps. With 512 maps it converted 52 losses to wins and 30 wins to losses. On paired episodes with a pickup by both selectors, the median pickup advanced by 171 and 161 engine frames, respectively. The augmented selector consumed about 2.2–2.3 times as many simulated frames per decision. All 1,536 evaluation trajectories passed the replay checks.

### PPO over simulator-validated landings

Run `python -m rl.platform_ppo --out runs/platform_ppo_v1` using the three lookahead checkpoints trained by imitation on 128 maps. Each candidate list defines a categorical action space. Validation uses 12 large maps starting at seed 8,500,000. Before training, the frozen parents play these maps at greedy selection and sampling temperatures 0.25 and 0.6. We choose the highest temperature within four wins of the pooled greedy score over 36 episodes, falling back to the best sampled temperature if necessary.

PPO samples complete episodes from large training maps starting at seed 50,000. Each update collects 12 episodes and makes three passes over cached candidate matrices, with a batch size of 128 and a clip range of 0.2. The only task reward is one for completing the level. Monte Carlo returns discount by 0.9999 per engine frame, including the frames of the selected maneuver. The value network reads mean candidate features and provides an action-independent baseline. Actor and critic learning rates are 0.00005 and 0.001. Each run stops after the first full batch that reaches 30,000 maneuver selections. All three runs start at the same training-map seed and use their own parent weights.

The final comparison uses greedy selection for parent and fine-tuned models, the same 360-selection budget and the normal engine clock. It evaluates the calibration maps and 128 fresh large maps from seed 9,800,000. Evaluation replays the engine actions and records the pickup frame, simulated frames and outcome for each episode.

Frozen greedy selection won 24 of 36 calibration episodes. Temperatures 0.25 and 0.6 produced 22 and 25 wins respectively, selecting 0.6. PPO trained for 32,149, 32,073 and 30,144 maneuver selections across the three runs (302,025,782 candidate-simulation frames in total). Greedy validation improved from 24 to 29 wins over the same 36 model-map pairs.

On the 128 fresh maps, the parents won 98, 103 and 106 episodes, and their PPO descendants won 106, 107 and 108. The paired changes gained 10, 9 and 8 wins and lost 2, 5 and 6. Gem pickups rose from 317 to 327 across the 384 model-map pairs. Among maps with a pickup by both models, the within-seed median changes in pickup frames were 0, 0 and −2.5. The parents used 222,383,958 simulator frames in test evaluation and PPO used 220,324,570. All 840 greedy validation and test episodes replayed successfully. The three runs share evaluation maps and start from different imitation checkpoints.

### Scaling PPO over landings

Run `python -m rl.platform_ppo_stages --out runs/platform_ppo_stages_v1` after the landing PPO pilot. Each seed loads its pilot actor, starts new training levels immediately after the last pilot training seed and counts the pilot decisions toward its cumulative budget. The pilot exported actor weights only, so the critic and Adam states are initialized anew once at the start of the extension. Subsequent stages share the same optimizer and critic. All other rollout and update settings follow the pilot, including temperature 0.6. At the first completed 12-episode batch beyond 60k, 90k and 120k maneuver selections the run saves the actor, critic, optimizer, RNG state, next map seed and exact cumulative move count.

Before final evaluation, all three initializations of all four nominal budgets (30k pilot, 60k, 90k, 120k) play the same 32 fresh large validation maps starting at seed 8,600,000. The chosen budget maximizes total validation wins over the three initializations, breaking ties in favor of the cheaper budget. Frozen imitation, pilot and selected actors then play 128 fresh test maps starting at seed 9,900,000 with greedy selection and the standard 360-maneuver limit. Every evaluation trace is replayed in the engine with pickup timing, landing position and outcome checks.

The three runs reached 122,116, 121,222 and 122,259 cumulative selections. The extension added 271,231 selections and used 876,319,167 simulator frames to generate candidates. On the 96 validation model-map pairs, the 30k, 60k, 90k and 120k stages won 83, 85, 84 and 85 games respectively. The tie-break selected 60k, at exact checkpoints of 61,529, 61,730 and 60,511 decisions.

On the 128 fresh test maps, frozen imitation won 96, 109 and 106 games by seed. The pilot won 98, 104 and 108. The selected stage won 94, 96 and 108. The selected stage gained 10 wins and lost 22 in the paired comparison with the pilot. The total fell from 310 to 298 wins across 384 model-map pairs. Imitation won 311 on the same panel. All 1,536 validation and test traces passed the replay checks. The test panel measures the validation-selected stage, the pilot and frozen imitation.

### Extending the maneuver budget

Run `python -m rl.platform_move_budget --out runs/platform_move_budget_v1`. The experiment reruns the 73 frozen-imitation losses from the PPO scaling test with a 720-maneuver limit and the original per-level engine clock. All 73 reproduce their first 360 maneuvers, including the exact engine actions and every landing. The evaluator also replays each extended episode and verifies its outcome and landing positions.

The extension produced 14 new gem pickups and 12 wins, split 3, 2 and 7 across the three initializations. The recovered wins took 372–497 maneuvers, with a median of 421. They covered ten distinct maps, including two that every initialization had previously lost. Combining the extended losses with the original wins gives 323 of 384 wins on this retrospective panel, up from 311. The 61 remaining losses comprise 11 episodes that hit 720 maneuvers and 50 that exhaust the available candidates with one to eight engine frames left. Candidate generation excludes unfinished maneuvers that would time out.

Candidate generation used another 25,606,215 simulator frames across the 73 extensions, or about 2.13 million per additional win. This adds 11.2% to the original candidate-simulation cost over the whole panel.

### Directed route memory before pickup

Run `python -m rl.platform_route_memory --out runs/platform_route_memory_v1`. The comparison uses the three frozen lookahead imitation checkpoints from the 128-map training condition. Both agents start at the normal spawn, use 360 maneuvers and respect the level clock. Each plays one greedy episode per checkpoint on 96 fresh large maps starting at seed 10,000,000.

Before pickup, the assisted agent stores directed connections from observed simulator candidates at exact positions, including vertical velocity and grounded state. It groups visits into 32-pixel horizontal bins at each landing height. After 16 consecutive maneuvers without entering a new bin, it searches its known graph for a reachable unvisited bin. It ranks routes by simulated travel frames plus Manhattan distance from the endpoint to the gem and gives reachable pickups priority. It follows the route until reaching the endpoint or encountering an unavailable move. Every executed maneuver comes from the live candidates at the current state. After pickup, the imitation policy chooses the remaining maneuvers.

The evaluation logs the first selection that differs from greedy imitation, the number of planned routes, routing moves, reached frontiers and interruptions. It checks the shared action prefix through the first override and replays both complete action traces.

Imitation won 75, 78 and 75 of the 96 maps by initialization. With memory, those counts rose to 79, 79 and 75. Across the 288 paired episodes, memory gained 24 wins and lost 19, raising the win rate from 79.2% to 80.9%. A 95% percentile bootstrap interval for the paired change, resampling whole maps 10,000 times with seed 1, spans −2.8 to +6.3 percentage points. Gem pickups rose from 239 to 247.

Memory changed at least one selection in 147 episodes and executed an intermediate routing maneuver in 137. It found 578 routes and reached 573 endpoints with zero invalidated next moves. The median pickup-frame change was zero across all 223 shared pickups. Among the 82 shared pickups whose episodes had a changed selection, pickup advanced by a median of 147.5 frames. Total candidate-simulation frames rose from 168,418,693 to 171,354,799 (+1.7%). All 576 complete traces passed replay verification. The frozen imitation policy remains the reference for future comparisons.

### Global map and waypoint observations

Run `python -m rl.platform_global_map --out runs/platform_global_map_v1`. The waypoint teacher supplies one shared set of 9,467 labeled decisions on 128 large training maps (seeds 200–327), with 125 wins and 127 pickups. All three variants use the 15 local and continuation features, the same initial local logits for each initialization seed, and the same shuffled batches. Each trains for 900 Adam updates with a batch size of up to 128 and learning rate 0.003. The local model has 1,089 parameters, the map model has 5,129 and the guided model has 1,345. This comparison measures the effect of adding each observation with its associated model capacity.

- **Local** scores candidate features with the existing MLP.
- **Map** builds a 40 × 60 raster with separate channels for solid geometry, hazards, gem and door, and marks the current player position. A dilated CNN encodes the map once per decision. The scorer sees features sampled at each candidate landing, features sampled at the player and pooled map context. Its geometry covers the full level.
- **Guided** sees the offset to the next generator waypoint, the candidate's progress toward it and whether a waypoint is active. It advances through the teacher's waypoint sequence as the agent reaches each waypoint. This reference uses privileged route information on the way to the gem.

All nine models use the same simulator-validated maneuvers, standard spawn, engine clock and 360-maneuver limit. Each plays a greedy episode on 96 fresh large maps starting at seed 10,100,000. The evaluator replays every trace and records the exact pickup frame. The mean fraction of the clock until pickup charges the full clock to episodes without a pickup. The paired win comparison resamples whole maps 10,000 times with seed 1.

The local models won 76, 74 and 80 games by initialization (230 of 288). The map models won 85, 83 and 89 (257 of 288), gaining 38 wins and losing 11 in the paired comparison. The paired win rate rose by 9.4 percentage points, with a 95% bootstrap interval of +4.2 to +14.9 points. The guided models won 91, 91 and 92 games (274 of 288), gaining 51 wins and losing seven against local.

The local, map and guided models recorded 237, 265 and 281 pickups, respectively. Their mean fractions of the clock until pickup were 42.9%, 33.6% and 15.1%. On the 228 episodes where both local and map picked up the gem, the map model collected it 392 engine frames earlier at the median. The map variant reduced nonwinning episodes at the maneuver limit from 57 to 29 and candidate-simulation frames from 175,678,531 to 163,504,798. This frame count excludes neural inference. Accumulated rollout time, including inference and excluding replay verification, was 1,381 seconds for local and 1,294 for map during the parallel evaluation. All 864 traces passed replay verification.

### Zero-shot transfer of the frozen large-map selectors

Run `python -m rl.platform_global_transfer --out runs/platform_global_transfer_v1`. Before evaluation the runner copies all nine checkpoints from the global-map experiment into a read-only snapshot and records their SHA-256 digests, generator presets and seed range in `manifest.json`. It checks the digests again at completion.

Each checkpoint plays one greedy episode per map on 48 fresh maps in each of three presets, using seeds 10,200,000–10,200,047. Within a preset all models see identical levels. The normal level clock and 360-maneuver limit apply. The CNN processes the native raster of each world at the training resolution of 16 pixels per cell. The guided reference receives generator waypoints during the outward trip. The evaluator replays every trajectory and checks landing positions and outcomes.

Training used 120 × 80 tile maps at difficulty 0.5. The wide and tall presets change aspect ratio and reduce total area (90 × 20 and 30 × 60 tiles, respectively). The huge preset doubles each dimension to 240 × 160 tiles and increases difficulty to 0.7. The comparisons across presets therefore include changes in geometry and task demands.

Each cell gives wins / gem pickups across 144 episodes (48 maps × three training initializations).

| Preset | Local | Global map | Privileged guide |
| --- | ---: | ---: | ---: |
| Wide | 106 / 106 | 122 / 124 | 136 / 137 |
| Tall | 144 / 144 | 144 / 144 | 144 / 144 |
| Huge | 23 / 25 | 37 / 40 | 116 / 133 |

On wide, the global map gained 22 wins and lost six relative to local. The paired gain was 11.1 percentage points (95% map-bootstrap interval +2.8 to +20.8). On huge, it gained 18 and lost four, a 9.7-point gain (interval +2.8 to +18.1). All three initializations improved over local on huge. The guide's 116 wins on huge use the same maneuver limit as the autonomous policies.

All 107 global-map losses on huge reached 360 maneuvers. The median loss used 22.9% of the level clock, and 104 losses ended before gem pickup. On wide the 22 global-map losses used a median of 99.8% of the clock. Raising the maneuver limit on huge would test how many episodes the existing policy could finish with more decisions. All 1,296 evaluation traces passed replay checks, and all nine checkpoint hashes matched the frozen manifest at completion.

### Extending the frozen global-map policy on huge

Run `python -m rl.platform_huge_budget --out runs/platform_huge_budget_v1`. The runner replays the 107 frozen global-map losses on the original huge panel with a limit of 720 maneuvers and the original level clock. Each extension checks the exact action and landing prefix through maneuver 360 and replays its complete trace.

The extension recovered 18 wins, taking the original panel from 37 to 55 wins out of 144, and produced 25 new pickups. Recovered wins took 379–706 maneuvers, with a median of 564.5. The extra decisions used 83,170,868 candidate-simulation frames, about 4.62 million per recovered win. The other 89 losses reached the new cap.

### Learning to choose intermediate platforms

Run `python -m rl.platform_waypoint_learning --out runs/platform_waypoint_learning_v1`. The teacher labels the next ledge on 128 new training maps (seeds 1,000–1,127) and wins 121 episodes. Training includes 64 maps of 120 × 80 tiles and 64 of 180 × 120 tiles. Each size uses 32 maps at difficulty 0.5 and 32 at 0.7. A new training sample comes from each change of supporting ledge or teacher target. There are 7,728 samples with an available target and 125 changes where the candidate set omits the teacher target. Three MLP scorers train with 900 Adam updates each and batches of up to 128.

The learned selector builds a directed graph from the solid rectangles and the engine's precomputed jump table. Edges approximate reachability and can miss hazards and obstructions. Each candidate has relative coordinates, width, graph connectivity, graph distance to the gem's supporting ledge, and geometry patches sampled from the native 16-pixel raster and a fixed 20 × 30 pooled raster. The scorer commits to a target until it reaches the ledge, spends eight decisions without improving its best approach by eight pixels, or spends 20 decisions on the attempt. A failed edge goes on cooldown for 32 decisions, and the scorer penalizes revisits. The frozen guided controller receives the chosen target in the same format used by its teacher-guided reference. The learned selector derives its inputs from level geometry and uses generator route metadata during training for labels.

The evaluation compares the frozen global-map policy, the learned selector with the frozen guided controller, and the same guided controller supplied with generator waypoints. Each sees 24 unseen seeds (10,300,000–10,300,023) with three initializations on each of four panels. The panels cross the 120 × 80 and 240 × 160 map sizes with difficulties 0.5 and 0.7. Every episode has the standard level clock and a 360-maneuver cap. The same seeds across configurations identify matched generator inputs. Different configurations can produce different geometry for a seed.

Each cell gives wins / pickups across 72 episodes.

| Map size and difficulty | Global map | Learned selector | Privileged guide |
| --- | ---: | ---: | ---: |
| Large, 0.5 | 65 / 65 | 68 / 68 | 67 / 67 |
| Large, 0.7 | 63 / 63 | 65 / 65 | 70 / 70 |
| Huge, 0.5 | 10 / 17 | 19 / 28 | 42 / 69 |
| Huge, 0.7 | 26 / 31 | 31 / 38 | 59 / 66 |

On standard huge maps, the learned selector gained 12 wins and lost seven against the frozen map policy. The paired gain was 6.9 percentage points, with a 95% map-bootstrap interval from −9.7 to +23.6 points. In the 23 paired episodes where both collected the gem, the learned policy collected it a median of 1,982 frames earlier. The performance gap between large and huge appears at both difficulty settings. The two huge panels also differ in route geometry and in the fraction of pickups converted to wins, including for the privileged guide. All 864 evaluation traces passed replay verification.

In 33 paired standard huge episodes, the learned policy missed the gem and the guide collected it. To measure backtracking, we assigned each pre-pickup landing to its supporting rectangle by maximum horizontal overlap and collapsed consecutive landings on the same rectangle. The median fraction of visits to a previously visited ledge was 75.8% for the learned policy and 0.7% for the guide on those pairs. This retrospective diagnostic measures revisits on trajectories with different lengths.

### Explicit route planning and relative graph cost

Run `python -m rl.platform_waypoint_planning --out runs/platform_waypoint_planning_v2`. The four variants use the same three frozen guided maneuver controllers. During the outward trip, each controller receives a target platform from the original learner, a shortest-path planner, a learner with a relative-cost feature, or the generator guide. The return trip uses the controller's door objective.

The untrained planner uses Dijkstra distances on the existing directed graph of approximate jumps. It chooses the available successor with the lowest edge cost plus remaining route cost and replans from the current support after reaching a target or landing on an unexpected ledge. A failed attempt adds 128 units to that edge for the rest of the episode, with additive penalties for retries. The 32-decision cooldown and the existing stall and attempt limits also apply.

The relative-cost learner adds `tanh((source_cost - candidate_cost) / 128)` to the original inputs, using the unsaturated graph costs. It assigns −1 to an unreachable candidate when the source has a finite cost. It reuses the original 128 training levels, teacher choices, batch order, initialization seeds and 900 updates. Its new input starts with zero weights and the other weights start at the same values as in the original learner.

Each variant plays 96 episodes per preset (32 fresh maps at seeds 10,400,000–10,400,031 and three paired initializations), with the standard level clock and the 360-maneuver limit. The replay logs store gem pickup timing and track pre-pickup revisits by supporting rectangle, collapsing consecutive landings on the same ledge. For the autonomous waypoint selectors, they also record abandoned targets and repeated failures on the same directed edge.

Each cell gives wins / pickups across 96 episodes.

| Preset | Original learner | Shortest-path planner | Relative-cost learner | Privileged guide |
| --- | ---: | ---: | ---: | ---: |
| Large | 84 / 84 | 94 / 94 | 88 / 88 | 93 / 93 |
| Huge | 47 / 49 | 80 / 88 | 86 / 95 | 82 / 91 |

On huge, planning gained 36 wins and lost three against the original learner. The relative-cost learner gained 39 wins and lost zero, improving the rate by 40.6 percentage points (95% map-bootstrap interval +27.1 to +55.2). Its three initializations won 29, 28 and 29 of 32 maps, compared with 17, 13 and 17 for the original. The relative-cost learner missed the gem once. Nine of its ten losses occurred after pickup. The original learner missed the gem 47 times with a median revisit fraction of 79.1% on those episodes. Among pairs with a gem pickup by both policies, the median improvement against the original was 2,235 engine frames for planning and 964 for relative cost.

On huge, the planner and relative-cost learner abandoned 642 and 75 targets, respectively, and repeated 73 and three failures on the same directed edge. The planner also counts unexpected landings as abandoned targets and replans immediately. The relative-cost learner reduced candidate-simulation frames by 15.2% against the original. All 768 evaluation traces passed replay verification.

### Relative-cost transfer across all six presets

Run `python -m rl.platform_waypoint_transfer --out runs/platform_waypoint_transfer_v1`. The original and relative-cost waypoint selectors use their existing checkpoints and the same frozen maneuver controller for each initialization. The runner records the SHA-256 digests of all nine checkpoints before evaluation and checks them again at completion.

Each policy plays greedily on 48 fresh maps per preset (seeds 10,500,000–10,500,047), with three paired training initializations, the standard level clock and the 360-maneuver limit. The panel includes every preset from the generator. Difficulty varies with the preset. The evaluator checks the full action traces by replay and records wins, gem pickups, time to pickup, maneuver-cap losses and candidate-simulation frames. Paired confidence intervals resample whole maps.

Each cell gives wins / gem pickups across 144 episodes.

| Preset | Original selector | Relative-cost selector |
| --- | ---: | ---: |
| Tiny | 144 / 144 | 144 / 144 |
| Small | 143 / 143 | 143 / 144 |
| Wide | 130 / 131 | 129 / 131 |
| Tall | 144 / 144 | 144 / 144 |
| Large | 136 / 139 | 139 / 142 |
| Huge | 58 / 61 | 128 / 140 |

On huge, the relative-cost selector won 44, 43 and 41 of 48 maps by initialization. It gained 70 wins and lost zero against the original, an increase of 48.6 percentage points (95% map-bootstrap interval +36.1 to +61.8). Its 88.9% win rate on this panel is close to the 89.6% in the preceding 32-map panel. Twelve of its 16 losses occurred after pickup. All 16 reached the maneuver cap. Candidate-simulation frames on huge fell from 157,567,114 to 144,785,916. All 1,728 traces passed replay verification and all nine checkpoint digests matched at completion.

### Local-observation PPO with memory

This experiment trains two button policies from scratch on local tile observations and the player-state vector with gem and door offsets zeroed. Each policy chooses from six buttons repeated for four engine frames. Picking up the gem and returning it are scored separately. The recurrent policy adds a residual GRU above the shared compact visual encoder. Its state persists through an episode and is cleared at termination or truncation. PPO updates use contiguous 16-decision chunks. A timeout uses the outgoing episode's memory for the final value estimate.

Both policies use the same compact two-layer CNN and a 96-unit shared representation for this CPU comparison. Training allocates 24 environments to `tiny` and 24 to `small` throughout, using 192 procedural levels per size. Both use a 0.5 pickup bonus and discounted straight-line reward shaping during training. The reward can carry information about an off-screen objective. The policy's observations exclude those offsets, and the held-out comparison scores wins with the sparse task reward.

```sh
for seed in 1 2; do
  for variant in ff gru; do
    memory=
    if [ "$variant" = gru ]; then memory=--recurrent; fi
    python -m rl.ppo --preset small --mix-preset tiny --start-seed 11000 \
      --num-levels 192 --num-envs 48 --num-steps 64 --minibatches 12 --epochs 2 \
      --total-steps 1572864 --compact-encoder --no-goal-vector \
      --gem-reward 0.5 --distance-shaping 1 --discounted-shaping \
      --device cpu --threads 2 --eval-episodes 24 --eval-envs 24 --log-every 20 \
      --runs-dir runs/atari_local_v1 --seed "$seed" --name "${variant}_s${seed}" $memory
  done
done
python -m rl.atari_compare --runs runs/atari_local_v1
```

Each checkpoint plays one greedy and one sampled episode on the same 32 fresh maps per size (`tiny`, `small` and zero-shot `large`, seeds 10,600,000–10,600,031). The hybrid reference plays these same maps greedily with its three frozen initializations, full geometry, lookahead and its usual 360-maneuver cap. Both interfaces use the standard level clock. The hybrid and button policies have different observation and action interfaces, so their scores describe performance under each interface. Every trace is verified by replay.

All four PPO runs completed 1,572,864 decisions per initialization. Each cell gives wins / pickups.

| Preset | Feedforward greedy (64) | Feedforward sampled (64) | GRU greedy (64) | GRU sampled (64) | Hybrid greedy (96) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | 2 / 4 | 7 / 10 | 0 / 0 | 0 / 0 | 96 / 96 |
| Small | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 94 / 94 |
| Large | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 87 / 93 |

The sampled feedforward wins on tiny split 5 and 2 across the two initializations. Adding memory yielded zero held-out pickups at this budget. The feedforward results on small and large also stopped at exploration before pickup, leaving the return leg untested there. All 1,056 evaluation traces passed replay verification.

### Curiosity from the normal spawn on large maps

This pilot compares sparse PPO with PPO plus random network distillation (RND). Each policy starts fresh and trains on 192 `large` maps (seeds 12,000–12,191). Every episode uses the normal spawn. The input is the egocentric tile crop and player-state vector with goal offsets zeroed. Its six buttons each run for four engine frames. The task reward is +1 for delivering the gem. Both conditions use the compact feedforward encoder from the previous experiment.

RND trains a predictor to match a frozen random network on tile observations. The squared error after each action supplies the curiosity reward, using the last view of the outgoing episode on terminal steps. Discounted reward statistics scale the bonus. The intrinsic and task rewards have separate value heads. Intrinsic returns continue across resets with a discount of 0.99. PPO combines the task advantage and 0.25 times the intrinsic advantage before normalizing the batch. Evaluation uses the actor and the game reward.

```sh
for seed in 1 2; do
  for variant in ppo rnd; do
    coef=0
    if [ "$variant" = rnd ]; then coef=0.25; fi
    python -m rl.ppo --preset large --start-seed 12000 --num-levels 192 \
      --num-envs 48 --num-steps 64 --minibatches 12 --epochs 2 \
      --total-steps 1572864 --compact-encoder --no-goal-vector --gem-reward 0 \
      --device cpu --threads 2 --eval-episodes 16 --eval-envs 16 --log-every 20 \
      --ckpt-every 128 --runs-dir runs/atari_rnd_v1 \
      --seed "$seed" --name "${variant}_s${seed}" --rnd-coef "$coef"
  done
done
python -m rl.atari_rnd_eval --runs runs/atari_rnd_v1
```

The evaluator plays each policy both greedily and with sampled actions on the same 48 fresh large maps (seeds 10,700,000–10,700,047). It verifies the complete traces and counts pickups, wins and distinct 32-pixel world cells visited. The coverage metric is computed from the replay and is available for analysis. The policy receives its local observations during play.

Each run completed 1,572,864 training decisions. Sparse PPO collected one gem per initialization, at decisions 465,207 and 258,566. PPO+RND collected zero gems in the first initialization and two in the second, with its first at decision 87,158. All four runs ended with zero training victories. Across the 384 held-out episodes, every policy recorded zero pickups and wins. All traces passed replay verification and the checkpoint digests matched before and after evaluation.

With sampled actions, the median number of distinct cells visited was 19.5 for PPO and 21 for PPO+RND across both initializations. Median episode length rose from 3,599.5 to 12,400 engine frames. Greedy coverage was 9.5 and 10 cells, respectively. This pilot measures one RND configuration. It yielded occasional training discoveries and zero held-out discoveries, so it leaves the return leg untested.

### Place novelty with path integration

`rl/places.py` wraps `GemEnv` with signals the agent could compute from its own observations, without the gem and door offsets. Tiles are exact symbols, so matching consecutive crops would recover the player's displacement (visual odometry); the wrapper reads it from the engine instead.

* `--odometry` appends the displacement from the spawn point, in screens, to `vec`.
* `--place-coef C` pays `C` the first time an episode enters each 32-pixel world region (`--place-cell`). Unlike RND on the crop, two places that look alike are never confused, and revisits pay nothing.
* `--breadcrumbs` adds a sixth grid channel marking the regions visited this episode, so a feedforward policy can tell explored from unexplored ground.
* `--lifelong-cap K` multiplies that bonus, NGU-style, by `clip(sqrt(mean / (count + 1)), 1, K)`. Here `count` is how often the same *displacement from the spawn* was reached over the whole run. Displacements every episode reaches pay the base bonus, and rare ones pay up to `K` times more. The rule never mentions height.
* `--height-coef H` instead pays `H` for every new 32-pixel band above the episode's highest point. It encodes the generator's prior that gems sit above the spawn.
* `--explore-map` adds two coarse channels (64-pixel cells, about eight screens each way): cells visited this episode and cells outside the world. `--landmarks` adds two more at the same scale, marking where the door and the gem have been seen this episode. The gem's mark is cleared once it is held. Only what the agent has observed is kept, as the frontier oracle remembers a door it has seen. On v1 maps the door always sits next to the spawn, so odometry alone finds it again; on v2 maps with the door on the route, huge-trained models get the gem and then time out.

The diagnosis that motivated it: on `small` and `large` the gem always lies above the spawn (median 1.35 and 2.5 screens), and the door at spawn height. Uniform and action-repeating random policies climb a median of about 0.44 screens and picked up 0 of 48 gems on either preset. The bottleneck is discovering the reward against gravity, not the return leg.

Every run uses the default encoder, 32 environments × 128 steps, unbounded training seeds, `--no-goal-vector`, `--gem-reward 0.5` and no distance shaping, with one seed unless noted. Evaluation plays 200 held-out maps (seeds from 1,000,000) with sampled and with greedy actions; cells give wins.

```sh
common="--preset large --num-levels 0 --no-goal-vector --gem-reward 0.5 --odometry \
  --place-coef 0.02 --breadcrumbs --log-every 25 --eval-every 200"
python -m rl.ppo $common --total-steps 20000000 --name crumbs_s1
python -m rl.ppo $common --total-steps 20000000 --height-coef 0.05 --name height_s1
python -m rl.ppo $common --total-steps 20000000 --lifelong-cap 5 --name lifelong_s1
python -m rl.ppo $common --total-steps 40000000 --lifelong-cap 5 --seed 2 --name lifelong_s2
```

| Preset | Setting | Decisions | Sampled | Greedy |
| --- | --- | ---: | ---: | ---: |
| Small | sparse PPO, no odometry | 10M | 0 | 0 |
| Small | odometry + place novelty | 10M | 179 | 162 |
| Small | + breadcrumbs | 10M | 183 | 169 |
| Large | odometry + place novelty + breadcrumbs | 20M | 11 | 9 |
| Large | + altitude records | 20M | 20 | 13 |
| Large | + lifelong rarity, seed 1 | 20M | 51 | 32 |
| Large | + lifelong rarity, seed 2 | 40M | 104 | 77 |
| Large | + lifelong rarity, seed 3 | 40M | 110 | 85 |
| Large | + lifelong rarity, seed 1 continued (`--init-from`) | 20M + 40M | 123 | 114 |

The median climb on `large` rose from 2.24 screens (episodic novelty) to 3.49 with lifelong rarity at 20M decisions and 3.6 at 40M, above the gem's median height. Pickups almost always became wins: the continued seed-1 model collected 126 gems and won 123 games. The three lifelong seeds agree within 10 percentage points. Lifelong rarity beat the explicit altitude bonus even though only the latter knows which way to go.

### Imitating the frontier oracle

`rl/oracle_explorer.py` is a planning oracle that sees what the agent sees with `--coarse-view`. The gem and the door become known once they enter a window it has been in. It plans Dijkstra routes in engine frames over moves validated in the simulator. In fair mode each move is made of whole 4-frame decisions and may only cross tiles already seen. With the normal clock it won 200/200 held-out huge maps, 181/200 v2 huge maps and 9/9 hand-made levels, using about a tenth of the time limit.

`rl/oracle_data.py` records the oracle playing through `GemEnv`. Each decision is saved with the exact observation of a given run configuration. `rl/oracle_bc.py` trains the actor on those decisions with cross-entropy. `rl/oracle_dagger.py` lets the student play: with probability `--beta` a decision is the oracle's. The oracle labels every state the student reaches, planning from the real state with the map seen along the student's trajectory. Its plan is kept while the executed decisions match it and the next move still lands where planned. `rl/oracle_bc.py --data DIR:K` repeats a folder `K` times and keeps DAgger episodes of every outcome.

Behaviour cloning on 1,200 oracle episodes (1.44 M decisions) matched the oracle's button on 91 % of held-out decisions. It still won 1/200 huge maps, and the first DAgger round won 0/200. The students die after a median of about 200 decisions, mostly by walking into hazards or falling. The oracle jumps at the last possible decision, because its routes are frame-optimal, and the student often presses that rare jump one decision late.


### Expert iteration from the PPO GRU

`rl/expert_iteration.py` runs DAgger from a recurrent PPO agent instead of from behaviour cloning. The student plays fresh maps, the fair frontier planner labels every state it reaches, and the student is retrained on all labels so far. Recurrent training uses stored GRU states: chunks of 48 decisions start from the stored state and unroll 16 decisions without loss. Two losses were compared. `full` is cross-entropy on the planner's button. `direction` imitates only the horizontal direction and keeps the jump, given the direction, close to the starting GRU with a KL term. `evaluate` plays the network alone, or the planner alone with `--model planner`.

From `gru_win6_ks_s4` (86/256 v2_huge and 106/128 huge maps on the development panel), one round on 300 maps (906 k labelled decisions, 33 % agreement with the student) collapsed both arms: `direction` won 3/256 and 0/128, `full` 0/256 and 0/128, dying after a median of 1,100–1,500 frames. Unrolled from an empty memory, the trained networks behave as they do in training chunks, so this is not a recurrence artefact. The planner's labels change direction less often than the student does, but the planner jumps on 15 % of decisions against the student's 32 %: the imitator jumps too rarely and too late, the failure seen with behaviour cloning.

### Starts from planner demonstrations

`rl/demo_start.py collect` records the decisions with which the fair planner wins maps through `GemEnv`. `rl.ppo --demo-starts DIR --demo-start-prob P` wraps the training environments (not the evaluation ones) in `DemoStart`: with probability `P` a reset replays a uniformly chosen prefix of a winning demonstration through the full wrapper stack, so the explored map, breadcrumbs, landmarks and odometry match what the agent would have seen; only the GRU memory starts empty. Prefix rewards are dropped and the episode continues on the map's clock. The policy is trained only by PPO on its own reward.

Run `runs/ppo_demo_20261201`: two arms fine-tuned from `gru_win6_ks_s4` with the landmark channels added, for 20M steps on 12,000 cached `v2_huge` levels. One arm uses demonstration starts (`--demo-start-prob 0.5`, 865 winning demonstrations from 1,000 maps); the other is a matched control (`0.0`). Both play as the network alone, sampling actions from the policy with a fixed per-map seed, on the development and final panels pooled. These are 512 `v2_huge` maps and 256 `huge` maps; differences are paired against the GRU baseline.

| Maps | GRU | Demo starts | Control |
|---|---|---|---|
| `v2_huge`, all | 28.9 % | 32.4 % (+3.5, CI −0.8…+7.8) | 33.2 % (+4.3, CI +0.2…+8.4) |
| `v2_huge` floor/route (109) | 0.9 % | 14.7 % | 13.8 % |
| `v2_huge` floor/spawn (265) | 54.3 % | 54.3 % | 55.8 % |
| `v2_huge` ledge (138) | 2.2 % | 4.3 % | 5.1 % |
| `huge` (retention) | 77.3 % | 74.6 % (−2.7) | 68.8 % (−8.6, CI −15.4…−1.8) |

The landmark channels are what helps: on floor/route maps the gem is far from the spawn, and the network goes from almost never winning to about 14 %. Demonstration starts add nothing on `v2_huge` (demo − control −0.8, CI −5.0…+3.4). They do seem to protect the old `huge` maps (+5.9 over control, not significant). Ledge layouts stay below 6 %, and the planner wins about half of them. Hazards end about 43 % of `v2_huge` episodes. Evaluation win rates on 32 maps stayed between 0.3 and 0.45 for the whole run.

### Prioritised level replay

`rl.ppo --plr` chooses the training maps with prioritised level replay (`rl/plr.py`; Jiang et al., 2021, with the Robust PLR score). The pool is a finite level set, normally the cached one. Each level's score is the positive value loss of its last episode: the mean over its decisions of `max(GAE, 0)`, accumulated across rollouts until the episode ends.

The parent process turns the scores into one distribution over the whole set:
* with probability `--plr-replay-prob` (0.5) it replays a level already played, by score rank (temperature `--plr-beta`, 0.3) mixed with staleness (weight `--plr-rho`, 0.3);
* otherwise it plays a new level, chosen uniformly.

Until `--plr-warmup` levels (200) have been scored, only new levels are drawn. The distribution is pushed to every environment once per update (`GemEnv.set_level_weights`, which forwards it to `ReplayLevels`). Every episode trains PPO as usual. Finished episodes are logged to `plr_episodes.jsonl` (seed, score, outcome), and the replay state is saved in checkpoints.

`--mix-envs K` gives `K` of the training environments to `--mix-preset` (half by default); those keep uniform sampling. Environment workers never mix the two presets (`rl.vec.split`): generator v1 and v2 refs have different structures and cannot share one `SyncVectorEnv`.

Run `runs/ppo_plr_20261201`: PLR against uniform sampling, both continuing from `lm_control` for 20M steps. In both arms, 24 of 32 environments play the 12,000 cached `v2_huge` levels and 8 play `huge`, so the agent keeps practising the old maps.

Results for the network alone on the pooled development and final panels, paired on the same maps:

| Maps | GRU | `lm_control` | PLR | Uniform |
|---|---|---|---|---|
| `v2_huge`, all (512) | 28.9 % | 33.2 % | 35.4 % | 35.4 % |
| floor/route (109) | 0.9 % | 13.8 % | 21.1 % | 15.6 % |
| floor/spawn (265) | 54.3 % | 55.8 % | 56.6 % | 57.7 % |
| ledge/route (53) | 0.0 % | 3.8 % | 7.5 % | 9.4 % |
| ledge/spawn (85) | 3.5 % | 5.9 % | 4.7 % | 7.1 % |
| `huge` (256) | 77.3 % | 68.8 % | 71.9 % | 74.6 % |

* **PLR ties uniform sampling** on `v2_huge`: 0.0 points, CI −4.4…+4.4. No layout difference is significant; on floor/route PLR is ahead by +5.5 (CI −3.2…+14.3).
* **Both arms gain about 2 points over `lm_control`** (not significant). Together with landmarks, that is +6.4 over the GRU (CI +2.5…+10.4).
* **The 8 `huge` environments win back most of what `lm_control` forgot** on the old maps.

`plr_episodes.jsonl` shows why PLR did not help. Over 4,212 episodes on 2,200 levels:
* half of the episodes were replays, and one level was played 43 times;
* won episodes score twice as high as lost ones (0.124 against 0.061), so the positive value loss mostly rewards levels the agent already sometimes wins;
* replays went to floor/spawn and ledge/route, and floor/route was under-replayed (10 % of replays against 20 % of new levels);
* win rates on replayed levels rose (floor/spawn 65 %, ledge/route 38 %), but this did not carry over to held-out maps.

Choosing which maps to train on does not move the plateau. Hazards still end about 40 % of `v2_huge` episodes, and ledge layouts stay below 10 %.

### Why the network dies

`rl/death_analysis.py` replays panel episodes exactly as `rl.expert_iteration evaluate` played them (same per-map action seed). At each death it rewinds the simulator one decision at a time to the point of no return: the last decision from which some action sequence still survives one second (15 decisions). The action taken there is the fatal mistake.

Run `runs/death_analysis_20261201`: the uniform-sampling model from `ppo_plr_20261201`, on 512 `v2_huge` panel maps.

* **Outcomes:** 35 % won; 35 % died before the gem and 17 % after it; 12 % timed out. On ledge layouts, more than half of the episodes end in a hazard death.
* **Where the mistake happens:** a fatal mistake was found for all 267 deaths. 94 % happened in the air while falling, a median of 3 decisions (12 frames) before death. The mistakes are in landing control, not in route choice.
* **Kinds of mistake:**
  * 37 % overshot: drifted on when only stopping or reversing was safe;
  * 33 % stopped: chose no horizontal input when any horizontal move was safe;
  * 19 % steered towards the wrong side;
  * 10 % had the right direction, but the action was still fatal.
* **Sampling noise:** a quarter of the fatal actions had probability below 0.1, and half below 0.3. The network's most likely action was safe in 46 % of the deaths, and in 86 % of the "stopped" ones.

Playing with less randomness does not help, because the same randomness is how the network gets out of loops:

| Temperature | `v2_huge` won | Deaths | Timeouts | `huge` won |
|---|---|---|---|---|
| 1 (as trained) | 35.4 % | 267 | 64 | 74.6 % |
| 0.5 | 31.4 % | 229 | 122 | 69.1 % |
| 0 (greedy) | 29.5 % | 140 | 221 | 63.7 % |

The policy has a single level of randomness everywhere. It would need to be precise in the air near hazards and stochastic when exploring. Training gives it little reason to learn this: the death penalty is 0, and a fatal landing costs only the lost future reward, three decisions after the mistake.

### Fatal-action labels from the simulator

`rl/safety.py` labels, during training only, which actions are certainly fatal: after them, no action sequence survives the next `--safety-horizon` decisions (6). The search runs only when a hazard, the stretch an enemy can patrol in the same time, or a drop out of the world is within reach of the horizon. The search starts from the current step, so enemies and lifts are where they will really be. On levels won by the gem alone, the search treats the gem as not yet held; otherwise every step would count as a win and nothing would be labelled.

`rl.ppo --safety-coef C` adds `-C·log(1 − P(fatal actions))` on the labelled decisions. This moves probability off those actions and leaves the policy's randomness unchanged everywhere else. About 1–3 % of decisions are labelled, and the policy already gives their fatal actions almost no probability on average. The mistakes found by `rl.death_analysis` are the rare exceptions, and the loss acts on exactly those. The search halves training throughput. `--safety-steps N` anneals the weight linearly to 0 over the first `N` environment steps. Once the weight reaches 0 the environments stop searching (`SafetyLabels.set_labelling(False)`), so the rest of the run trains at full speed.

Run `runs/ppo_safety_20261201`: two arms with the configuration of `ppo_plr_20261201/uniform`, which is their matched control. One adds `--safety-coef 0.5`; the other adds `--death-penalty 2`.

Both arms were evaluated on the development and final panels, pooled: 512 `v2_huge` maps and 256 `huge` maps, with sampled actions.

| Agent | `v2_huge` won | Deaths | Timeouts | Gem | `huge` won | Deaths | Timeouts |
|---|---|---|---|---|---|---|---|
| GRU | 28.9 % | 243 | 121 | 49.2 % | 77.3 % | 40 | 18 |
| lm_control | 33.2 % | 257 | 85 | 58.4 % | 68.8 % | 66 | 14 |
| uniform (control) | 35.4 % | 267 | 64 | 58.2 % | 74.6 % | 58 | 7 |
| safety labels | 35.2 % | 67 | 265 | 59.2 % | 69.9 % | 3 | 74 |
| death penalty | 34.4 % | 126 | 210 | 60.7 % | 73.8 % | 12 | 55 |

Paired against the control, map by map: on `v2_huge`, safety −0.2 pp [−4.4, +4.0] (+59/−60) and penalty −1.0 pp [−5.0, +3.1]. On `huge`, safety −4.7 pp [−11.8, +2.4] and penalty −0.8 pp [−7.5, +5.9]. Neither changes the win rate.

The labels do what they were built for: deaths fall to a quarter (267 → 67), and on `huge` to almost none. They are not where the wins are lost. Of the 212 control deaths that the safety arm avoided, 165 became timeouts and 47 became wins; meanwhile 53 control wins became timeouts. The same trade appeared when lowering the sampling temperature: deaths turn into timeouts, the win rate stays.

So the control's deaths were mostly a symptom (see *Why the network runs out of time* below). An agent that does not know the way keeps moving and eventually takes a fatal jump. The safety arm's 265 `v2_huge` timeouts split into 168 without the gem (it never found it) and 97 with it (it never got back). Winning more needs better navigation (finding the gem and the way back), not survival. The penalty arm sits between the two on every count.

### Why the network runs out of time

`rl/timeout_analysis.py` replays every panel timeout exactly as `rl.expert_iteration evaluate` played it (same per-map action RNG) and measures it:

* whether the gem, and after it the door, came into view (the coarse window);
* exploration in 64 px cells: how many, when the last new one was found, how many distinct ones the last quarter of the episode visited (≤ 6: *stuck* in a loop; more: *wandering*);
* whether, from the final state, the next goal is still reachable. This is a breadth-first search over frame-skipped decision moves with full map knowledge. *Trapped* means every reachable landing was expanded without reaching the goal: the player went somewhere it cannot come back from.

As a check of the search, on 10 trapped maps it found the full route spawn → gem → door from the spawn every time.

```
python -m rl.timeout_analysis run --model RUN --eval RUN_EVAL_DIR \
    --panel v2_huge:70000000:256 v2_huge:72000000:256 --workers 12 --out DIR
python -m rl.timeout_analysis summary DIR
```

Timeouts on `v2_huge` (512 maps, dev and final panels), in `runs/timeout_analysis_20261201`:

| Arm | Timeouts | Trapped | Stuck, goal reachable | Wandering, goal reachable |
|---|---|---|---|---|
| uniform (control) | 64 | 17 (27 %) | 34 (53 %) | 13 (20 %) |
| safety labels | 265 | 79 (30 %) | 129 (49 %) | 57 (22 %) |
| death penalty | 210 | 65 (31 %) | 120 (57 %) | 25 (12 %) |

On `huge` nobody gets trapped: the 74 safety and 55 penalty timeouts are all loops or wandering before the gem.

What the safety arm's 265 `v2_huge` timeouts look like:

* **Trapped (79).** 32 before the gem and 47 after it, almost half of the 97 timeouts with the gem. The labels prevent deaths within 6 decisions, not drops into dead ends. For the goal, a one-way drop is as final as a spike.
* **Looping with the goal reachable (129).** The commonest case. Before the gem, the agent stops finding new cells at a median of 32 % of the episode, having visited a quarter of the map. It then repeats a few cells until the clock runs out.
* **The gem is usually seen and high.** In 68 % of the not-trapped timeouts before the gem, the gem came into view, at a median of 4 % of the episode. It sits a median 728 px above the spawn, and in 73 of 168 above the highest point the agent ever reached. The network sees where to go and does not find the climb.
* **After the gem**, the door was seen in about half the cases; the closest approach is a median 412 px.

Wins take a median 8 % of the time budget (90th percentile 15 %), and 1 win in 180 came after half the budget. A map not won in the first fifth is practically lost. In the safety arm, 87 % of the `v2_huge` frames played on the panel are in timeouts.

What this points to:

1. The missing skill is getting to a goal already seen, usually up a climb, not survival.
2. Irreversible drops cause a third of the timeouts and are invisible to a 6-decision fatal-action label. A per-level map of the landings from which the goal is still reachable (one search per level, simulator in training only) would let the same auxiliary loss cover them.
3. Training spends most of its samples on loops. A training-only time cap, with the panel budget unchanged, would trade looping frames for fresh episodes.

### Where the trapped timeouts are

Every trapped timeout (all but one of 161 across the three arms) is on a ledge-start map. The generator keeps the critical path reversible, but in ledge layouts the floor of the world is not on the route, and the lowest ledges over it are higher than a jump (about 40 px, five tiles). A player who drops to the floor stays alive, cannot climb back, and runs out the clock. The episode is lost as surely as by a death, and the game does not say so.

The reachability search behind "trapped" (`rl.timeout_analysis._reachable`) deduplicates landings per tile by default. That can miss a route, because two landings on one tile can differ in which jumps they allow, so it can count a reachable goal as trapped. The floor-trap count does not depend on it: searched again per pixel (`unit=1`), the gem is still out of reach from the floor on the same 104 of 138 ledge-start maps.

### The floor fix

`GenConfigV2(floor_return=True)` (and the same field on `VariedSpace`) adds a stage after the critical path on ledge-start maps. It grows a chain of reversible ledges down from a path ledge until one sits within a jump of the floor, and keeps the take-off strip beside it clear of pits and spikes. The knob is off by default and left out of the config dict when off, so every existing level, cache and panel keeps its identity.

On the 138 ledge-start maps of the panels, a player put on the floor at a random safe column can reach the gem on 34 plain maps and on all 138 with the fix (breadth-first search over decision moves). Every one of those maps keeps the plain draw and attempt; one to three return ledges are enough on 121 of them, and the longest chain has 16.

### Evaluation ladder

`rl/ladder.py` measures what each difficulty of `v2_huge` costs the current network, without training. A rung is the same panel of seeds with one knob of each seed's drawn generator config changed (`VariedSpace.variant`); size, difficulty, the other knobs and the stage substreams stay as drawn, so every rung is paired map by map with the plain level. A no-op override reproduces the plain level exactly. Rungs are presets named `v2_huge.<rung>` (and `v2_large.<rung>`, see below) and work wherever panel evaluation takes a preset. `rl.expert_iteration evaluate --respawn` changes the rule instead of the map: a death puts the player back, alive and keeping the gem, on the last grounded state at least 15 decisions (1 s) earlier, and the clock keeps running. `--respawn room` puts it at the entry of its room instead (room-chain levels only), and `--clock K` scales every level's step limit. The rule is always the evaluation's: a run trained with `--room-respawn` is evaluated without respawn unless `--respawn room` is given. Without these flags, evaluation is bit-identical to the earlier panel rows.

The uniform control (`ppo_plr_20261201/uniform`) on the 512 `v2_huge` maps of the development and final panels, `runs/ladder_20261201` (pairs against the plain maps; maps the changed config could not lay out are left out):

| Rung | Won | Δ paired | Gem | Deaths | Timeouts |
|---|---|---|---|---|---|
| plain `v2_huge` | 35.4 % | | 58.2 % | 267 | 64 |
| no branches (`branches=0`) | 35.2 % | −0.2 [−3.9, +3.5] | 59.0 % | 253 | 79 |
| no thick ledges (`thick=0`) | 34.8 % | −0.6 [−4.1, +2.9] | 60.4 % | 269 | 65 |
| floor start (`start=floor`) | 43.4 % | +8.0 [+5.1, +10.9] | 60.4 % | 235 | 55 |
| door at spawn (`door=spawn`) | 44.7 % | +9.4 [+6.5, +12.2] | 60.2 % | 228 | 55 |
| no hazards (`hazards=0`) | 41.4 % | +6.1 [+2.1, +10.0] | 68.0 % | 0 | 300 |
| low difficulty (`difficulty=0.3`, 496 maps) | 28.8 % | −7.1 [−11.8, −2.3] | 51.6 % | 281 | 72 |
| all easy (no branches, floor start, door at spawn, no hazards, no thick) | 73.8 % | +38.5 [+33.4, +43.5] | 73.8 % | 0 | 134 |
| plain + respawn | 41.8 % | +6.4 [+4.3, +8.6] | 66.2 % | – | 298 |
| floor return (`floor_return=True`) | 35.9 % | +0.6 [−0.6, +1.7] | 59.8 % | 260 | 68 |

By layout of the plain map (won):

| Layout | Plain | Floor start | Door at spawn | No hazards | All easy |
|---|---|---|---|---|---|
| floor/spawn (265) | 58 % | 58 % | 58 % | 69 % | 74 % |
| floor/route (109) | 16 % | 16 % | 61 % | 16 % | 76 % |
| ledge/spawn (85) | 7 % | 56 % | 7 % | 7 % | 78 % |
| ledge/route (53) | 9 % | 8 % | 6 % | 11 % | 62 % |

What the ladder says:

* **The layout knobs are the cost, and each one acts only on its own maps.** A ledge start takes ledge/spawn from 56 % to 7 %, mostly through the floor trap above. A door on the route takes floor/route from 61 % to 16 %: the network finds the gem but not a door it has not been led past. Ledge/route maps need both removed (62 % with everything easy).
* **Branches and thick ledges cost nothing.** Dead-end branches, meant to make wrong ways look like routes, do not change the win rate.
* **Lower difficulty is harder for this network.** At `difficulty=0.3`, 7 points fewer maps are won. Difficulty also sets gem distance and the number of distractor ledges, so this rung is not just "easier jumps". It needs a look before reading more into it.
* **Hazards cost about 6 points.** Without them nobody dies, but most of what died now times out (300 timeouts).
* **Respawn is worth 6 points on `v2_huge` and 1 on `huge`, almost all from the first two extra lives.** Wins with N lives: 1: 35.4 %, 2: 38.9 %, 3: 39.8 %, 5: 40.8 %, unlimited: 41.8 %. Of the 267 deaths, 33 become wins and 234 timeouts. As with the fatal-action labels, a death is usually a symptom of being lost.
* **Fixing the floor trap is right but worth little to this network.** With `floor_return` (see above), the floor of every ledge-start map leads back up; the draw and the layout attempt stay those of the plain map. Ledge/spawn goes from 7 % to 9 %, ledge/route from 9 % to 11 %. On the 138 ledge maps, 104 plain episodes end in a death and 23 in a timeout; with the fix, 97 and 27. Half of those deaths come after the gem, on the way back up to a door on the start ledge. A ledge start is expensive because of the climb back with the gem and the hazards on the way, not because of the floor.
* **Exploration remains on the easiest maps.** With everything easy the network wins 74 %, the level of `huge` (75 %). All 134 losses are timeouts before the gem; once the gem is taken, every map is won. That is the next floor: finding a gem on a big map with nothing in the way.

The ladder is also on the Research page (panels *Escalera*). There, maps that could not be laid out count as losses, which lowers the low-difficulty rung slightly.

### Training on the base rung

The preset `v2_huge_easy` (`pcg/__init__.py`) is the all-easy rung as a training distribution: `v2_huge` with no branches, hazards or thick ledges, floor start and the door at the spawn. `rl.ppo --mix-level-cache` serves the `--mix-preset` levels from a cache, like `--level-cache` does for the main preset.

Run `runs/ppo_easy_20261201`: two arms continue from `ppo_plr_20261201/uniform` with its flags and seed for 20M steps (about 2.5 h). In both, 24 of 32 environments play 12,000 cached `v2_huge_easy` levels. The other 8 play `huge` (arm `easy`, as in the control) or the cached `v2_huge` levels (arm `easy_hardmix`). Paired against the control on the development and final panels:

| Maps | Control | `easy` | Δ | `easy_hardmix` | Δ |
|---|---|---|---|---|---|
| all easy (512) | 73.8 % | 74.8 % | +1.0 [−3.6, +5.6] | 71.1 % | −2.7 [−7.4, +1.9] |
| `v2_huge` (512) | 35.4 % | 30.1 % | −5.3 [−9.7, −0.8] | 24.4 % | −10.9 [−15.1, −6.8] |
| `huge` (256) | 74.6 % | 71.1 % | −3.5 [−10.0, +2.9] | 71.9 % | −2.7 [−9.8, +4.3] |

* **Training on easy maps does not raise the easy maps.** The training win rate on them climbs to about 0.70 and stays there, the level the control already had. More of the same distribution is not what is missing.
* **It costs the hard maps.** On `v2_huge`, floor/route falls from 16 % to 3 %: with the door always at the spawn, the network unlearns looking for a door elsewhere.
* **Keeping `v2_huge` in the mix did worse, not better.** It is one seed, and its training dipped in the middle (training win rate 0.39 at 8M steps); read it as noise or instability, not as a result.

Why the easy maps stall (`rl.timeout_analysis` on arm `easy`, `runs/timeout_analysis_20261201/easy_all_easy`): of the 129 timeouts, 128 are before the gem, and the gem is reachable from the final state in all of them. In 106 (83 %) the gem was on screen in the coarse view, first seen at a median 4 % of the episode, and the closest approach was a median 185 px. Gems are high: a median 824 px above the spawn in the losses against 648 px in the wins. The win rate falls from 83 % for gems less than 200 px above the spawn to 66 % for gems more than 1000 px above. Route length in ledges does not matter, at 73 to 77 % in every quartile. The network sees the gem early and then fails to find the way up through the rooms (a median 36 rooms on the path). On this rung that is the remaining gap to the planner, which wins every map.

### The ladder on `v2_large`

The same rungs on `v2_large` (120×80 tiles, 960×640 px, a quarter of the area of `v2_huge`), with the same panel seeds. Neither network has trained on this size. The coarse view (992×672 px around the player) covers most of the map, so this tests size and visibility together. The uniform control, `runs/ladder_20261201/eval/uniform_large`, is paired against the plain `v2_large` maps:

| Rung | `v2_large` | Δ paired | Gem | Deaths | Timeouts | `v2_huge` (same rung) |
|---|---|---|---|---|---|---|
| plain | 47.7 % | | 74.8 % | 158 | 110 | 35.4 % |
| floor start | 58.2 % | +10.5 [+6.9, +14.2] | 76.0 % | 120 | 94 | 43.4 % |
| door at spawn | 55.3 % | +7.6 [+4.2, +11.0] | 76.0 % | 142 | 87 | 44.7 % |
| no hazards | 52.1 % | +4.5 [+0.8, +8.2] | 79.3 % | 0 | 245 | 41.4 % |
| all easy | 85.2 % | +37.5 [+32.6, +42.4] | 85.5 % | 0 | 76 | 73.8 % |

All easy by layout of the plain map: floor/spawn 73 → 85 %, floor/route 25 → 82 %, ledge/spawn 16 → 85 %, ledge/route 32 → 93 %. The arm trained on `v2_huge_easy` (`eval/easy_large`) wins 87.9 % of the all-easy `v2_large` maps (+2.7 [−0.7, +6.2] against the control) and 39.8 % of the plain ones (−7.8 [−12.1, −3.6]).

* **A quarter of the area is worth about 12 points on both plain and all-easy maps.** The knobs cost about the same on both sizes, so size and layout add up rather than interact.
* **Seeing most of the map does not close the gap.** On all-easy `v2_large` maps, with no hazards and a coarse view that covers most of the map, 15 % of episodes still time out before the gem. The bottleneck is finding the route, not seeing the target.
* **Easy training gives the same picture as on `v2_huge`.** It adds nothing significant on easy maps and costs on the plain ones.

### The size ladder

The same control on fixed-size v2 presets from one screen up, plain and all easy, with the same panel seeds (`runs/ladder_20261201/eval/uniform_sizes`; `v2_30x20`, `v2_60x40` and `v2_90x60` are in `PRESETS_V2`). The network has trained only on 240×160 tiles (`v2_huge`, `huge`), so every smaller size is new to it:

| Size (tiles) | Screens | Plain | All easy | Gem → not won (plain) |
|---|---|---|---|---|
| 30×20 | 1 | 84.7 % | 94.7 % | 31 |
| 60×40 | 2×2 | 64.5 % | 90.4 % | 106 |
| 90×60 | 3×3 | 55.5 % | 87.7 % | 131 |
| 120×80 (`v2_large`) | 4×4 | 47.7 % | 85.2 % | 139 |
| 240×160 (`v2_huge`) | 8×8 | 35.4 % | 73.8 % | 139 |

* **Win rate falls steadily with size**, on plain and all-easy maps alike, and all-easy maps cross 90 % only at 2×2 screens or less.
* **The layout costs stay at every size.** On 60×40 plain maps, floor/spawn is won 86 %, floor/route 66 %, ledge/route 30 % and ledge/spawn 17 %. A ledge start with the door back on it is the expensive design, small map or not.
* **Even one easy screen is not solved.** 27 of 511 episodes time out (`runs/timeout_analysis_20261201/uniform_30x20_easy`). All of them are stuck (two distinct cells in the last quarter) with the goal reachable. Wins take a median of 261 frames; these episodes take all 1,800. In 12 of them the player ends jumping against the right edge of the map, which a 240-wide training map rarely brings into view. Part of the one-screen gap is that this size is out of distribution.

For a level made of rooms the size of a screen, these numbers set the bar. Per-room success compounds over a chain, and at 95 % a ten-room level is won about 60 % of the time. Rooms would have to be trained on directly, not borrowed from this network.

### The control network on room chains

The control network on room-chain levels (`pcg/rooms.py`; presets `rooms_1`, `rooms_4` and `rooms_8`; 30×20-tile rooms), which it has never trained on. There are 256 dev seeds per preset (`runs/rooms_20261203/eval`, `eval.sh`), and the three arms play the same maps:

* **plain:** a death ends the episode;
* **room:** a death respawns the player at the entry of its room (`--respawn room`);
* **room + clock ×3:** the same, with three times the generated step limit (`--clock 3`).

| Rooms | Plain | Room respawn | Room respawn, clock ×3 |
|---|---|---|---|
| 1 | 91.0 % | 93.8 % | 96.1 % |
| 4 | 53.9 % | 56.2 % | 62.9 % |
| 8 | 24.6 % | 26.6 % | 36.3 % |

* **Respawning adds 2 to 3 points, all paired gains.** Rows: 1 room +7/−0; 4 rooms +6/−0; 8 rooms +5/−0, sign p = 0.06. The network seldom dies. With respawn, 3 to 12 % of episodes have any death, and in plain play only 9, 20 and 27 episodes ended in one.
* **Deaths cluster in a few loops.** On 8 rooms with the clock ×3, 15 of 31 episodes with deaths die once. The rest account for 1,200 deaths between them, with up to 421 in one episode: they respawn and die again on the same spike.
* **The clock matters more.** Tripling it adds 2 to 10 points over respawn alone. Rows: 1 room +6/−0; 4 rooms +30/−13; 8 rooms +48/−23. Paired sign tests give p ≤ 0.03. The generated step limit is too tight for this network, but most timeouts remain with three times the time: 95 of 256 on 4 rooms and 163 of 256 on 8 rooms.
* **Right exits are the bottleneck.** Pass rates per transition on 4 and 8 rooms (plain / clock ×3):
  * a doorway to the right: 80 / 82 %;
  * a ceiling hole up: 89 / 94 %;
  * the gem in the last room, once reached: 94 / 97 %.

  The doorway is a raised gap in a wall, while the network's goal vector points at the gem, several rooms away.
* **Per-room success compounds.** On 8 rooms with the clock ×3, each transition passes 82 to 96 % of the time. That is enough to lose two thirds of the chains, which is what the size ladder predicted: rooms have to be trained on directly.

### Training on room chains

Two arms continue from the control (`runs/ppo_plr_20261201/uniform`) with its flags and seed for 20M steps (`runs/ppo_rooms_20261203/queue.sh`). Both use the room respawn rule (`--room-respawn`) and the training preset `rooms_train`: 1 to 8 rooms drawn per seed, the clock ×2, on 12,000 cached levels from seed 2,000,000, disjoint from every panel.

* **`rooms`:** all 32 environments play rooms.
* **`rooms_hardmix`:** 8 of the 32 play cached `v2_huge` levels instead.

Each run took 1 h 50 min. Rooms are learnt almost at once: the training win rate went from 69 % to 96 % within the first million steps.

The tables give the win rate on dev seeds, with 256 maps per preset; each arm was compared with the control map by map. The first column is plain play, where a death ends the episode. The second uses the room respawn rule. `rooms_12` (12 rooms) and `rooms_8_hard` (difficulty 0.8, hazards 0.7) are harder than anything in training. 2 of the 256 `rooms_12` seeds cannot be generated and are left out.

| Preset | Control | `rooms` | `rooms_hardmix` |
|---|---|---|---|
| `rooms_1` | 91.0 / 93.8 % | 96.9 / 100 % | 98.0 / 100 % |
| `rooms_4` | 53.9 / 56.2 % | 94.1 / 99.2 % | 96.5 / 99.6 % |
| `rooms_8` | 24.6 / 26.6 % | 92.6 / 98.4 % | 91.8 / 97.7 % |
| `rooms_12` | 10.2 / 14.2 % | 87.4 / 95.7 % | 89.0 / 98.0 % |
| `rooms_8_hard` | 15.6 / 23.0 % | 69.5 / 93.4 % | 74.2 / 92.2 % |

* **Room chains are solved by the network alone.** On 8 rooms with respawn, both arms win 98 %, against 27 % for the control. The paired comparison is +184/−0. The final seeds (72,000,000) agree: 98.0 % and 97.7 %, against 18.4 % for the control.
* **The gain holds beyond the training distribution.** The arms win 96 to 98 % on 12 rooms and 92 to 93 % on hard rooms with respawn.
* **Wins are fast.** On 8 rooms, the median win takes about 1,300 frames, against 3,560 for the control. The longer training clock did not teach the network to dawdle, and the clock ×3 changes almost nothing for the trained arms (+0.8 and +0.0 points on 8 rooms).
* **Respawn matters again, because the trained network takes risks.** With respawn, deaths do not end the episode and cost no reward in training. On hard rooms, plain play loses 18 to 24 points to spikes. Without respawn, `rooms` ends 69 of 256 hard-room episodes on a spike; the control ends 53. On the default rooms, the trained arms lose 2 to 6 points without respawn.
* **The old maps are forgotten.** These rows use plain play, on the first 256 maps of the `v2_huge` dev panel and the 128 maps of `huge`. Pairs with the control:

  | Arm | `v2_huge` | `huge` |
  |---|---|---|
  | Control | 37.9 % | 75.8 % |
  | `rooms` | 5.5 % (+3/−86) | 16.4 % (+2/−78) |
  | `rooms_hardmix` | 24.6 % (+18/−52) | 60.9 % (+12/−31) |

  Most of the extra losses are deaths. On `v2_huge`, 79 % of `rooms` episodes end in a death, against 52 % for the control. Keeping a quarter of the environments on `v2_huge` slows the forgetting but does not stop it.

  The likely cause is the respawn rule: in training, a death costs nothing but the walk back from the entry. This is not tested yet. A death penalty, or respawn on only part of the episodes, would test it.

### Harder room chains

Two arms continue from `rooms_hardmix` with its flags for 20M steps (`runs/ppo_rooms_hard_20261203/queue.sh`, 4 h side by side). They train on `rooms_train_hard`: 1 to 15 rooms, difficulty 0.5–1, hazards 0.3–1 and the clock ×1.5, on 8,000 cached levels from seed 2,000,000. 8 of the 32 environments still play `v2_huge`.

* **`hard`:** the room respawn rule while training.
* **`hard_plain`:** a death ends the episode, as in plain play.

The table gives the win rate on 256 dev seeds per preset (70,000,000), plain play / room respawn. `rooms_15` is the longest chain that fits the world, and `max` sets difficulty and hazards to 1. 28 of the 256 `rooms_15` seeds and 5 of the `rooms_15_max` seeds cannot be generated and are left out.

| Preset | `rooms_hardmix` | `hard` | `hard_plain` |
|---|---|---|---|
| `rooms_8` | — | 95.3 / 98.0 % | 94.5 / 96.5 % |
| `rooms_8_hard` | — | 78.9 / 94.1 % | 87.9 / 94.1 % |
| `rooms_15` | 81.1 / 95.2 % | 89.5 / 97.4 % | 95.2 / 96.9 % |
| `rooms_8_max` | 70.7 / 92.2 % | 81.6 / 93.8 % | 85.9 / 92.6 % |
| `rooms_15_max` | 51.8 / 89.6 % | 67.7 / 94.4 % | 79.7 / 92.0 % |

* **Training without respawn makes the network alone much safer.** In plain play `hard_plain` gains 14 to 28 points over `rooms_hardmix` on the three new presets, paired +34/−2, +48/−9 and +82/−12 (sign p ≤ 2·10⁻⁷). `hard` gains 8 to 16 points. On `rooms_15_max`, `hard_plain` ends 41 of 251 episodes on a spike, against 77 for `hard` and 111 for `rooms_hardmix`. This confirms the guess of the previous section: with respawn, a death costs almost nothing in training, and the network learns to take risks.
* **With respawn the two arms are level.** Both win 92 to 97 %, 0 to 5 points over `rooms_hardmix`; only `hard` on `rooms_15_max` is a significant gain (+16/−4, p = 0.01). `hard_plain` dies far less often: 41 episodes with any death on `rooms_15_max`, against 77 for `hard`.
* **The final seeds agree.** With respawn on seeds 72,000,000, `rooms_8_max` goes from 89.5 % to 95.3 % for both arms, and `rooms_15_max` from 85.0 % to 92.9 % (`hard`) and 90.9 % (`hard_plain`).
* **What remains are timeouts.** With respawn, 14 to 20 of the 251 `rooms_15_max` episodes still run out of time, and the median win takes about 2,500 frames.
* **The old maps.** In plain play, `v2_huge` and `huge` stay at 29 / 57 % (`hard`) and 28 / 59 % (`hard_plain`), against 25 / 61 % for `rooms_hardmix`. These maps are no longer a goal: the project now targets room chains only.

### Rooms with enemies and lifts

This is the first training in the new setting: rooms of varying size, with the movers described in [engine.md](engine.md#movers). Two arms continue the `hard` and `hard_plain` models above for 25M steps (`runs/ppo_rooms_mv_20261204/queue.sh`, 4.3 h side by side).

* **Training levels:** `rooms_mv_train`, 1 to 8 rooms of 18–30 × 12–20 tiles, difficulty 0.5–1, hazards 0.3–1, enemies 0–1, lifts 0–1 and the clock ×1.5. There are 8,000 cached levels from seed 3,000,000.
* **No mix:** the huge maps are gone from training.
* **Mover view:** the network gets the four `--mover-view` channels, zero-initialised, so it starts out playing exactly like its parent.
* **The arms:** `mv` trains with the room respawn rule, like `hard`. `mv_plain` trains without it, like `hard_plain`.

The table gives the win rate on 256 dev seeds per preset (70,000,000), plain play / room respawn.

* `rooms_mv_4` and `rooms_mv_8` have enemies and lifts at 0.5.
* `rooms_mv_8_hard` has enemies at 1, difficulty 0.8 and hazards 0.7.
* `rooms_var_8` has the same varying rooms without movers.
* 12 of the 256 `rooms_mv_8` and `rooms_var_8` seeds and 1 `rooms_mv_4` seed cannot be generated and are left out.

The parents were not run on `rooms_mv_4` and `rooms_mv_8_hard`. Their `rooms_8_max` figures come from the previous section, on the same seeds.

| Preset | parent (`hard` / `hard_plain`) | `mv` | `mv_plain` |
|---|---|---|---|
| `rooms_mv_4` | — | 58.4 / 96.1 % | 74.5 / 86.7 % |
| `rooms_mv_8` | 16.0 / 53.7 % · 16.4 / 43.9 % | 33.2 / 93.9 % | 58.2 / 80.7 % |
| `rooms_mv_8_hard` | — | 28.5 / 93.0 % | 41.0 / 76.2 % |
| `rooms_var_8` | 82.8 / 84.4 % · 79.1 / 79.1 % | 96.3 / 98.4 % | 97.1 / 97.5 % |
| `rooms_8_max` | 81.6 / 93.8 % · 85.9 / 92.6 % | 81.2 / 96.9 % | 89.5 / 93.4 % |

* **The parents cannot handle enemies.** With movers they win only 16 % in plain play, and with respawn they spend most of the episode dying: 5,729 deaths over 244 `rooms_mv_8` episodes for `hard`.
* **Both arms learn the movers.**
  * `mv_plain` goes from 16.4 % to 58.2 % on `rooms_mv_8` in plain play, paired +109/−7 (sign p ≈ 10⁻²⁴).
  * With respawn, `mv` goes from 53.7 % to 93.9 %, paired +100/−2.
  * Varying rooms without movers rise to 96–98 % for both arms, against about 80 % for the parents. Most of what the parents lose there are timeouts.
  * `rooms_8_max`, which has fixed-size rooms and no movers, is not forgotten.
* **The two training rules split the same way as before, but more sharply.**
  * In plain play, `mv_plain` beats `mv` on every mover preset by 12 to 25 points (sign p ≤ 4·10⁻⁴).
  * With respawn, `mv` beats `mv_plain` by 9 to 17 points. `mv_plain` then runs out of time more often: 47 and 61 timeouts on the eight-room presets, against 15 and 18 for `mv`.
  * Training with respawn teaches the network to cross a dangerous room by trying again. Training without it teaches the network to avoid dying, at some cost in reaching the far rooms in time.
* **Enemies are what kills the network alone.** Re-running the plain episodes of the two eight-room mover presets and tagging each death by what touched the player:
  * `mv_plain`: 87 of 95 deaths on `rooms_mv_8` and 123 of 144 on `rooms_mv_8_hard` are by an enemy; the rest are spikes or falls;
  * `mv`: 159 of 163 and 169 of 182.

  Spikes are nearly solved; enemies are the next problem for the network alone.

  Of the 210 enemy deaths of `mv_plain`, 79 % happen in the air and 78 % with the enemy below the player: it jumps and lands on one. 88 % are enemies patrolling at most 32 px, mostly on climb ledges, and 74 % move at the faster speed of 1 px per step. What the network gets wrong is the timing of a jump onto a ledge where an enemy patrols. It only sees the enemy now and 16 steps ahead, while such a jump lasts about 20 to 36 steps.
* **Both runs levelled off.** The training win rate of `mv_plain` rose from 0.71 at 6M steps to about 0.80 at 20M and stayed there. That of `mv` levelled off at about 0.975. More steps of the same training are unlikely to close the gap in plain play.

#### Seeing enemies further ahead, and safety labels

Three arms continue `mv_plain` for 20M steps on the same training levels, without respawn (`runs/ppo_rooms_enemy_20261204/queue.sh`, 4.7 h side by side, then 3 h of evaluations):

* `ctl` changes nothing, so it measures what more training alone gives.
* `ahead` adds `--enemy-ahead`: enemy positions 8 and 32 steps ahead, zero-initialised.
* `ahead_safe` adds the same view and safety labels (`--safety-coef 0.5 --safety-horizon 8`). The labels now follow the enemies in time; see [Fatal-action labels from the simulator](#fatal-action-labels-from-the-simulator).

Win rate on the same 256 dev seeds, plain play / room respawn:

| Preset | `mv_plain` | `ctl` | `ahead` | `ahead_safe` |
|---|---|---|---|---|
| `rooms_mv_4` | 74.5 / 86.7 % | 76.5 / 91.4 % | 77.6 / 87.5 % | 78.0 / 80.0 % |
| `rooms_mv_8` | 58.2 / 80.7 % | 59.0 / 81.6 % | 63.1 / 80.7 % | **65.6** / 72.1 % |
| `rooms_mv_8_hard` | 41.0 / 76.2 % | 48.8 / 73.8 % | 49.2 / 73.8 % | 49.6 / 58.6 % |
| `rooms_var_8` | 97.1 / 97.5 % | 97.5 / 98.0 % | 98.8 / 98.8 % | 96.7 / 96.7 % |
| `rooms_8_max` | 89.5 / 93.4 % | 86.7 / 94.1 % | 90.2 / 93.0 % | 87.5 / 89.1 % |

* **More training helps on the hardest preset, and only there.** `ctl` gains 7.8 points on `rooms_mv_8_hard`, paired +46/−26 (p = 0.02), and nothing significant elsewhere.
* **Seeing further ahead helps on `rooms_mv_8`, but the gain is not significant.** Against `ctl`, `ahead` is +4.1 points (+40/−30, p = 0.28) and `ahead_safe` is +6.6 (+35/−19, p = 0.04). On `rooms_mv_8_hard` the three arms are level, at about 49 %.
* **Safety labels trade deaths for timeouts.** In plain play on the two eight-room mover presets:
  * `ahead_safe` dies 29 and 63 times, against 89 and 124 for `ctl`;
  * it times out 55 and 66 times, against 11 and 7;
  * its median winning episode is 50–80 frames longer.

  With respawn, deaths fall from 378 and 630 for `ctl` to 38 and 135. Timeouts rise so much that `ahead_safe` loses 9 to 15 points on the mover presets (p ≤ 10⁻³). The network learns to wait rather than to time the jump. `ahead` alone also dies less with respawn, 289 and 478, without winning more.
* **Plain-play deaths are not sampling noise.** The same `mv_plain` model with greedy actions (T = 0) wins 43.4 % on `rooms_mv_8`, against 58.2 % at T = 1 (paired +16/−52, p ≈ 10⁻⁵). At T = 0.5 it wins 52.0 %. On `rooms_mv_8_hard`, T = 0 gives 46.1 % against 41.0 %, which is not significant. Sampling gets the network out of places where its greedy action loops until time runs out: 17 and 21 timeouts at T = 0, against 7.

The best network alone on enemies is now `ahead_safe`: 65.6 % on `rooms_mv_8` and 49.6 % on `rooms_mv_8_hard`. Its caution costs time, which goes against the speedrun goal. The next step is a lighter or annealed safety coefficient, or more time pressure in training.

#### Safety without caution

Three more arms repeat `ahead_safe` with one change each (`runs/ppo_rooms_safe_20261205/queue.sh`, 5 h side by side, then 2.5 h of evaluations):

* `safe_low` uses a lighter weight, `--safety-coef 0.15`.
* `safe_anneal` starts at 0.5 and anneals the weight linearly to 0 over the 20M steps (`--safety-steps 20000000`).
* `safe_clock` keeps 0.5 and adds `--terminal-clock`. Running out of time then ends the episode as a loss for the value targets, instead of a truncation that bootstraps. Until now a timeout cost the network nothing but the discount. It sees the time left in its vector input.

Win rate on the same 256 dev seeds, plain play / room respawn. `ctl` and `ahead_safe` are from the previous table.

| Preset | `ctl` | `ahead_safe` | `safe_low` | `safe_anneal` | `safe_clock` |
|---|---|---|---|---|---|
| `rooms_mv_4` | 76.5 / 91.4 % | 78.0 / 80.0 % | 79.6 / 82.4 % | 77.3 / 85.1 % | 80.8 / 83.9 % |
| `rooms_mv_8` | 59.0 / 81.6 % | 65.6 / 72.1 % | 58.6 / 68.9 % | **69.3** / 77.0 % | 63.9 / 73.4 % |
| `rooms_mv_8_hard` | 48.8 / 73.8 % | 49.6 / 58.6 % | 51.2 / 61.7 % | **52.7** / 68.4 % | 52.7 / 64.1 % |
| `rooms_var_8` | 97.5 / 98.0 % | 96.7 / 96.7 % | 95.9 / 96.7 % | 98.8 / 98.8 % | 97.5 / 98.0 % |
| `rooms_8_max` | 86.7 / 94.1 % | 87.5 / 89.1 % | 89.8 / 92.2 % | 88.3 / 91.0 % | 88.7 / 90.2 % |

* **Annealing is the best way to use the labels.**
  * In plain play, `safe_anneal` is the first arm with a significant gain over `ctl` on `rooms_mv_8`: +10.3 points, paired +46/−21 (p = 0.003). Over `ahead_safe` it is +3.7 (+34/−25, p = 0.30).
  * It dies 39 and 86 times on the two eight-room mover presets, against 89 and 124 for `ctl`. It times out 36 and 35 times, against 55 and 66 for `ahead_safe`.
  * It also wins faster than `ahead_safe`: the median winning episode on `rooms_mv_8` is 1,415 frames, against 1,452.
* **It recovers part of the respawn loss, not all of it.** With respawn, `safe_anneal` gains 4.9 and 9.8 points over `ahead_safe` on the eight-room mover presets (p = 0.05 and 8·10⁻⁴). It still stays 4.6 and 5.4 points below `ctl`. Some of the caution outlives the loss.
* **A terminal clock adds little.** `safe_clock` times out about as often as `ahead_safe` (50 against 55 and 66 on the eight-room presets). Its gains are not significant in plain play; with respawn it gains 5.5 points on `rooms_mv_8_hard` (p = 0.04). The value of the time left is a weak signal next to the safety loss.
* **A light constant weight is the worst of both.** `safe_low` dies more than `ahead_safe` and times out almost as often. On `rooms_mv_8` it falls back to the level of `ctl`.

The best network alone on enemies is now `safe_anneal`: 69.3 % on `rooms_mv_8` and 52.7 % on `rooms_mv_8_hard`. That is up from 58.2 % and 41.0 % for `mv_plain`, its starting point.

#### Turning safety off earlier

If the caution comes from the loss acting until the end of training, the weight should reach 0 sooner. Three arms repeat `safe_anneal` with a shorter anneal (`runs/ppo_rooms_anneal_20261205/queue.sh`, 4.4 h side by side, then 2.4 h of evaluations):

* `anneal10` anneals 0.5 to 0 over 10M steps.
* `anneal5` anneals 0.5 to 0 over 5M steps.
* `anneal10_hi` anneals 1.0 to 0 over 10M steps.

All three then train without the loss for the rest of the 20M steps. The labelling search stops at that point, which is why training took 4.4 h instead of 5 h.

Win rate on the same 256 dev seeds, plain play / room respawn. `ctl` and `safe_anneal` are from the previous tables.

| Preset | `ctl` | `safe_anneal` | `anneal5` | `anneal10` | `anneal10_hi` |
|---|---|---|---|---|---|
| `rooms_mv_4` | 76.5 / 91.4 % | 77.3 / 85.1 % | 78.0 / 88.2 % | 83.1 / 89.0 % | **83.1 / 92.2 %** |
| `rooms_mv_8` | 59.0 / 81.6 % | **69.3** / 77.0 % | 61.5 / 80.7 % | 66.8 / **82.4 %** | 66.4 / 81.6 % |
| `rooms_mv_8_hard` | 48.8 / 73.8 % | 52.7 / 68.4 % | 44.9 / 70.3 % | 52.0 / 75.4 % | **53.1 / 79.7 %** |
| `rooms_var_8` | 97.5 / 98.0 % | 98.8 / 98.8 % | 96.7 / 97.1 % | 98.0 / 98.0 % | 98.0 / 98.4 % |
| `rooms_8_max` | 86.7 / 94.1 % | 88.3 / 91.0 % | 90.2 / 94.5 % | 91.8 / 98.0 % | **94.1** / 96.5 % |

* **Ten million steps of safety keep the plain-play gain and lose nothing with respawn.**
  * In plain play, `anneal10` and `anneal10_hi` are level with `safe_anneal` on the eight-room mover presets (all paired p ≥ 0.44).
  * Both beat `ctl` on `rooms_mv_8`: +7.8 and +7.4 points (p = 0.03 for each). `anneal10_hi` also beats it on `rooms_mv_4` (+6.6, p = 0.008) and `rooms_8_max` (+7.4, p = 3·10⁻⁴).
  * With respawn they no longer fall behind `ctl`. `anneal10_hi` is 5.9 points above it on `rooms_mv_8_hard` (+28/−13, p = 0.03), and 11.3 points above `safe_anneal` there (p = 2·10⁻⁵).
* **The caution is gone, and so are the extra timeouts.** In plain play on the two eight-room mover presets, `anneal10` times out 10 and 15 times and `anneal10_hi` 15 and 11, close to `ctl` (11 and 7) and far below `safe_anneal` (36 and 35). They die more than `safe_anneal`, 71 and 108 times for `anneal10` against 39 and 86, but fewer than `ctl`, and they win as often. The median winning episode on `rooms_mv_8` is 1,368 frames for `anneal10`, against 1,415 for `safe_anneal` and 1,402 for `ctl`.
* **Five million steps is too short.** `anneal5` loses what the labels gave: 61.5 % on `rooms_mv_8` and 44.9 % on `rooms_mv_8_hard`, 7.1 points below `anneal10` there (p = 0.04).
* **A higher starting weight does not hurt.** `anneal10_hi` and `anneal10` are level in plain play. With respawn, `anneal10_hi` is ahead on `rooms_mv_8_hard`, by 4.3 points, but the difference is not significant (p = 0.12).

The best network alone on enemies is now `anneal10_hi`. In plain play it wins 66.4 % on `rooms_mv_8` and 53.1 % on `rooms_mv_8_hard`, level with `safe_anneal`. With respawn it is level with or above `ctl` on every preset, and it does not wait.

#### Training seeds

Every arm above was trained once, with `--seed 12`. The paired tests count the noise of the evaluation maps but not that of training. Two more seeds of `ctl` and of `anneal10_hi` measure the latter (`runs/ppo_rooms_seeds_20261205/queue.sh`, four runs side by side for 4.6 h, then 3.2 h of evaluations). All of them continue the same `mv_plain` model for 20M steps, so this is the spread of those 20M steps, not of a whole training from scratch.

Win rate on the same 256 dev seeds for seeds 12, 13 and 14, and their mean:

| Preset | `ctl`, plain | `anneal10_hi`, plain | `ctl`, respawn | `anneal10_hi`, respawn |
|---|---|---|---|---|
| `rooms_mv_4` | 76.5, 77.3, 76.1 → 76.6 % | 83.1, 81.2, 78.0 → **80.8 %** | 91.4, 91.0, 87.8 → 90.1 % | 92.2, 90.6, 87.8 → 90.2 % |
| `rooms_mv_8` | 59.0, 58.2, 57.0 → 58.1 % | 66.4, 63.1, 66.8 → **65.4 %** | 81.6, 81.6, 80.7 → 81.3 % | 81.6, 84.0, 82.0 → 82.5 % |
| `rooms_mv_8_hard` | 48.8, 44.9, 51.2 → 48.3 % | 53.1, 52.7, 52.7 → **52.8 %** | 73.8, 77.7, 75.8 → 75.8 % | 79.7, 80.9, 78.1 → **79.6 %** |
| `rooms_var_8` | 97.5, 97.1, 97.1 → 97.2 % | 98.0, 97.1, 97.1 → 97.4 % | 98.0, 97.5, 98.4 → 98.0 % | 98.4, 98.0, 97.1 → 97.8 % |
| `rooms_8_max` | 86.7, 88.7, 91.4 → 88.9 % | 94.1, 90.2, 92.2 → **92.2 %** | 94.1, 94.5, 96.1 → 94.9 % | 96.5, 95.3, 96.1 → 96.0 % |

Pooling the three seeds, each map is compared once per seed, `anneal10_hi` against the `ctl` of the same seed.

* **The safety gain is real.** In plain play `anneal10_hi` wins more on every preset with movers or many hazards:
  * `rooms_mv_8`: +7.3 points, +119/−65 (p = 8·10⁻⁵). Every `anneal10_hi` seed beats every `ctl` seed.
  * `rooms_mv_4`: +4.2 points, +73/−41 (p = 0.004).
  * `rooms_mv_8_hard`: +4.5 points, +134/−99 (p = 0.03). Every `anneal10_hi` seed beats every `ctl` seed here too.
  * `rooms_8_max`: +3.3 points, +63/−38 (p = 0.02).

  With respawn the only significant gain is on `rooms_mv_8_hard`: +3.8 points, +74/−45 (p = 0.01).
* **One seed is not enough to rank arms that differ by less than about 5 points.** The three seeds of one arm span up to 6.3 points on a preset (`ctl` on `rooms_mv_8_hard`, 44.9 to 51.2 %) and typically 2 to 5. Some earlier single-seed conclusions are within that range: `anneal5` against `anneal10` (7.1 points), `anneal10_hi` against `anneal10`, and the respawn differences between the safety arms. Gains of 7 points or more that every seed agrees on, like the one on `rooms_mv_8` and the 7.8 points of `ctl` over `mv_plain` on `rooms_mv_8_hard`, are not in doubt.

Across the three seeds, the best network alone on enemies is `anneal10_hi`. In plain play it wins 65.4 % on `rooms_mv_8` and 52.8 % on `rooms_mv_8_hard`. Deaths still decide most of its losses: on average 72 and 107 of the 244 and 256 maps, against 10 to 20 timeouts.

#### A full-map route planner as the ceiling

The frontier planner (`rl.oracle_explorer`) is not a ceiling on room chains. It only knows the terrain it has seen, so it walks into pits it can only discover from inside, and it does not model movers in time. `rl.route_planner` is a reference and a teacher, never used at play time:

* It reads the whole level and runs A* over moves made of whole decisions (each button held `frame_skip` frames), costed in engine frames.
* Each move is simulated from the exact state, step number included, so enemies and lifts are where they will be.
* On levels with movers a node is an 8 px position bucket, the gem flag and a 32-frame time bucket. Wait moves (1, 2, 4 or 8 NOOP decisions) let it let an enemy pass or ride a lift.
* Budget: 6000 expansions; a map takes about 18 s (median).

On the first 32 or 64 dev seeds of the panel (`runs/route_ceiling_20261206`):

| Preset | Route planner | `anneal10_hi` (3 seeds, 256 maps) |
|---|---|---|
| `rooms_mv_4` | 100 % (32) | 80.8 % |
| `rooms_mv_8` | 98.3 % (60) | 65.4 % |
| `rooms_mv_8_hard` | 90.6 % (64; 6 with no route in budget) | 52.8 % |
| `rooms_8_max` | 100 % (32) | 92.2 % |

The gap on the mover presets is 25 to 40 points. A route exists on nearly every map, so the network loses on maps it could win.

#### Imitating the route planner

`rl.ppo --demo-bc DIR` adds an imitation loss to PPO:

* The last `--demo-bc-envs` environments wrap `rl.demo_start.DemoReplay`. They play whole winning routes of the planner and ignore the policy's actions; `info['demo_action']` holds the planner's button.
* Their observations come from the agent's own wrapper stack, so the GRU memory is built along the route.
* Their steps are masked out of the PPO, value and entropy losses and of the statistics. A cross-entropy loss on the planner's buttons, weighted by `--demo-bc-coef`, replaces them.
* With `--demo-bc-steps` the weight anneals linearly to 0. At 0 the replay environments go back to playing the policy.

The demonstrations are 1,478 winning routes on `rooms_mv_train` training levels (seeds 3,000,000 to 3,001,516), collected in about 1.4 h with 12 workers (`python -m rl.route_planner --preset rooms_mv_train --start-seed 3000000 ... --out`). A demonstration names its level by preset and seed. `DemoReplay` and `DemoStart` read it from the training `--level-cache` when the cache holds that seed. The first run regenerated each level (about 90 s on `rooms_mv_train`) and trained at 180 steps/s instead of 1,600.

Three arms (`runs/ppo_rooms_bc_20261206/queue.sh`) follow the `anneal10_hi` recipe with seed 12. Each continues `mv_plain` for 20M steps, with 4 of the 32 environments playing routes:

* `bc_low`: weight 0.1 throughout.
* `bc`: weight 0.5 throughout.
* `bc_anneal`: weight 1.0 annealed to 0 over the first 10M steps.

The three ran side by side for 4.5 h, then 2.4 h of evaluations. The imitation accuracy reached 0.95 (`bc_low`) to 0.98 (`bc`). Early on all three won less in training than the baseline: 72 to 77 % against 79 to 83 % at 2.9M steps. Over the last 1,000 updates `bc_anneal` won 87.5 %, against 84.5 to 85.0 % for the three `anneal10_hi` seeds.

Win rate on the 256 dev seeds. The paired tests compare against `anneal10_hi` seed 12, the same training seed. The range is that of the three `anneal10_hi` seeds:

| Preset | `anneal10_hi` seeds | `bc_low` | `bc` | `bc_anneal` | `bc_anneal` vs seed 12 |
|---|---|---|---|---|---|
| `rooms_mv_4` | 78.0 to 83.1 | 81.6 | 84.7 | **87.1** | +25/−15 (p = 0.15) |
| `rooms_mv_8` | 63.1 to 66.8 | 66.0 | 61.9 | **71.3** | +38/−26 (p = 0.17) |
| `rooms_mv_8_hard` | 52.7 to 53.1 | 53.5 | 47.7 | **62.9** | +58/−33 (p = 0.01) |
| `rooms_var_8` | 97.1 to 98.0 | 96.3 | 93.9 | 94.7 | +3/−11 (p = 0.06) |
| `rooms_8_max` | 90.2 to 94.1 | 89.1 | 86.7 | 90.6 | +9/−18 (p = 0.12) |
| `rooms_mv_8`, respawn | 81.6 to 84.0 | 86.9 | 88.1 | **93.0** | +31/−3 (p = 8·10⁻⁷) |
| `rooms_mv_8_hard`, respawn | 78.1 to 80.9 | 85.2 | 84.0 | **90.6** | +31/−3 (p = 8·10⁻⁷) |

Results:

* **Imitation that ends helps on enemies, by more than the seed spread.**
  * On `rooms_mv_8_hard` `bc_anneal` wins 62.9 %, 9.8 points above the best of the three `anneal10_hi` seeds. Those seeds span only 0.4 points, and no seed of any arm so far reached 55 %.
  * It dies on 93 maps against 109 for seed 12, and times out on 2 against 11.
  * With respawn it wins 93.0 % and 90.6 % on `rooms_mv_8` and `rooms_mv_8_hard`. That is 9 to 10 points above every `anneal10_hi` seed, with only 3 maps lost against seed 12 on each. Its timeouts fall from 45 to 17 and from 52 to 24: with respawn, the network gets through enemies and lifts it used to block on.
* **Imitation that never ends does not help.** `bc_low` is within the seed spread everywhere in plain play. `bc`, at weight 0.5, is worse than every baseline seed on `rooms_mv_8_hard`, `rooms_var_8` and `rooms_8_max` (−7.4 points against seed 12 on `rooms_8_max`, +8/−27, p = 0.002). Both gain 3 to 6 points with respawn on the mover presets.
* **Presets without movers looked a little worse.** With seed 12 alone, `bc_anneal` gave up 2.7 points on `rooms_var_8` and 1.6 on `rooms_8_max` against the mean of the three seeds. Seeds 13 and 14 (below) show this was seed noise.
* **The planner's gap is closed by about a quarter.** On `rooms_mv_8_hard` the network alone goes from 52.8 % to 62.9 % against a ceiling of 90.6 %, and on `rooms_mv_8` from 65.4 % to 71.3 % against 98.3 %. The panel figures are on 256 maps; the ceiling is estimated on 60 and 64 of them.

**Replication.** `bc_anneal_s13` and `bc_anneal_s14` repeat the recipe with training seeds 13 and 14 (`runs/ppo_rooms_bc_20261206/queue_seeds.sh`). In the table below, the means are over the three seeds of each recipe, compared per map with a paired t-test. Each sign test pairs a seed with the `anneal10_hi` run of the same seed:

| Preset | `anneal10_hi` s12 / s13 / s14 | `bc_anneal` s12 / s13 / s14 | Mean difference | Sign tests, same seed |
|---|---|---|---|---|
| `rooms_mv_4` | 83.1 / 81.2 / 78.0 | 87.1 / 85.1 / 82.4 | **+4.1** (p = 0.008) | +25/−15, +26/−16, +25/−14 |
| `rooms_mv_8` | 66.4 / 63.1 / 66.8 | 71.3 / 66.8 / 71.3 | **+4.4** (p = 0.03) | +38/−26, +36/−27, +34/−23 |
| `rooms_mv_8_hard` | 53.1 / 52.7 / 52.7 | 62.9 / 56.6 / 64.8 | **+8.6** (p = 2·10⁻⁴) | +58/−33, +43/−33, +56/−25 |
| `rooms_var_8` | 98.0 / 97.1 / 97.1 | 94.7 / 98.8 / 98.8 | 0.0 | +3/−11, +7/−3, +6/−2 |
| `rooms_8_max` | 94.1 / 90.2 / 92.2 | 90.6 / 91.4 / 92.6 | −0.7 (p = 0.58) | +9/−18, +18/−15, +13/−12 |
| `rooms_mv_4`, respawn | 92.2 / 90.6 / 87.8 | 94.9 / 94.1 / 93.3 | **+3.9** (p = 7·10⁻⁴) | +11/−4, +16/−7, +17/−3 |
| `rooms_mv_8`, respawn | 81.6 / 84.0 / 82.0 | 93.0 / 87.3 / 90.6 | **+7.8** (p = 6·10⁻⁸) | +31/−3, +13/−5, +24/−3 |
| `rooms_mv_8_hard`, respawn | 79.7 / 80.9 / 78.1 | 90.6 / 84.0 / 87.5 | **+7.8** (p = 2·10⁻⁶) | +31/−3, +22/−14, +36/−12 |

* **The gain replicates.** Each `bc_anneal` seed beats the `anneal10_hi` seed with the same training seed on every mover preset, in plain play and with respawn.
* **Seed 12 was not the luckiest.** Seed 14 wins 64.8 % on `rooms_mv_8_hard`. Seed 13 is the weakest, at 56.6 %, but is still above every `anneal10_hi` seed.
* **No cost without movers.** Over the three seeds, the losses on `rooms_var_8` and `rooms_8_max` disappear.
* **Imitation adds seed spread.** On `rooms_mv_8_hard` the three seeds span 8.2 points, against 0.4 without imitation. What the network takes from the routes depends on the run.

#### Where the network dies

`rl.death_recovery` replays the panel episodes of `bc_anneal` (seed 12, plain play, sampled as in `rl.expert_iteration evaluate`, so the rows match). For each death it records three things:

* **Cause:** a fall, a static hazard, or an enemy.
* **Visibility:** whether the killer was in any of the network's enemy channels at 1, 4, 8 and 16 decisions before the death. The channels are the local mover crop now, `MOVER_SOON` steps ahead and the `ENEMY_AHEAD` steps.
* **Recoverability:** whether the route planner still finds a win from the state 4, 8, 16 and 32 decisions before the death. `--from-spawn` also checks whether the planner wins the level from the start, so levels it cannot solve at all are set apart.

| | `rooms_mv_8_hard` | `rooms_mv_8` | Training levels (4,000) |
|---|---|---|---|
| Deaths | 93 of 256 | 64 of 244 | 452 |
| Enemy / hazard / fall | 77 / 16 / 0 | 59 / 5 / 0 | 376 / 76 / 0 |
| Enemy in view 4 decisions before | 77 of 77 | 59 of 59 | 376 of 376 |
| Enemy in view 16 decisions before | 72 | 58 | 355 |
| Planner wins the level from the spawn | 82 | 59 | not run |
| Recoverable 4 / 8 / 16 / 32 decisions back, on those | 76 / 78 / 74 / 69 | 58 / 58 / 57 / 53 | 409 at 8, 365 at 24 (all deaths) |

* **The network sees what kills it.** Every enemy death had the enemy in view at least 4 decisions earlier, and almost every one 16 decisions earlier. A wider view or a longer look-ahead would not help.
* **The deaths are mistakes made with time to spare.** On levels the planner solves, it still wins from 4 decisions before 93 % (`rooms_mv_8_hard`) and 98 % (`rooms_mv_8`) of the deaths, and from 32 decisions before 84 % and 90 %. The network is rarely trapped. It walks into an enemy it has seen, in a state that still has a way out.

#### DAgger on deaths

The same tool writes demonstrations (`--demos`): the network's own decisions up to the cut, then the planner's winning decisions from there. `label_from` marks the cut. `DemoReplay` replays the prefix to build the GRU memory along the network's own route, with `demo_action = -2`, which `rl.ppo` leaves out of every loss. Only the planner's decisions are labels.

`bc_anneal` played 4,000 training levels (seeds 3,002,000 to 3,005,999) and won 3,500 of them. Cuts at 8 and 24 decisions before each death gave 774 verified recovery demonstrations in 56 minutes with 8 workers. `dagger_s12` and `dagger_s13` follow the `bc_anneal` recipe with 2,252 demonstrations: the 1,478 routes plus the 774 recoveries (`runs/ppo_rooms_dagger_20261207/queue.sh`).

| Preset | `bc_anneal` s12 / s13 / s14 | `dagger` s12 / s13 | Same seed, s12 | Same seed, s13 |
|---|---|---|---|---|
| `rooms_mv_4` | 87.1 / 85.1 / 82.4 | 88.6 / 85.5 | +20/−16 | +18/−17 |
| `rooms_mv_8` | 71.3 / 66.8 / 71.3 | 73.8 / 68.4 | +37/−31 | +36/−32 |
| `rooms_mv_8_hard` | 62.9 / 56.6 / 64.8 | 60.2 / 64.5 | +32/−39 | **+47/−27 (p = 0.03)** |
| `rooms_var_8` | 94.7 / 98.8 / 98.8 | 98.8 / 96.3 | +11/−1 (p = 0.006) | +2/−8 |
| `rooms_8_max` | 90.6 / 91.4 / 92.6 | 93.4 / 91.8 | +18/−11 | +17/−16 |
| `rooms_mv_8`, respawn | 93.0 / 87.3 / 90.6 | 92.6 / 90.6 | +7/−8 | +14/−6 |
| `rooms_mv_8_hard`, respawn | 90.6 / 84.0 / 87.5 | 89.1 / 88.7 | +7/−11 | **+21/−9 (p = 0.04)** |

* **No clear gain.** Over the two seeds, DAgger is within 1 to 2 points of the mean of the three `bc_anneal` seeds everywhere. No difference against that mean is significant.
* **The seeds disagree.** Seed 13 gains 7.9 points on `rooms_mv_8_hard` over `bc_anneal_s13`, but that was the weakest `bc_anneal` seed. Seed 12 loses 2.7 points against its own.
* **The recoveries are a weak signal.** They are a third of the demonstrations, and their weight anneals to 0 at 10M steps like the routes'. They come from one round of `bc_anneal`'s mistakes, not from the student being trained.

**Second round** (`runs/ppo_rooms_dagger2_20261207/queue.sh`). Each round-1 network played the same 4,000 training levels:

* `dagger_s12` won 3,536 and died on 409. `dagger_s13` won 3,521 and died on 428. `bc_anneal` had died on 452.
* 91 % of these deaths were still recoverable from 8 decisions back.
* They gave 707 and 731 new recovery demonstrations.

`dagger2_s12` and `dagger2_s13` follow the same recipe from the same start. They imitate the routes, the round-1 recoveries and their own round-2 recoveries, drawn 0.4 / 0.3 / 0.3 with `--demo-bc-weights`: `load_demos` gives each demonstration a `draw` probability, and `DemoReplay` samples by it. Recoveries become 60 % of the replays instead of 34 %. Their prefixes carry no labels, so 61 % of the replayed steps are labelled, against 77 % in round 1. Recoveries become 52 % of the labels, against 28 %.

| Preset | `bc_anneal` s12 / s13 / s14 | Round 1 s12 / s13 | Round 2 s12 / s13 | Round 2 vs `bc_anneal` mean | Round 2 vs round 1 mean |
|---|---|---|---|---|---|
| `rooms_mv_4` | 87.1 / 85.1 / 82.4 | 88.6 / 85.5 | 85.5 / 85.5 | +0.7 | −1.6 |
| `rooms_mv_8` | 71.3 / 66.8 / 71.3 | 73.8 / 68.4 | 74.6 / 70.9 | +2.9 (p = 0.16) | +1.6 |
| `rooms_mv_8_hard` | 62.9 / 56.6 / 64.8 | 60.2 / 64.5 | 60.9 / 60.5 | −0.7 | −1.6 |
| `rooms_var_8` | 94.7 / 98.8 / 98.8 | 98.8 / 96.3 | 98.0 / 96.7 | −0.1 | −0.2 |
| `rooms_8_max` | 90.6 / 91.4 / 92.6 | 93.4 / 91.8 | 93.4 / 91.8 | +1.0 | 0.0 |
| `rooms_mv_4`, respawn | 94.9 / 94.1 / 93.3 | 96.1 / 95.3 | 97.3 / 96.5 | **+2.7** (p = 0.009) | +1.2 |
| `rooms_mv_8`, respawn | 93.0 / 87.3 / 90.6 | 92.6 / 90.6 | 96.3 / 95.1 | **+5.4** (p = 10⁻⁵) | **+4.1** (p = 5·10⁻⁴) |
| `rooms_mv_8_hard`, respawn | 90.6 / 84.0 / 87.5 | 89.1 / 88.7 | 93.0 / 91.8 | **+5.0** (p = 7·10⁻⁶) | **+3.5** (p = 5·10⁻⁴) |
| `rooms_8_max`, respawn | 97.3 / 96.1 / 95.3 | 97.3 / 95.7 | 97.3 / 98.8 | +1.8 (p = 0.02) | +1.6 |

* **With respawn, round 2 is the best network so far.** Both seeds beat every `bc_anneal` and round-1 seed on `rooms_mv_8` and `rooms_mv_8_hard`. Against the same seed's round-1 network they gain +11/−2 and +16/−5 maps on `rooms_mv_8`, and +12/−2 and +13/−5 on `rooms_mv_8_hard`.
* **It does not die less.** In plain play it loses the same maps to enemies: 97 deaths on `rooms_mv_8_hard` for each seed, against 78 to 97 for `bc_anneal`. With respawn it dies more per episode (1.37 and 1.44 on `rooms_mv_8_hard`, against 0.81 to 1.12). Its gain is in timeouts: 18 and 21 on `rooms_mv_8_hard` against 24 to 41, and 9 and 12 on `rooms_mv_8` against 17 to 31. It gets stuck less and goes on after a death. It does not avoid the death.
* **Why.** A recovery's labels are the planner's whole way to the win from the cut, a median of 112 decisions. Only the first few are about the enemy that killed the network; the rest are about moving through the remaining rooms. The imitation mostly teaches the network to finish from the states where it gets into trouble. To teach it to avoid deaths, the labels near the cut would have to weigh more, for example only the first 16 decisions after it.

#### A risk dial

`rl.risk_dial.RiskDial` draws a dial `d` from {0, ¼, ½, ¾, 1} at each reset. A death costs `3·d` more (`death_penalty`). The network sees `d` in slot 7 of the vector input, which `--no-goal-vector` leaves at zero, so the input size does not change. `dial_s12` follows the `bc_anneal` recipe trained with room respawn and time as the cost (`--room-respawn --step-penalty 0.001`, so a typical run of about 1,400 frames costs 1.4). It is evaluated with respawn at d = 0, ½ and 1 (`rl.expert_iteration evaluate --dial`).

Room respawn. Win %, then median frames on the maps every arm won (190 to 231 per preset), then deaths per episode:

| Preset | `bc_anneal` s12 | d = 0 | d = ½ | d = 1 |
|---|---|---|---|---|
| `rooms_mv_4` | 94.9 · 603 · 0.22 | 96.9 · 592 · 0.28 | 96.9 · 591 · 0.33 | 95.7 · 597 · 0.29 |
| `rooms_mv_8` | 93.0 · 1,358 · 0.62 | 93.9 · 1,330 · 0.81 | 91.4 · 1,320 · 0.90 | 92.2 · 1,312 · 0.75 |
| `rooms_mv_8_hard` | 90.6 · 1,410 · 1.12 | 91.8 · 1,392 · 1.07 | 91.0 · 1,384 · 1.01 | 90.6 · 1,408 · 0.99 |
| `rooms_var_8` | 96.7 · 1,248 · 0.03 | 99.2 · 1,229 · 0.02 | 98.8 · 1,220 · 0.02 | 98.8 · 1,231 · 0.03 |
| `rooms_8_max` | 97.3 · 1,326 · 0.42 | 98.8 · 1,312 · 0.08 | 96.9 · 1,324 · 0.10 | 96.5 · 1,316 · 0.13 |

* **The network ignores the dial.** At d = 0 it neither dies more nor finishes sooner than at d = 1. The differences between dial settings are within noise.
* **Time as the cost makes it slightly faster.** On the maps both won, `dial_s12` finishes before `bc_anneal` on 58 to 66 % of them on every mover preset and on `rooms_var_8` (sign tests p ≤ 0.02), except d = 1 on `rooms_mv_8_hard` (56 %, p = 0.1). That is 1 to 3 % fewer frames, and it wins as often or more.
* **Training with respawn costs a little in plain play.** At d = 1 with death ending the episode, it wins 81.2 % on `rooms_mv_4` against 87.1 % (+17/−32, p = 0.04), and 59.0 % on `rooms_mv_8_hard` against 62.9 % (not significant).
* **Why the dial does nothing.** The network's runs are already close to the planner's routes. The safe route and the fast one are nearly the same, so a death cost of 0 to 3 against a win worth 9 changes little that the network could learn. A dial that changes the best route would be needed, for example one that also scales the time cost.

#### Restarting from the first room

This is the rule chosen for the game, for a race against the clock. A death puts the player back at the spawn, alive and at rest, with the gem back in place and the exit closed. Only the clock keeps running: `step_count`, which also drives the movers. A death therefore never ends the episode. The only loss is running out of time, and the frames of a win include every failed attempt.

* **In the engine.** `game.rules.restart_keep_clock` saves the state, resets the game and loads the fresh state with the old `step_count` and RNG state. `GemEnv(respawn='start')` applies it through `rl.env.respawn_at_start`, and `game.replay.simulate(respawn='start')` replays a run under the same rule.
* **For evaluation.** `rl.expert_iteration evaluate --respawn start` counts the deaths through `info['respawned']`.
* **For training.** `rl.ppo --start-respawn` sets the same rule; it cannot be combined with `--room-respawn`.
* **The gem's reward is paid once.** `_had_gem` stays set after a restart, so a network cannot farm it by picking the gem up again.

None of the networks was trained with this rule. `runs/start_respawn_20261207/queue.sh` evaluates nine of them on the usual panel:

* `anneal10_hi` (seed 12), with no imitation;
* `bc_anneal` seeds 12 to 14;
* both DAgger rounds, seeds 12 and 13;
* `dial_s12`, at d = 1.

Win % with the restart rule:

| Preset | No imitation s12 | `bc_anneal` s12 / s13 / s14 | Round 1 s12 / s13 | Round 2 s12 / s13 | Dial, d = 1 |
|---|---|---|---|---|---|
| `rooms_mv_4` | 89.0 | 95.7 / 92.9 / 92.2 | 94.9 / 92.9 | 94.9 / 92.9 | 93.7 |
| `rooms_mv_8` | 76.2 | 82.8 / 77.0 / 81.6 | 86.1 / 80.7 | **89.3 / 84.4** | 79.5 |
| `rooms_mv_8_hard` | 62.1 | 75.8 / 71.5 / 72.7 | 78.9 / 77.7 | **82.4 / 78.9** | 72.7 |
| `rooms_var_8` | 98.4 | 96.3 / 98.8 / 98.8 | 99.2 / 96.7 | 98.4 / 98.0 | 98.4 |
| `rooms_8_max` | 95.7 | 94.9 / 92.6 / 93.8 | 97.3 / 94.5 | 97.3 / 98.0 | 92.2 |

* **The restart rule sits between plain play and room respawn.** On `rooms_mv_8_hard`, `bc_anneal` wins 72 to 76 %. That is against 57 to 65 % when a death ends the episode, and 84 to 91 % with room respawn.
* **Imitation helps most on the hard preset.** Each `bc_anneal` seed beats the network without imitation on `rooms_mv_8_hard`: +55/−20, +50/−26 and +54/−27 maps, p from 6·10⁻⁵ to 0.008.
* **Round 2 is the best network.** It beats `bc_anneal` with the same seed on:
  * `rooms_mv_8_hard`: +31/−14 and +39/−20 (p = 0.016 and 0.018);
  * `rooms_mv_8`: +28/−12 and +30/−15 (p = 0.017 and 0.036).

  Round 1 gains less: +31/−23 and +34/−18 on `rooms_mv_8_hard`. This matches room respawn, where round 2 was also best. In plain play it was no better.
* **Round 2 wins by running out of time less, not by dying less.** On `rooms_mv_8_hard` it dies 1.20 and 1.28 times per episode, against 0.87 and 1.07 for `bc_anneal` with the same seeds. But it times out on only 45 and 54 maps, against 62 and 73. Its recoveries taught it to finish from where it got into trouble, and a restart gives it the time to use that.
* **Its wins take slightly longer.** On the 109 `rooms_mv_8_hard` maps that seven of the networks all won (all but `bc_anneal_s14` and the dial network), the medians are:

  | Network | Median frames, s12 / s13 |
  |---|---|
  | Round 2 | 1,397 / 1,400 |
  | `bc_anneal` | 1,371 / 1,417 |
  | Round 1 | 1,355 / 1,378 |
  | No imitation (s12 only) | 1,406 |

  Every failed attempt counts toward these frames.
* **The dial network wins less.** At d = 1 it wins 72.7 % on `rooms_mv_8_hard` and 79.5 % on `rooms_mv_8`, below `bc_anneal_s12`. It was trained with room respawn, which puts a dying network back close to where it died. Under the restart rule, a death costs the whole run so far.
* **Where they get stuck.** 24 `rooms_mv_8_hard` maps are lost by all four of `anneal10_hi`, `bc_anneal` s12 to s14. On most of them every network stops in the same room. Images of four of them are in `research_notes/rooms/hard/`, drawn with each mover's path by `research_notes/rooms/render_hard.py`: a climb from a floor gap past a floor enemy, a lift timed against an enemy on the next ledge, a long vertical map.

  ![rooms_mv_8_hard seed 70000014: eight rooms with enemies (purple) and lifts (orange), each mover's path drawn as a line; the room where every network stops is outlined in red](../research_notes/rooms/hard/70000014_map.png)

**Training with the restart rule** (`runs/ppo_rooms_start_20261208/queue.sh`). Three networks:

* `start_s12` and `start_s13` follow round 2's recipe, start and demonstrations with `--start-respawn`. That is the only change.
* `ft_s12` is `dagger2_s12` trained 10M more steps with `--start-respawn`. It has no imitation and no safety labels.
* All three use 4 environment workers. The two 20M runs took 4 hours side by side, at about 1,500 steps per second each.

Restart rule. Win %, then deaths per episode, then median frames on the maps all six networks won. The last column is against round 2 with the same seed.

| Preset | `bc_anneal` s12 | Round 2 s12 / s13 | `ft_s12` | `start` s12 / s13 | vs round 2: `ft_s12`; `start` s12 / s13 |
|---|---|---|---|---|---|
| `rooms_mv_4` | 95.7 · 0.18 · 602 | 94.9 / 92.9 · 0.25 / 0.29 · 620 / 622 | 97.3 · 0.45 · 616 | 96.9 / 98.0 · 0.37 / 0.33 · 614 / 601 | +10/−4; +9/−4, **+13/−0** |
| `rooms_mv_8` | 82.8 · 0.64 · 1,334 | 89.3 / 84.4 · 0.60 / 0.69 · 1,364 / 1,383 | **94.7** · 0.98 · 1,328 | **94.7 / 93.4** · 1.03 / 0.98 · 1,332 / 1,304 | **+16/−3**; **+18/−5**, **+29/−7** |
| `rooms_mv_8_hard` | 75.8 · 1.07 · 1,388 | 82.4 / 78.9 · 1.20 / 1.28 · 1,463 / 1,442 | **89.8** · 1.94 · 1,354 | **86.7 / 89.8** · 1.93 / 1.37 · 1,439 / 1,374 | **+26/−7**; +21/−10, **+36/−8** |
| `rooms_var_8` | 96.3 · 0.03 · 1,246 | 98.4 / 98.0 · 0.01 / 0.02 · 1,244 / 1,265 | 98.4 · 0.01 · 1,250 | 97.5 / 98.8 · 0.01 / 0.03 · 1,245 / 1,228 | +3/−3; +3/−5, +4/−2 |
| `rooms_8_max` | 94.9 · 0.42 · 1,330 | 97.3 / 98.0 · 0.06 / 0.18 · 1,348 / 1,362 | 99.2 · 0.11 · 1,346 | 96.9 / 98.4 · 0.13 / 0.14 · 1,337 / 1,316 | +7/−2; +6/−7, +4/−3 |

Bold is p ≤ 0.011 (sign test). `start_s12` on `rooms_mv_8_hard` gives p = 0.07.

* **Training with the rule pays under the rule.** On `rooms_mv_8_hard`, `ft_s12` and `start_s13` win 89.8 %, and `start_s12` 86.7 %, against 82.4 and 78.9 % for round 2. That is close to the planner's 90.6 % in plain play, though the planner is not under this rule. On `rooms_mv_8` all three reach 93 to 95 %.
* **The fine-tune is the cheap way.** 10M steps from `dagger2_s12` gain as much as 20M steps of the whole recipe with the rule.
* **They die more, and win faster anyway.**
  * Deaths: on `rooms_mv_8_hard` `ft_s12` dies 1.94 times per episode, against 1.20 for `dagger2_s12`.
  * Speed: on the maps both win, it is faster on 123 of 202 (p = 0.002). The median of all six networks' common wins drops from 1,463 frames to 1,354.
  * Why: they play the rule. A death costs only the time back to it, so a quick attempt that sometimes dies beats a careful one. They have not learned to avoid enemies, only that dying is cheap.
* **No gain in plain play.**
  * `ft_s12` and `start_s13` match round 2 on win rate on every preset. `start_s12` loses 6.6 points on `rooms_mv_8_hard` (+29/−46, p = 0.06).
  * On the maps they win, they are faster than round 2 on `rooms_mv_8` and `rooms_mv_8_hard`: 58 to 66 % of maps, p ≤ 0.023 in five of six comparisons.

**Fresh maps: the final figure** (`runs/closing_20261208/queue.sh`). `ft_s12` was picked on the development panel, so its lead there could be partly luck of the draw. Two checks remove that:

* **Replication.** `ft_s13` is `dagger2_s13` fine-tuned the same way, with seed 13.
* **Fresh seeds.** Five networks play seeds 76000000 and up under the restart rule. No choice was ever made on those maps. The set is 256 maps per preset, and 512 on `rooms_mv_8` and `rooms_mv_8_hard`; 1,764 are buildable.

Win %, then deaths per episode. Median frames below are on the 1,412 maps all five won.

| Preset | `bc_anneal` s12 | Round 2 s12 / s13 | Fine-tune s12 / s13 | Fine-tune s12 vs round 2 s12; s13 vs s13 |
|---|---|---|---|---|
| `rooms_mv_4` | 94.1 · 0.20 | 96.5 / 95.3 · 0.17 / 0.16 | **98.4 / 98.0** · 0.38 / 0.37 | +8/−3; +9/−2 |
| `rooms_mv_8` | 87.0 · 0.57 | 92.9 / 89.1 · 0.45 / 0.52 | **96.8 / 94.9** · 0.93 / 0.91 | **+28/−9**; **+40/−11** |
| `rooms_mv_8_hard` | 79.1 · 0.94 | 81.1 / 81.2 · 1.12 / 1.11 | **91.6 / 92.4** · 1.64 / 1.57 | **+70/−16**; **+77/−20** |
| `rooms_var_8` | 98.8 · 0.02 | 98.4 / 100 · 0.02 / 0.00 | 98.4 / 99.2 · 0.02 / 0.02 | +3/−3; +0/−2 |
| `rooms_8_max` | 96.9 · 0.16 | 96.9 / 98.8 · 0.10 / 0.05 | 98.4 / 98.0 · 0.23 / 0.10 | +7/−3; +2/−4 |
| All 1,764 | 88.8 | 91.3 / 90.6 | **96.0 / 95.7** | **+116/−34**; **+128/−39** |

Bold is p ≤ 0.003 (sign test). On all maps, `ft_s12` beats `bc_anneal` by +152/−26.

* **The lead holds on fresh maps, and grows on the hardest preset.** On `rooms_mv_8_hard` it is 10 to 11 points over round 2 (p < 10⁻⁸), against 7 on the development panel.
* **It replicates.** `ft_s13` gains as much over its own parent, and the two seeds tie: +50/−45 for s12 on all maps, +24/−28 on `rooms_mv_8_hard`. On the development panel `ft_s13` also matches `ft_s12`: 95.3 against 95.9 % with the rule, 80.7 against 80.2 % in plain play, with no preset significant.
* **The ladder is clean.** Imitation alone wins 88.8 %, DAgger on deaths 91 %, and the fine-tune with the rule 96 %.
* **Speed is unchanged and deaths are up.** The median frames of common wins are within 2 % across all five networks, for example 1,410 to 1,438 on `rooms_mv_8_hard`. The fine-tunes die 1.6 times per episode there, against 1.1. On `rooms_var_8` and `rooms_8_max` every network is at 97 to 100 %, so there is nothing to gain.

`ft_s12` is the network to race against. The dashboard's Research tab shows these maps as the panel "Mapas nuevos con reinicio".

### Training throughput

A profile of PPO on `v2_huge` showed most of the wall time going to level generation: a `v2_huge` level takes about two seconds to generate, and with `--num-levels 0` every reset generates one. Three changes remove that and other overheads without changing what is learned (a 20-update run gives the same returns to the last digit):

* `pcg/level_cache.py` builds a seed range of levels once, in parallel, as zlib-compressed JSON (about 2 KB per huge level), and `CachedLevelDistribution` serves exactly the seeds, levels and refs of `LevelDistribution`. `rl.ppo --level-cache FILE` uses it for the training levels (`--start-seed`/`--num-levels` must fall inside the cache).
* `rl/vec.py` builds environments without importing PyTorch; `--env-workers K` steps the training environments in `K` processes, each running its share with a `SyncVectorEnv`. Results are identical to one in-process vector env, with the same seeding (`tests/test_rl_vec.py`).
* The rollout makes one device-to-host copy per step instead of three, and the action distribution skips argument validation.

In practice, with two 32-environment runs side by side (6 workers each), each run sustains about 2,100 steps/s, or 1,850 with demonstration starts. That is about 4,000 steps/s for the machine, against 1,300 for one run before. The first hundred updates run faster (4,000–7,000 steps/s) and are not representative.

The `sps` column is cumulative and includes in-training evaluations. With `--eval-every 200`, those evaluations took most of the wall time. Each one plays 32 training and 32 held-out `v2_huge` episodes in one in-process vector env, and the held-out levels are generated on the spot. With `--eval-every 1000`, two runs side by side sustain about 3,400 steps/s each, or 6,800 for the machine, against 2,100 with evaluations every 200 updates. Run 20M steps with `--eval-every 1000` or more, and judge the model on the evaluation panels afterwards.

What remains per step is the round trip to the GPU (about 3.5 ms for a batch of 32 on MPS) and the Python engine (about 0.25 ms per environment and decision).

## Not yet

Independent pretraining seeds for the transfer experiment, pixel-based training, level editing for curricula (ACCEL-style `mutate`), and packaging as an installable library. On room chains: fewer deaths under the restart rule, and human race times against `ft_s12` ([Racing the network](race.md)).
