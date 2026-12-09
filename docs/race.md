# Race against the network

A dashboard page (**Carrera**, `#/race`) where you play a room-chain map while the network plays the same map next to you as a translucent **ghost**. The score is time, and every race is kept, so the two can be compared on the same maps.

```bash
python -m pip install -r requirements-dashboard.txt          # includes wsproto (WebSocket)
python -m rl.ghosts --model runs/<run> --model-id <id> \
    --presets rooms_mv_4,rooms_mv_8,rooms_mv_8_hard,rooms_var_8,rooms_8_max --num 50 --workers 6
python -m dashboard                                          # then open #/race
```

## Contents

- [Rules](#rules)
- [Playing](#playing)
- [How it works](#how-it-works)
- [The pool of maps and ghosts](#the-pool-of-maps-and-ghosts)
- [Modes and statistics](#modes-and-statistics)
- [HTTP and WebSocket API](#http-and-websocket-api)
- [Data formats](#data-formats)
- [What is not equal between the two](#what-is-not-equal-between-the-two)
- [Limitations](#limitations)

## Rules

- You and the network play the same level from the spawn, with the same time limit.
- The goal is the level's own: take the gem (and, if the level asks, return through the door).
- **A death restarts the level against the same clock**: you go back to the spawn, the gem goes back to its place and the exit closes; enemies and lifts keep moving.
- **Time is engine frames** (60 per second), never wall-clock time. Lag changes how the game feels, not the score.
- If only one of you finishes, that one wins; if both do, fewer frames win; equal frames are a tie.
- There is **no pause**. `Esc`, leaving the window or changing tab abandons the race, which counts as an attempt.

## Playing

Pick a name, a mode, a preset (or **Mezcla**, which rotates between presets) and a ghost, then **Jugar**. Keys: arrows or `A`/`D` to move; `Space`, `W` or `↑` to jump. They can be rebound on the same page (stored in the browser). Opposite directions cancel out, and the keyboard's auto-repeat is ignored.

The view is the game's own 240×160 view of the room you are in. The **minimap** shows the chain of rooms and where each of you is. The HUD shows the clock, each side's room and deaths, and a **split** each time you enter a room for the first time (green if you are ahead of the ghost, red if behind). The result screen has the split table and a replay with both trajectories.

## How it works

```
rl.ghosts (PyTorch, beforehand)  ──►  runs/race/{levels, ghosts, models.json}
browser ── keys held ──►  dashboard (game.Game at 60 Hz, no PyTorch)  ── frames ──►  browser
                                   └──►  runs/race/{human, rows}
```

- The **server owns the game**. The browser has no physics: it sends the keys currently held and draws the frames it receives. Each tick applies the latest key state (`game.actions.keys_to_action`, as `play.py` does).
- The ghost is not a video: it is the network's decisions, re-simulated by the engine when the race starts and drawn at the same frame number as you, so enemies and lifts are in the same place for both.
- The restart rule lives in `game.rules.restart_keep_clock`, shared by training (`rl.env`, `respawn='start'`), replays (`game.replay.simulate(respawn='start')`) and the race.
- When a race ends, the server **re-simulates your actions** with the engine and compares result, frames, deaths, gem and room times. Only then is it saved with `verified: true`. A mismatch is a bug: the race is kept with `verified: false` and left out of the statistics.
- If the 60 Hz loop falls behind by a frame or more, no frame is skipped and none is rushed: the schedule restarts from now and the frames missed are counted in `late_steps`.

## The pool of maps and ghosts

Generating a hard map takes tens of seconds, so maps are prepared beforehand. The pool of a ghost is every `(preset, seed)` with a cached level and a **verified** ghost; the server reads it from disk and has no state of its own.

```bash
python -m rl.ghosts --model-id ft_s12 --panel rooms_mv_8_hard:77000000:200 --workers 6
```

- A ghost is the same episode as the model's `rl.expert_iteration evaluate --respawn start` row for that map (sampled at temperature 1 with the same random stream).
- Each ghost is checked by re-simulating it with the engine alone; one that does not match is written with `verified: false` and never served.
- It is resumable: existing files are not computed again. Maps the generator cannot build are listed in `unbuildable.jsonl`.
- A level whose content no longer matches its hash is not served and is noted in `rejected.jsonl`.
- Chains longer than 8 rooms (`rooms_15_max`) are marked `ood`: longer than anything the network trained on.
- The same command runs as the dashboard job `race-pool`; the page offers it when a preset has fewer than 10 unplayed maps.

| Seeds | Use |
| --- | --- |
| 3 000 000 – 3 007 999 | training: **never playable** |
| 70 000 000 + | development panels: playable in *Libre* only |
| 76 000 000 + | fresh evaluation maps: playable in *Libre* only |
| **77 000 000 +** | **the human pool**: never used to train or to choose a network |

## Modes and statistics

| Mode | Maps |
| --- | --- |
| **Muestreo** | the next unplayed pool map in seed order; you cannot choose it. It can be skipped, and the skip is recorded |
| **Libre** | any preset and seed of the pool, or a random one |
| **Repetir** | a map already played or skipped, as attempt 2, 3, … |

A map played in *Libre* has been seen, so *Muestreo* will not serve it again.

`#/race/stats` filters by player, mode, ghost and first attempt (on by default: both sides see the map for the first time). Per preset it shows maps played, abandoned and skipped; the share completed by you and by the network on those maps with Wilson intervals; median frames of each; the head-to-head record with an exact sign test; and the median time difference on maps both completed, with its own sign test. A histogram of the differences and your time per attempt on repeated maps complete the page. CSV and JSON exports respect the filters.

## HTTP and WebSocket API

| Route | Returns |
| --- | --- |
| `GET /api/race/models` | ghost networks, with verified ghosts per preset |
| `GET /api/race/pool?model_id&preset&player` | counts per preset; with `preset`, every map, why it is not playable and your attempts |
| `GET /api/race/next?player&preset&model_id` | the next map of *Muestreo* |
| `POST /api/race/skip` | records a skip of the next map `{player, preset, seed, model_id}` |
| `GET /api/race/races?player&mode&model_id&preset&result&first_only` | races without actions |
| `GET /api/race/races/{race_id}` | one race with its actions |
| `GET /api/race/races/{race_id}/trajectory?cam=none\|follow` | its re-simulated trajectory |
| `GET /api/race/stats?player&mode&model_id&first_only` | the aggregates of the statistics page |
| `GET /api/race/export.csv`, `export.json` | the filtered races |
| `WS /api/race/play` | one race |

The replay player also serves `_race/<race_id>` and `_ghost/<model_id>~<preset>~<seed>`.

**WebSocket.** It needs a loopback `Host`, an `Origin` equal to it and the page's token, sent as the subprotocol `token.<token>` (offer `gtg` too, which the server echoes) or as `X-Dashboard-Token`. At most two races run at once.

| Direction | Messages |
| --- | --- |
| client → server | `start {preset, seed, model_id, mode, player}` · `keys {seq, left, right, jump}` on every change and at least every 100 ms · `ping {t}` · `abort` |
| server → client | `ready {race_id, attempt, level, ghost: {trajectory, room_frames, outcome, frames, deaths}, frame}` · `countdown {n}` · `frame {step, x, y, flags, deaths, room, cam, keys_seq, split?, died?}` · `pong {t}` · `end {result, frames, deaths, head_to_head, delta_frames, verified, race_id, …}` · `error {code, detail}` |

Messages are compressed (`permessage-deflate`). Five seconds without any client message ends the race as abandoned.

## Data formats

Everything is under `runs/race/` (not listed as a run).

| Path | Content |
| --- | --- |
| `models.json` | `{"default": id, "models": [{id, label, path, added}]}`; yours to edit, entries are never overwritten |
| `levels/<sha256>.json` | the level, with its `preset` and `seed` |
| `ghosts/<model_id>/<preset>_<seed>.json` | `level_hash`, `actions` (run-length encoded), `frame_skip`, `respawn`, `outcome`, `frames`, `deaths`, `gem_frame`, `room_frames`, `rooms`, `verified`, `git_commit` |
| `human/<player>/<race_id>.json` | the race: map, ghost summary, `mode`, `attempt`, `result` (`won`, `timeout`, `abandoned`, `skipped`), `frames`, `deaths`, `room_frames`, `actions` (`frame_skip` 1), `head_to_head`, `delta_frames`, `verified`, `late_steps`, round-trip and tick times |
| `human/<player>/index.jsonl` | one line per change of a race, without actions; the last line of a race wins |
| `rows/<player>/<preset>_<seed>.json` | each finished, verified **first** attempt as an evaluation row, so the Research page can compare you with agents |

To compare yourself with agents on the Research page, add an agent to a panel of `runs/research.json` whose seeds are in the human pool (only the maps you finished on your first attempt have a row):

```json
{"id": "human", "label": "Humano (primer intento)", "kind": "human", "panel": "<panel>",
 "path": "race/rows/<player>/{preset}_{seed}.json"}
```

Player names are stored in lower case. A race is written as abandoned the moment it starts, so it counts as an attempt even if the server dies.

## What is not equal between the two

State these when comparing:

- **Decision rate**: you decide every frame (60 per second); the network every 4 frames (15 per second), as it was trained.
- **View**: you see the whole room; the network sees a local window with the enemies now and shortly ahead, plus its memory.
- **One ghost per map**: the sample from the evaluation seed, not the network's best of several tries.

## Limitations

- Keyboard only (no gamepad).
- Two key changes inside one frame (under 17 ms) apply only the last one.
- `rooms_15_max` is supported but not part of the recommended pool or of *Mezcla*.
- The statistics treat maps as independent; with several players pooled, the same map counts once per player.
