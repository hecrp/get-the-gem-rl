# Procedural generation (`pcg/`)

The generator produces levels that are **winnable by construction**, from one screen up to 1920×1280 pixels, with a stable seed → level mapping. It uses only the standard library and the engine.

```python
from pcg import PRESETS, GenConfig, LevelDistribution, generate_level

level = generate_level(seed=7, config=GenConfig(cols=90, rows=40, difficulty=0.7))
train = LevelDistribution(PRESETS["small"], start_seed=0, num_levels=500)
test = LevelDistribution(PRESETS["small"], start_seed=1_000_000, num_levels=1000)
```

## How it works

The generator builds the **critical path first** on a grid of one-screen rooms (the Spelunky idea), then adds floor, hazards and distractor platforms:

```text
1 layout (room tree by DFS + anchors) → 2 critical path (reversible ledges)
→ 3 floor + hazards → 4 distractors → 5 emit v3 tiles + metadata
```

- Which jumps are possible is not computed from geometry but **measured by simulating the real engine** (see [`JumpTable`](#jumptable)). The width of each jump's take-off window is used as a difficulty metric.
- The path to the gem and back to the door is always reversible and the floor under it is kept intact (pits only open elsewhere), so no living state is ever unwinnable.
- Each stage draws from its own **substream** (`substream(seed, attempt, "layout" / "path" / …)`), so editing one stage does not shift the others. The whole pipeline uses integer arithmetic.
- An attempt that cannot build a level raises `GenFail` and is retried with `attempt + 1`. After `max_attempts` failures it raises `GenerationError`. With `config.verify`, the guided solver also checks the level and `GenerationError` is raised if it is unsolvable.

### Stable identity

`(GENERATOR_VERSION, seed, config)` always yields the same level on any machine and Python version, thanks to its own SplitMix64 PRNG (one stream per stage, integer arithmetic only). Golden-hash tests pin the output. `GENERATOR_VERSION` is currently `1`; any change that alters the output for some seed must increment it.

### Seed convention

`[0, 10⁶)` for training, `[10⁶, 2·10⁶)` for testing.

## `generate_level`

```python
def generate_level(seed: int, config: GenConfig = GenConfig(),
                   physics: PhysicsConfig | None = None) -> Level:
```

Returns a v3 (tiles) `Level` that is always winnable. See [Levels](levels.md) for the format and the `metadata` the generator writes.

## `GenConfig`

A frozen dataclass.

| Field | Default | Constraint (`ValueError`) |
| --- | --- | --- |
| `cols` | `60` | positive multiple of 30 |
| `rows` | `40` | positive multiple of 20 |
| `difficulty` | `0.5` | `0.0 ≤ d ≤ 1.0` |
| `floor_pits` | `True` | — |
| `ledge_spikes` | `True` | — |
| `distractors` | `True` | — |
| `win_condition` | `"exit_with_gem"` | `"exit_with_gem"` or `"gem"` |
| `max_attempts` | `20` | integer `>= 1` |
| `verify` | `False` | force verification by the solver |

## Presets

```python
PRESETS = {
    'tiny':  GenConfig(cols=30, rows=20, difficulty=0.2),
    'small': GenConfig(cols=60, rows=40),
    'wide':  GenConfig(cols=90, rows=20),
    'tall':  GenConfig(cols=30, rows=60),
    'large': GenConfig(cols=120, rows=80),
    'huge':  GenConfig(cols=240, rows=160, difficulty=0.7),
}
```

| Preset | cols×rows | Size (px) | Difficulty |
| --- | --- | --- | --- |
| `tiny` | 30×20 | 240×160 | 0.2 |
| `small` | 60×40 | 480×320 | 0.5 |
| `wide` | 90×20 | 720×160 | 0.5 |
| `tall` | 30×60 | 240×480 | 0.5 |
| `large` | 120×80 | 960×640 | 0.5 |
| `huge` | 240×160 | 1920×1280 | 0.7 |

## Generator v2 (`pcg/generator_v2.py`)

Version 1 stays unchanged: every v1 level keeps its identity, and `PRESETS` holds only v1 configs. Version 2 is a copy of the v1 pipeline with more knobs, and a *space* of configurations from which every seed draws its own.

`GenConfigV2` has every `GenConfig` field plus:

| Field | Default | Effect |
| --- | --- | --- |
| `ledge_w` | `None` | `(min, max)` ledge width in tiles; `None` derives it from `difficulty` as in v1 |
| `hazards` | `None` | hazard density in `[0, 1]`; `None` uses `difficulty` as in v1 |
| `branches` | `0.0` | dead-end branches per path ledge, each a chain of `branch_len` ledges |
| `branch_len` | `(2, 5)` | ledges per branch |
| `thick` | `0.0` | probability that a ledge becomes a block 2 to 4 tiles deep |
| `start` | `"floor"` | `"ledge"`: spawn and door on a wide ledge in any room, so the gem can lie below |
| `door` | `"spawn"` | `"route"`: the door sits on a ledge partway along the route (spawn → gem → door) |
| `floor_return` | `False` | ledge start: a chain of ledges from the floor of the world back up to the route |

`VariedSpace` draws a `GenConfigV2` per seed from its own substream: size (from `sizes`), difficulty, hazard density, branches, thickness, ledge widths, start and door placement. When a draw cannot be laid out after `max_attempts`, the seed draws again deterministically, and `metadata.generator.redraw` records which draw it kept.

`VariedSpace.variant(seed, **override)` builds the level of `seed` with some knobs of its kept draw replaced, for example `start='floor'`; everything else is as drawn, and an override equal to the drawn value gives the same level. `rl/ladder.py` uses it to measure what each knob costs a policy, map by map.

Reversibility covers the critical path, not the floor of the world. With `start='ledge'` the floor is off the route, and the lowest ledges over it can be higher than a jump (about 40 px). A player who drops to the floor stays alive and cannot get back. On 104 of 138 ledge-start `v2_huge` panel maps, the gem cannot be reached from the floor.

`floor_return=True` (on `GenConfigV2` and `VariedSpace`, off by default) fixes that. After the critical path, it grows a chain of reversible ledges down from a path ledge until one is within a jump of the floor, keeps a take-off strip beside it clear, and keeps the floor under both free of pits and spikes. The chain is in `metadata.floor_return`. With the knob off, nothing changes: the field is left out of the config dict and levels keep their hashes.

```python
PRESETS_V2 = {
    'v2_large': VariedSpace(sizes=((120, 80),)),
    'v2_huge':  VariedSpace(sizes=((240, 160),)),
    'v2_mixed': VariedSpace(sizes=V2_SIZES),   # nine sizes from 120x80 to 240x160, tall and wide
    'v2_30x20': VariedSpace(sizes=((30, 20),)),   # one screen; also v2_60x40, v2_90x60 (size ladder)
    'v2_huge_easy': VariedSpace(sizes=((240, 160),), hazards=(0, 0), branches=(0, 0), thick=(0, 0),
                                start_ledge=0.0, door_route=0.0),  # the all-easy rung of rl.ladder
}
ALL_PRESETS = {**PRESETS, **PRESETS_V2, **PRESETS_ROOMS}   # what rl.ppo's --preset accepts
```

`LevelDistribution` accepts either kind of config. A v2 level's ref is `{"kind": "pcg_v2", "preset", "seed", "config", "generator_version": 2}`, and `resolve_ref_v2(ref)` (also `rl.rollout.resolve_ref`) rebuilds the level. Its metadata keeps the drawn config, `waypoints` (the route, as in v1), `branches`, `door_waypoint` (0 when the door is next to the spawn) and extra `stats`.

Every addition goes through the same placement checks as v1 ledges: free air and unreserved jump corridors. The guided solver solved every level in the sample checked when v2 was added (see `tests/test_pcg_generator_v2.py`). A `v2_huge` level takes about 0.5 to 1 s to generate, against about 0.15 s for v1 `huge`.

## Room chains (`pcg/rooms.py`)

A v2 level is one big open space, with rooms only as a virtual grid: a player can go anywhere and get lost. A room chain is built like a platformer level instead. Screen-sized rooms (30×20 tiles by default) are enclosed by walls and joined in a line that goes right or up. Each room has exactly one way in and one way out, and the gem is at the top of the last room.

```python
from pcg import RoomsConfig, PRESETS_ROOMS
level = RoomsConfig(rooms=6, difficulty=0.5, hazards=0.3).generate(seed=3)
level = PRESETS_ROOMS['rooms_4'].generate(7)   # also rooms_1, rooms_8
level = PRESETS_ROOMS['rooms_train'].generate(7)   # RoomsSpace: 1-8 rooms drawn per seed
```

![Eight rooms at difficulty 0.8 and hazards 0.7; spawn in blue, gem in green, spikes in red](../research_notes/rooms/example_hard.png)

| Field | Default | Effect |
| --- | --- | --- |
| `rooms` | `6` | rooms in the chain; at 30×20 at most 15 fit in the 1920×1280 world |
| `room_w`, `room_h` | `30`, `20` | room size in tiles, walls included (at least 20×16) |
| `difficulty` | `0.5` | take-off windows and ledge widths as in v1, and how high doorways sit |
| `hazards` | `0.3` | spikes on climb ledges and on room floors; `0` = none |
| `up` | `0.5` | probability that the next room is above rather than to the right |
| `distractors` | `True` | dead-end ledges off the climb |
| `win_condition` | `"gem"` | `"exit_with_gem"` puts a door beside the gem |
| `max_attempts`, `room_tries` | `12`, `8` | attempts at the whole level, rebuilds of one room within an attempt |
| `clock` | `1.0` | multiplies the estimated step limit; the layout is unchanged, and at `1.0` it is left out of the config so earlier refs and hashes hold |

`RoomsSpace(rooms=(lo, hi), difficulty=(lo, hi), hazards=(lo, hi), up, clock, win_condition)` is a distribution of these configs: each seed draws its own from a substream of the seed, uniformly within the ranges, so one preset mixes short and long chains. Its refs carry `{"type": "space", ...}` as `config`. The training preset `rooms_train` draws 1 to 8 rooms with the clock ×2; `rooms_1`, `rooms_4` and `rooms_8` are fixed evaluation presets, and `rooms_12` and `rooms_8_hard` (difficulty 0.8, hazards 0.7) are harder ones. `rooms_15` is the longest chain that fits the world size limit (8 rooms across, 8 up), and `rooms_8_max` and `rooms_15_max` set difficulty and hazards to 1. `rooms_train_hard` draws 1 to 15 rooms, difficulty 0.5–1 and hazards 0.3–1 with the clock ×1.5. Generation can fail: 2 of the first 256 `rooms_12` seeds from 70,000,000 give no level within `max_attempts`, and 2 of 24 `rooms_15` seeds in a probe. A 15-room level takes 5 to 20 s to generate, up to 90 s, so training uses a level cache.

How a level is built:

1. **Chain.** A walk of right and up steps within the world size. Cells off the chain are solid, so the world is the rooms and nothing else.
2. **Transitions.** A right exit is a 3-tile doorway in the shared wall, its sill some tiles above the floor (higher with `difficulty`), with a porch ledge on each side. An up exit is a 4-tile hole in the floor of the room above, over a ledge from which that floor is 4 tiles up; the ceiling over the ledge is cut back so the jump has room.
3. **Climb.** In each room, a chain of reversible ledges grows from a stretch of the floor to the exit ledge (or, in the last room, to a high point under the gem), with the same jump table and placement checks as v1 and v2. Then come distractor ledges, spikes on wide climb ledges, and floor spikes away from landing zones.
4. **Check.** Each room is simulated: a best-first search over whole decisions (`pcg.rooms.reachable`) must get from the room's entry to standing in the next room, or to the gem. A room that fails is rebuilt from its next substream. Whole levels were also searched end to end: 96 of 96 levels were winnable for each config tried (6 rooms at default, easy and hard settings; 10 easy rooms; 1 room).

Every ledge can be walked off, and the floor of every room leads to the climb, so a living player can always get back on route. The world is enclosed, so deaths are spikes, never falls. `metadata.rooms` lists each room's `box` (`[col, row, w, h]`), `exit` and `entry` (pixel position of the arrival point: left edge and feet). The checkpoint rule uses them: `rl.env.GemEnv(respawn='room')` (`--room-respawn` in `rl.ppo`, `--respawn room` in `rl.expert_iteration evaluate`) turns a death into a respawn at the entry of the room the player died in (`rl.env.room_of`, `respawn_in_room`), at rest, keeping the gem and the clock. `metadata.waypoints` holds each room's climb.

#### Rooms of varying size

With `min_w` and `min_h` set, every room still owns one screen-sized cell of the grid (`room_w` x `room_h`, 30x20 tiles by default, which is the camera's 240x160 view), but its walls enclose a smaller box drawn per room in `[min_w, room_w] x [min_h, room_h]`. The rest of the cell is solid rock. `metadata.rooms[i].cell` gives the cell and `metadata.rooms[i].box` the box, and `metadata.dark` lists, as merged `[x, y, w, h]` rectangles in pixels, the solid tiles with no open tile among their 8 neighbours, which the renderers (pygame and the dashboard) paint black. A `right` exit becomes a doorway with a short corridor through the rock between the two boxes. An `up` exit needs the boxes to touch, so the lower room sits at the top of its cell and the upper one at the bottom, with enough shared columns for the hole. A room entered from below is at least `UP_ENTRY_W` (24) tiles wide, because the hole and its landing zone take about 13 floor columns. Boxes are at least `MIN_W` x `MIN_H` (18x12).

![Eight rooms of varying size as the game draws them: dark rock around each box, corridors between doorways](../research_notes/rooms/example_varying.png)

Generation is room by room: the next room's box is drawn, linked (doorway or hole) and the current room is built and checked by simulation. A room that cannot be built redraws only the next box (`BOX_TRIES`, 6), not the whole chain. In this mode the jump onto an exit ledge needs clearance only up to the ceiling, and the climb starts on real floor, never over the hole of a room entered from below. Fixed-size layouts keep their exact levels (a test pins one hash). In a probe of 32 seeds each, 8 rooms built 31 (`rooms_var_8`) and 32 (`rooms_var_8_hard`), with a median of 5 to 6 s per level; 15 rooms built only 12 to 14 of 32 at a median of about 21 s, so long chains of varying size are not yet practical. Two things made generation about four times faster: the level memoises its broad-phase queries, and this mode skips the exact (per-pixel) retry of the simulated check, which rescued no room in a probe (0 of 27). Fixed sizes keep the retry, so their levels do not change.

Presets: `rooms_var_4`, `rooms_var_8`, `rooms_var_8_hard` (difficulty 0.8, hazards 0.7) and the training space `rooms_var_train` (1 to 8 rooms, difficulty 0.5–1, hazards 0.3–1, clock ×1.5).

#### Enemies and lifts

`enemies` and `lifts` (both in `[0, 1]`, default `0`) add [movers](engine.md#movers) to each room after it is built, before its simulated check:

* **Enemies** (8×8 px) patrol a stretch of floor with clear space above (each stretch with probability `enemies`) or the top of a climb ledge at least 5 tiles wide without spikes (probability `enemies / 2`), at most `1 + round(2 * enemies)` per room, at ½ px per step, or 1 px with probability `difficulty`. Never on the exit ledge, and never near the room's entry or on the floor kept clear around it.
* **Lifts** (24×6 px) rise and fall beside a climb ledge (the exit ledge first), with their top stop level with it, at ½ px per step, one per room with probability `lifts`, where a free column of the needed height exists. A one-way lift can never block a route, so it is only ever a shortcut.

The check simulates the movers from step 0. Every round trip divides `MOVER_PERIOD` (384 steps) and a player can always wait safely at a room's entry, so a player arriving at any time can wait until the movers are where the check saw them: every level stays winnable. The search tells landings apart by position and by which quarter of the movers' common period they happen in. If neither of two placements passes, the room keeps its layout without movers. The step limit adds one full wait per room with movers. `metadata.stats` counts `enemies` and `lifts`, and the knobs are left out of the config at `0`, so earlier refs and hashes hold.

Presets: `rooms_mv_4` and `rooms_mv_8` (enemies and lifts 0.5), `rooms_mv_8_hard` (difficulty 0.8, hazards 0.7, enemies 1, lifts 0.5), and the training space `rooms_mv_train` (1 to 8 rooms of varying size, difficulty 0.5–1, hazards 0.3–1, enemies and lifts 0–1, clock ×1.5). In a probe of 16 levels of 4 rooms (difficulty 0.7, hazards 0.5, enemies and lifts 0.7), all 16 built, at a median of 1.3 s, with about 4 enemies and 1 lift per level.

![Eight rooms with enemies (purple) and a lift (orange top) as the game draws them](../research_notes/rooms/example_movers.png)

The camera of every room-chain level, fixed or varying, stays on the screen cell of the room the player is in and jumps to the next one at the cell boundary (`game.camera.room_viewport`, used by `game.camera.viewport`, `Game.get_viewport`, the pygame FOLLOW view and the dashboard's follow camera). Other levels keep the follow camera. The grid observations of `rl.env` do not use the camera.

A level of 6 rooms takes a median of about 1.6 s to generate, most of it in the simulated check. A ref is `{"kind": "pcg_rooms", "preset", "seed", "config", "generator_version": 1}` (`resolve_ref_rooms`, also `rl.rollout.resolve_ref`). `research_notes/rooms/render.py` draws example levels to PNG.

## `LevelDistribution` and `LevelPack`

```python
class LevelDistribution:
    def __init__(self, config, start_seed=0, num_levels=0, cache_size=256): ...
    def __len__(self) -> int: ...
    def get(self, index: int): ...        # seed = start_seed + index; LRU cache
    def sample(self, rng): ...            # draws only from the caller's RNG
```

- `num_levels=0` means **unbounded** (63-bit seeds); `num_levels > 0` is the finite range `[start_seed, start_seed + num_levels)`.
- `get(index)` is deterministic and caches by seed with an LRU of `cache_size`. `sample(rng)` consumes **only** the caller's RNG (Procgen style); it knows nothing about episodes or rewards. It accepts a `random.Random` (`randrange` / `getrandbits`) or a NumPy generator (`integers`).
- `start_seed` and `num_levels` must be integers `>= 0`; `get` out of range on a finite set raises `IndexError`.

```python
class LevelPack:
    def __init__(self, path): ...         # path to a JSONL built by build_level_pack
    def __len__(self) -> int: ...
    def get(self, index: int): ...        # Level.from_dict of that line
    def sample(self, rng): ...            # randrange(len) or integers(0, len)
```

`LevelPack` has the same `sample` / `get` / `len` interface and loads lazily on first access.

## `JumpTable`

```python
@dataclass(frozen=True)
class JumpTable:
    window: dict[tuple[int, int], int]      # (g, d) -> number of take-off frames that land
    walkoff: dict[tuple[int, int], bool]    # (g, d) -> walking off the edge lands
def build_jump_table(physics: PhysicsConfig | None = None) -> JumpTable:
```

The generator does not hard-code "gap ≤ 5 tiles, rise ≤ 4". It **measures** real reachability by simulating a micro-world with `game.Game` (a 20-tile source ledge on row 30, a 3-tile target ledge) for each `(g, d)` with `g ∈ [0, 6]` and `d ∈ [-8, 5]`. `window[(g, d)]` is the number of take-off frames (including `-1`, walking off) that land on the target: a direct measure of execution difficulty (Compton & Mateas, 2006).

`build_jump_table` is cached per `PhysicsConfig`; if the physics change it is recomputed. The first call costs about 2 s and is amortised afterwards.

## Metrics

```python
def metrics(level: Level) -> LevelMetrics:
```

`LevelMetrics` (frozen) holds `path_ledges`, `rooms_on_path`, `min_window` and `mean_window` (copied from `metadata.stats`), plus `linearity`, `leniency`, `density` and `backtrack_ratio`, derived from the tiles and waypoints. They are computed in pure Python, without NumPy, so all of `pcg/` stays standard-library only. `tools/pcg_report.py` summarises their distribution with `statistics`.

## Other API

```python
def level_to_dict(level: Level) -> dict:   # canonical JSON with stable key order
class GenFail(Exception): ...              # internal: an attempt produced no valid level
class GenerationError(Exception): ...      # public: max_attempts exhausted or verification failed
```

Minimal example:

```python
from pcg import generate_level, PRESETS, LevelDistribution
from game import Game

level = generate_level(0, PRESETS['small'])          # v3 level, seed 0
game = Game(level)                                   # max_steps resolved from the level
state = game.reset()
result = game.step(2)                                # RIGHT

dist = LevelDistribution(PRESETS['small'], start_seed=0, num_levels=500)
train_level = dist.get(17)                           # seed 17, deterministic
```

## Building packs and reports

```bash
python -m tools.build_level_pack --preset small --start-seed 0 --num 1000 --out levels/packs/small_train.jsonl
python -m tools.pcg_report --preset small --num 1000          # expressive-range report
```

`build_level_pack` checks every level with the solver, and `pcg_report --verify` does too. See [Tools](tools.md).

## Generation speed

Measured on an Apple M4 Pro, Python 3.12, 8 seeds per preset with the jump table already cached:

| Preset | ms / level | Preset | ms / level |
| --- | --- | --- | --- |
| `tiny` | 0.7 | `large` | 44.1 |
| `small` | 2.3 | `huge` | 150.5 |
| `wide` | 1.1 | `tall` | 3.6 |
