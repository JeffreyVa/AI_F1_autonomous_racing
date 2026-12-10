# AI_F1_autonomous_racing
Multi-agent reinforcement learning system for Formula 1 racing, where autonomous cars learn to balance speed, safety, and competitive interactions

## Setup

On this branch the whole highway-env project lives in `highway/`. The virtual
environment stays at the repository root. From the root:

```bash
python3 -m venv .venv
source .venv/bin/activate
cd highway
pip install -r requirements.txt
```

All commands below are run from inside `highway/`, with the virtual environment
active (or prefix them with `../.venv/bin/`).

## Running things

| What | Command |
|---|---|
| Run the tests | `python -m unittest discover -s tests -t tests` |
| Train (8 parallel envs; creates the model if missing, otherwise continues it) | `python train_agent_parallel.py` |
| Evaluate the current model (crash / off-road / finished rate, avg speed, km per crash / off-road) | `python evaluation.py` |
| Evaluate snapshots with and without noise and add them to the log | `python evaluation.py --log models/ppo_f1_agent_rays_1505k.zip models/...` |
| Watch one car race against traffic (camera follows the car) | `python play_agent.py` |
| Watch any saved model, whole track in view | `python play_agent.py models/ppo_f1_agent_road_traffic_8.zip --camera track --seed 8` |
| Train the race model (car 1 learns, cars 2-4 driven by saved models) | `python train_race.py` |
| Race a model against fixed opponents (position, wins, overtakes) | `python race_evaluation.py` |
| Watch a four-car race (each car can use a different model) | `python play_four_car_race.py` |
| Look at the raw highway-env racetrack | `python explore_env.py` |
| Use one track instead of a random one each episode | put `F1_TRACK=oval`, `monza`, `silverstone` or `shanghai` in front, e.g. `F1_TRACK=monza python play_four_car_race.py` |

Each training run does `TOTAL_TIMESTEPS` steps, then saves the model and prints evaluation stats before and after. Run it repeatedly to keep training the same model.

### Training log
After each run, the new snapshot is evaluated twice, without noise (the car's best guess) and with noise (the random action noise used in training). Both results are appended to `results/training_log.csv`, one row per track (the `track` column), along with the run's learning rate, gamma, penalties, its label and `started_from` (the snapshot the run continued from, so every model's history can be traced from the log). Columns starting `det_` are without noise; `noisy_` are with noise. The file isn't gitignored, so it can be committed and used for plots in the report.

Older snapshots can be added with `python evaluation.py --log <model files>`. Their settings columns are left blank, since the model files don't record them. Each model takes a few minutes to evaluate.

### Snapshots
Every run saves two files:
- `models/ppo_f1_agent_<observation>.zip`: the latest model. Every script loads this one.
- `models/ppo_f1_agent_<observation>_<steps>k.zip`: a permanent snapshot named by total training steps, e.g. `ppo_f1_agent_rays_1002k.zip`.

Before training, the script also backs up the model it loaded, if that model has no snapshot yet. A run never destroys an earlier version.

The total step count is stored inside each model: `PPO.load(path).num_timesteps`. It's cumulative across runs, so there's no need to add runs up.

To go back to an earlier snapshot, copy it over the latest file:

```bash
cp models/ppo_f1_agent_rays_502k.zip models/ppo_f1_agent_rays.zip
```

`evaluate_model(model, deterministic=False)` evaluates with the same random action noise used in training. It shows how well a model copes with small mistakes.

To evaluate or watch a snapshot without replacing the latest model, temporarily point `MODEL_PATH` in `env_config.py` at it.

Every script uses the observation selected by `OBSERVATION` (below) and loads/saves `models/ppo_f1_agent_<observation>.zip`.

## Switching observations

The car's input is pluggable. Pick it in `env_config.py`:

```python
OBSERVATION = os.environ.get("F1_OBSERVATION", "rays")
```

or override it for a single run without editing anything:

```bash
F1_OBSERVATION=relative python train_agent_parallel.py
```

```bash
F1_OBSERVATION=relative python evaluation.py
```

| Name | File | What the car sees |
|---|---|---|
| `rays` (default) | `observations/rays.py` | 32 vision rays fixed to the car. Each ray stops at the track edge and reports distance to the wall, distance to a car, and that car's closing speed. Plus the car's own speed and its steering angle (where its front wheels point). It can see down the track but not across the infield. The steering angle replaced a "sideways speed" input that was always 0: highway-env's `Vehicle.velocity` ignores slip and points along the heading. Older models were carried over with `ignore_steering_input()` in `train_agent_parallel.py`, which zeroes that input's weights so the model starts out driving exactly as before. |
| `sliced_rays` | `observations/sliced_rays.py` | Same inputs, shape and meaning as `rays`, but other cars are seen properly. Each ray owns a slice of directions reaching halfway to its neighbours (all 360° covered), and reports the nearest visible car anywhere in its slice. With `rays`, a 2 m car between two forward rays (6° apart) was invisible until ~30 m away, too late to brake from top speed. Closing speed also reads up to 40 m/s instead of 20 (closing on slow traffic happens at 25-30 m/s). Walls, speed and steering are unchanged. Models: `ppo_f1_agent_sliced_rays*.zip`; the first was carried over from the rays model with `scale_closing_speed_weights()` in `train_agent_parallel.py`. Train with `F1_OBSERVATION=sliced_rays`. |
| `grid` | `observations/grid.py` | The original observation, kept so the old `ppo_f1_agent_road_traffic_*` models still load: a 12×12 occupancy grid (18 m around the car) plus highway-env's list of the 5 nearest cars in world axes. |
| `relative` | `observations/relative.py` | Occupancy grid around the car (12 m behind to 36 m ahead) plus a list of the 4 nearest cars, with positions and velocities rotated into the car's frame (x = ahead, y = sideways). |

A model only works with the observation it was trained on, so each one gets its own model file. The old `ppo_f1_agent_road_traffic_*` models use `grid`. `play_agent.py` works out a model's observation from the file, so you can watch any model without changing `OBSERVATION`.

To add another observation: write a module in `observations/` with a `BASE_OBSERVATION_CONFIG` and a `gym.ObservationWrapper`, then register it in `OBSERVATIONS` in `observations/__init__.py`.

## Tracks

Six tracks are available (`tracks.py`). **One model drives them all.** By default (`TRACK = "mixed"`), every episode and every race picks Monza, Silverstone, Shanghai or Spa at random (Monza 40%, the others 20% each, `MIXED_TRACK_WEIGHTS` in `tracks.py`; Monza gets extra practice because its Rettifilo chicane is the corner runs keep losing), so training keeps practising all four and the model doesn't forget one while learning another. The oval isn't in the mix: next to the real-size tracks it's a toy. It can still be used on its own with `F1_TRACK=oval`.

**Held-out test track.** The Hungaroring is never trained on. Every evaluation still reports it, so it shows whether the model learned to drive in general or just memorised its four tracks.

To use a single track, set `TRACK` in `env_config.py` or override it per run:

```bash
F1_TRACK=monza python play_four_car_race.py
```

| Track | Lap | Shape |
|---|---|---|
| `oval` | ~330 m | highway-env's `racetrack-oval`: two 100 m straights joined by 20 m-radius turns. Everything can be taken flat out. |
| `monza` | 5.75 km | Monza at real size (1:1), fitted to the real centreline (TUMFTM racetrack-database): the 1 km main straight, the Rettifilo chicane, the Curva Grande, the Roggia chicane, both Lesmos, the Serraglio, the Ascari chicane and the Parabolica, with their real names in `tracks.py`. |
| `silverstone` | 5.91 km | Silverstone at real size, fitted the same way: fast sweeping corners plus slow infield hairpins. |
| `shanghai` | 5.45 km | Shanghai at real size, fitted the same way, including the full tightening turn 1-2 "snail", the 1.2 km back straight and the hairpin at its end. |
| `spa` | 7.02 km | Spa-Francorchamps at real size, fitted the same way: La Source hairpin, Eau Rouge/Raidillon, the Kemmel straight, Les Combes, Pouhon, Blanchimont and the Bus Stop chicane (no elevation). |
| `hungaroring` | 4.38 km | **Held out (never trained on).** The Hungaroring at real size, fitted the same way: slow, twisty and almost no long straights. |

All tracks have 3 lanes, 5 m wide, so models carry over between them.

**Real size.** The sim car is 5 x 2 m and the track 15 m wide, about an F1 car and a real track (12-14 m), so the real tracks aren't scaled. Every piece turns its real angle and has its real length; corners whose radius changes are split into parts with their own radii, and slightly curved "straights" are gentle arcs. Two straights per track are solved so the lap closes (they move by under 30 m). No radius is below 16 m (11 m on the inside lane). `results/figures/<track>_layout_fit.png` overlays each layout on the real centreline. Top speed is still 40 m/s (144 km/h), so it's a road car's pace on a real circuit: fast corners can be taken flat out, and braking matters at the chicanes and hairpins.

There is one model file for every track: `ppo_f1_agent_rays.zip` (solo) and `ppo_f1_agent_rays_race.zip` (race). `TRACK` only changes where it trains or is watched.

**Evaluation is per track.** Evaluation, `evaluation.py` and the training scripts report the oval and Monza separately, and log one row per track. `--track oval` or `--track monza` limits `evaluation.py` and `race_evaluation.py` to one track.

**Race evaluation on Monza** needs a fixed Monza opponent. The oval opponent (3011k) can't get round Monza. Once the model laps Monza reliably, copy that snapshot to `models/ppo_f1_agent_rays_best_monza.zip`. Until then, Monza race evaluation is skipped, with a message saying so.

**Starting point on Monza:** the best oval model has never had to brake. It reaches about 32 m/s on the main straight and runs off at the Rettifilo every time. Held to 12 m/s it laps cleanly, so the track is drivable; braking for the chicanes is the new skill it has to learn.

**Changing the layout:** `MONZA_LAYOUT` is a list of straights `(length)` and arcs `(radius, degrees)`, with positive degrees for a right turn. The two pieces in `CLOSING_STRAIGHTS` have their lengths solved so the lap closes, so any other piece can be changed freely, as long as the turns add up to 360°. A new track is a new layout added to `LAYOUTS` and `TRACKS`. It must start with a straight at least ~70 m long, which holds the grid.

## Key values to change when testing

### Environment (`env_config.py`)
| Value | Default | Meaning |
|---|---|---|
| `OBSERVATION` | `"rays"` | Which observation to use (see above). |
| `TRACK` | `"mixed"` | Where to train/watch: `"mixed"` (random track each episode, weighted by `MIXED_TRACK_WEIGHTS` in `tracks.py`), or one of `"oval"`, `"monza"`, `"silverstone"`, `"shanghai"`, `"spa"`, `"hungaroring"` (see Tracks). Override with `F1_TRACK=...`. |
| `EVALUATION_TRACKS` | `("monza", "silverstone", "shanghai", "spa", "hungaroring")` | Tracks every evaluation reports on, one result per track. |
| `ENV_CONFIG["other_vehicles"]` | `3` | Number of traffic cars in single-agent training. |
| `MODEL_PATH` | `models/ppo_f1_agent_<observation>` | Model to load or create, and where it's saved. Change the name to start a separate experiment without overwriting. |
| `SteeringRateLimit(max_change_per_step)` | `0.6` | How fast steering can change per decision. |

### Training (`train_agent_parallel.py`, top of file)
| Value | Default | Meaning |
|---|---|---|
| `TOTAL_TIMESTEPS` | `500_000` | Steps per run. A fresh model probably needs a few million in total. |
| `N_ENVS` | `8` | Parallel simulator processes. |
| `CRASH_PENALTY` | `10.0` | Penalty for hitting another car. A crash also ends the episode, which is usually the bigger cost. Good knob for risk-vs-reward experiments (e.g. 10 / 50 / 100). |
| `OFF_TRACK_PENALTY` | `10.0` | Penalty for leaving the track (also ends the episode). 100 was tried for two runs (`r150_p100`) and made the car faster and worse. |
| (throttle noise) | `0.3` | Spread of the random exploration noise added to the throttle during training (scale -1 to 1). It's learned, but on the throttle it never shrank from ~0.65: noise there is mostly free on straights, while in braking zones it ruined most training episodes. Set with `set_throttle_noise()` in `train_agent_parallel.py`; it can drift during training (see `model.policy.log_std`). Steering noise is ~0.07. |
| `PROGRESS_WEIGHT` | `1.0` | Reward per metre driven forward. |
| `GAMMA` | `0.995` | Discount factor: how far ahead the car plans (about `1 / (1 - GAMMA)` steps; 0.99 = 100 steps = 20 s, 0.995 = 40 s). Higher means a crash costs more of the future, so it's the main risk-vs-reward knob. Changing the penalties barely matters by comparison. Raised from 0.99 after runs kept trading reliability for speed. |
| (run label) | built from the settings | Added to the snapshot name, e.g. `ppo_f1_agent_rays_5544k_r150_p100_lr5e-5.zip`: ray range (`r`), off-track/crash penalty (`p`, or `c.._o..` if they differ), learning rate (`lr`), throttle training noise at the start of the run (`n`), then gamma (`g`) only if not 0.99, `rs` if training uses random start positions, and the track only if not `mixed`. Built by `run_label()` so it always describes the whole setup; nothing to edit by hand. Older snapshots use the earlier hand-typed labels. |
| `NEW_MODEL_KWARGS` | lr `3e-4`, `ent_coef` `0.005` | PPO settings for a brand-new model. `ent_coef` keeps the car exploring; with 0 the steering noise collapses and it stops trying new moves. |
| `RANDOM_START` | `True` | Training episodes start anywhere around the lap (every metre equally likely, 10–25 m/s) instead of on the grid, so every corner gets practised from many speeds and an early off doesn't stop the rest of the lap being trained. Evaluation always starts on the grid, so results stay comparable with earlier runs. Set in `train_agent_parallel.py`; the env option is `random_start`. |
| `FINETUNE_OVERRIDES` | lr `2e-5`, `gamma` `GAMMA` | Settings used when continuing an existing model. Use `3e-4` while the model is still young; `1e-5` barely changes it. |

### Observation details
| Value | File | Default | Meaning |
|---|---|---|---|
| `MAX_RANGE` | `observations/rays.py` | `150` m | How far rays see. Was 60 m: at top speed (40 m/s) that's 1.6 s of warning, too little to brake from the long real-size straights into a hairpin (~120 m). 150 m is ~4 s. |
| `DEFAULT_RAY_ANGLES_DEG` | `observations/rays.py` | 21 rays across ±60° + 11 behind/sides | Ray directions (0° = straight ahead, positive = left). More forward rays leave smaller gaps at long range. |
| `CLOSING_SPEED_RANGE` | `observations/rays.py` | `20` m/s | Scale for closing speed. |
| `X_RANGE`, `Y_RANGE` | `observations/relative.py` | `50` m, `10` m | Scale for car positions ahead / sideways. Note: in tight turns a car ahead in the same lane can appear more than 10 m sideways and gets clipped. |
| `BASE_OBSERVATION_CONFIG["grid_size"]` | `observations/relative.py` | `[[-12, 36], [-18, 18]]` | Occupancy grid extent (behind/ahead, right/left) in metres. |

### Evaluation (`evaluation.py`)
| Value | Default | Meaning |
|---|---|---|
| `EVALUATION_SEEDS` | `range(1000, 1050)` | Fixed episodes used for evaluation, so results are comparable between runs. |

### Four-car race
| Value | File | Default | Meaning |
|---|---|---|---|
| `RACE_LANES`, `TRACK_LENGTH` | `race_env.py` | `3`, `100` | Lanes, and the oval's straight length. Same as single-car training, so solo models carry over. |
| `RACE_DURATIONS` | `tracks.py` | oval `120` s, real tracks `400` s (Spa `480` s, Hungaroring `320` s) | Race length per track (5 decisions a second): about 8 oval laps or 2 laps of a real track. |
| `START_GRID` | `race_env.py` | 4 slots, 12 m apart, over 2 lanes | `(lane, position)` of each grid slot, pole first. With tighter spacing, the solo models swerve around the cars ahead and run off the track. |
| `START_SPEED` | `race_env.py` | `0` | Speed at the start in m/s (0 = standing start). |
| `SCREEN_SIZE` | `race_env.py` | `(1000, 620)` | Window size when watching. |
| `CAMERAS` | `race_env.py` | oval `"track"`, Monza `"leader"` | Camera per track when watching: `"track"` shows the whole track, `"leader"` follows the car in the lead, a number follows that car (0 = green). `CAMERA` in `play_four_car_race.py` overrides it for one race. |
| `FOLLOW_VIEW_WIDTH` | `race_env.py` | `200` m | How much track fits across the window when following a car. Smaller zooms in. |
| `START_MODEL` | `train_race.py` | `..._best_3011k.zip` | Model the race model starts from on its first run. |
| `OPPONENT_SPEED_CAPS`, `OPPONENT_UNCAPPED_SHARE` | `train_race.py` | `(23, 27)` m/s, `0.25` | Each opponent gets a random top speed from this range every race (or no cap 25% of the time). Identical cars at full speed just keep their gaps and never meet; slower cars give the learner someone to pass. |
| `OPPONENT_POOL` | `train_race.py` | `["self", START_MODEL]` | Models that drive cars 2-4 in training; each car picks one at random every race. `"self"` is a copy of the learner from the start of the run (self-play). |
| `CRASH_PENALTY`, `OFF_TRACK_PENALTY`, `GAMMA`, `FINETUNE_OVERRIDES`, `RUN_LABEL` | `train_race.py` | `10`, `10`, `0.99`, lr `1e-4`, `""` | Same meaning as in single-car training. |
| `EVALUATION_OPPONENTS` | `race_evaluation.py` | oval `..._best_3011k.zip`, Monza `..._best_monza.zip` | Fixed opponents for race evaluation, one set per track, so results stay comparable between runs. A track whose file doesn't exist yet is skipped. |
| `EVALUATION_SPEED_CAPS`, `EVALUATION_UNCAPPED_SHARE` | `race_evaluation.py` | same as training | Opponent top speeds in evaluation, fixed per seed so every model meets the same field. |
| `RACE_SEEDS` | `race_evaluation.py` | `range(2000, 2040)` | 40 races; the seed also picks the learner's starting slot and the opponents' speeds. |
| `CARS` | `play_four_car_race.py` | see below | `(model, speed cap, grid slot)` for each car when watching. |

## Four-car race

**How it works** (`race_env.py`)
- Four cars start from a staggered grid at standstill.
- When watching, the cars are green, blue, orange and purple (car 1 to 4). On the oval the camera shows the whole track; on Monza, where whole-track cars would be specks, it follows the race leader.
- With the default `TRACK = "mixed"`, each race is on a random track and lasts that track's `RACE_DURATIONS`.
- A car can be given a top speed (a speed cap). Faster cars then catch slower ones and have to pass them.
- A car that crashes or leaves the track retires: it's removed and the race goes on.
- Positions are by distance driven. Retired cars are classified behind every car still racing.
- An overtake counts when the learner passes a car that is still racing. A car retiring in front doesn't count.

**Training** (`train_race.py`)
- Car 1 is the learner, trained with PPO exactly as in single-car training (same reward: progress, minus crash and off-track penalties).
- Cars 2-4 are driven by models from `OPPONENT_POOL`.
- The learner starts from a random grid slot each race, so it has to work its way through traffic.
- The first run starts from `START_MODEL`. Later runs continue `models/ppo_f1_agent_rays_race.zip` (the same file for every track), saving snapshots as `ppo_f1_agent_rays_race_<steps>k.zip`.

**Evaluation** (`race_evaluation.py`): races the model 40 times on each track against that track's `EVALUATION_OPPONENTS`. For each track it reports:
- crash, off-road and finish rate
- speed and km per race
- average finishing position and win rate
- positions gained from the start
- overtakes made and times overtaken per race

After each training run, both versions (with and without noise) are appended to `results/race_log.csv`, one row per track. Other snapshots can be added with:

```bash
python race_evaluation.py --log models/<file>.zip
```

**Watching** (`play_four_car_race.py`): `CARS` sets each car's model, speed cap and grid slot. By default:
- green, the race model, starts last
- blue, 3011k capped at 24 m/s, starts on pole
- orange, the cautious 1505k, starts second
- purple, the aggressive 3512k, starts third

The faster cars have to get past the slow pole car. At the end, the script prints the finishing order with each car's distance and whether it crashed.

**Risk-vs-reward experiments**
- Put snapshots with different driving styles in `OPPONENT_POOL` or `CARS`, e.g. the cautious `..._1505k.zip` and the aggressive `..._3512k_lr1e-4_pen10.zip`.
- Train or race against them, then compare position, wins and crash rate.

## Example experiment: compare observations

```bash
F1_OBSERVATION=rays python train_agent_parallel.py
```

```bash
F1_OBSERVATION=relative python train_agent_parallel.py
```

Repeat each until the stats level off, then compare crash rate, off-road rate and average speed:

```bash
F1_OBSERVATION=rays python evaluation.py
```

```bash
F1_OBSERVATION=relative python evaluation.py
```
