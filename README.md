# AI_F1_autonomous_racing
Multi-agent reinforcement learning system for Formula 1 racing, where autonomous cars learn to balance speed, safety, and competitive interactions

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All commands below assume the virtual environment is active (or prefix them with `.venv/bin/`).

## Running things

| What | Command |
|---|---|
| Run the tests | `python -m unittest discover -s tests -t tests` |
| Train (8 parallel envs; creates the model if missing, otherwise continues it) | `python train_agent_parallel.py` |
| Evaluate the current model (crash / off-road / finished rate, avg speed, km per crash / off-road) | `python evaluation.py` |
| Watch one car race against traffic | `python play_agent.py` |
| Watch four copies of the model race each other | `python play_four_car_race.py` |
| Look at the raw highway-env racetrack | `python explore_env.py` |

Each training run does `TOTAL_TIMESTEPS` steps, then saves the model and prints evaluation stats before and after. Run it repeatedly to keep training the same model.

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
| `rays` (default) | `observations/rays.py` | 32 vision rays fixed to the car. Each ray stops at the track edge and reports distance to the wall, distance to a car, and that car's closing speed. Plus the car's own speed. It can see down the track but not across the infield. |
| `relative` | `observations/relative.py` | Occupancy grid around the car (12 m behind to 36 m ahead) plus a list of the 4 nearest cars, with positions and velocities rotated into the car's frame (x = ahead, y = sideways). |

A model only works with the observation it was trained on, so each one gets its own model file. Old models (`ppo_f1_agent_road_traffic_*`) were trained on an earlier observation and can't be loaded with either.

To add another observation: write a module in `observations/` with a `BASE_OBSERVATION_CONFIG` and a `gym.ObservationWrapper`, then register it in `OBSERVATIONS` in `observations/__init__.py`.

## Key values to change when testing

### Environment (`env_config.py`)
| Value | Default | Meaning |
|---|---|---|
| `OBSERVATION` | `"rays"` | Which observation to use (see above). |
| `ENV_CONFIG["other_vehicles"]` | `3` | Number of traffic cars in single-agent training. |
| `MODEL_PATH` | `models/ppo_f1_agent_<observation>` | Model to load or create, and where it's saved. Change the name to start a separate experiment without overwriting. |
| `SteeringRateLimit(max_change_per_step)` | `0.6` | How fast steering can change per decision. |

### Training (`train_agent_parallel.py`, top of file)
| Value | Default | Meaning |
|---|---|---|
| `TOTAL_TIMESTEPS` | `200_000` | Steps per run. A fresh model probably needs a few million in total. |
| `N_ENVS` | `8` | Parallel simulator processes. |
| `CRASH_PENALTY` | `10.0` | Penalty for hitting another car. A crash also ends the episode, which is usually the bigger cost. Good knob for risk-vs-reward experiments (e.g. 10 / 50 / 100). |
| `OFF_TRACK_PENALTY` | `10.0` | Penalty for leaving the track (also ends the episode). |
| `PROGRESS_WEIGHT` | `1.0` | Reward per metre driven forward. |
| `NEW_MODEL_KWARGS` | lr `3e-4`, `ent_coef` `0.005` | PPO settings for a brand-new model. `ent_coef` keeps the car exploring; with 0 the steering noise collapses and it stops trying new moves. |
| `FINETUNE_OVERRIDES` | lr `1e-5` | Settings used when continuing an existing model. Raise the learning rate (e.g. `3e-4`) while the model is still young; `1e-5` barely changes it. |

### Observation details
| Value | File | Default | Meaning |
|---|---|---|---|
| `MAX_RANGE` | `observations/rays.py` | `60` m | How far rays see. |
| `DEFAULT_RAY_ANGLES_DEG` | `observations/rays.py` | 21 rays across ±60° + 11 behind/sides | Ray directions (0° = straight ahead, positive = left). More forward rays leave smaller gaps at long range. |
| `CLOSING_SPEED_RANGE` | `observations/rays.py` | `20` m/s | Scale for closing speed. |
| `X_RANGE`, `Y_RANGE` | `observations/relative.py` | `50` m, `10` m | Scale for car positions ahead / sideways. Note: in tight turns a car ahead in the same lane can appear more than 10 m sideways and gets clipped. |
| `BASE_OBSERVATION_CONFIG["grid_size"]` | `observations/relative.py` | `[[-12, 36], [-18, 18]]` | Occupancy grid extent (behind/ahead, right/left) in metres. |

### Evaluation (`evaluation.py`)
| Value | Default | Meaning |
|---|---|---|
| `EVALUATION_SEEDS` | `range(1000, 1050)` | Fixed episodes used for evaluation, so results are comparable between runs. |

### Four-car race (`play_four_car_race.py`)
| Value | Default | Meaning |
|---|---|---|
| `START_GRID` | 4 cars, staggered over 2 lanes | `(lane, position)` of each car at the start. |
| `RACE_CONFIG` | 2 lanes, `length=150` | Track used for the race. Note it differs from training (3 lanes), which the model hasn't seen. |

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
