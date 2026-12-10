"""Train car 0 in a four-car race; cars 1-3 are driven by saved models.

The first run starts from START_MODEL (the best mixed-track model). Later
runs continue models/ppo_f1_agent_<observation>_race_mixed.zip. Each run:
evaluate, train, save latest + snapshot, race against the fixed evaluation
opponents with and without noise, and log to results/race_log.csv.
"""
import shutil
from functools import partial

import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from env_config import BEST_MIXED_MODEL, MODEL_DIR, TRACK
from race_env import SLIPSTREAM, make_race_env
from race_evaluation import (
    EVALUATION_OPPONENTS,
    RACE_LOG_PATH,
    RACE_MODEL_PATH,
    evaluate_race,
    evaluate_race_both,
    log_race_result,
    race_tracks,
)
from train_agent import TrackReward
from train_agent_parallel import back_up_existing_model, snapshot_path


# ---- Race training knobs ---------------------------------------------------
N_ENVS = 8
TOTAL_TIMESTEPS = 500_000

# Reward for the learning car: progress along the track (as in single-car
# training) plus OVERTAKE_REWARD per car passed, minus the same per time
# passed. Symmetric, so letting a car by and re-passing it earns nothing.
# Scale: a step of driving earns ~5 (25 m/s at 5 Hz), and a crash's real
# cost is the progress it ends: ~500 discounted at gamma 0.99, not the 10
# penalty. 50 = about 2 s of driving, clearly felt but still far below a crash.
PROGRESS_WEIGHT = 1.0
OFF_TRACK_PENALTY = 10.0
CRASH_PENALTY = 10.0
OVERTAKE_REWARD = 50.0
GAMMA = 0.99

# Model the race model starts from on its very first run (it can drive both
# tracks; training runs on TRACK, "mixed" by default).
START_MODEL = BEST_MIXED_MODEL

# Opponents for training; each opponent car picks one at random every race.
# "self" = a copy of the learning model as it was at the start of this run,
# so opponents get stronger every run (self-play). Add snapshot paths to mix
# in other driving styles, e.g. a cautious and an aggressive model.
OPPONENT_POOL = ["self", START_MODEL]
SELF_OPPONENT_PATH = MODEL_DIR / f"{RACE_MODEL_PATH.name}_self_opponent.zip"

# Opponent top speeds (m/s): each opponent gets a random cap from this range
# every race, or none with probability OPPONENT_UNCAPPED_SHARE. Identical
# cars at full speed never meet; slower ones give the learner cars to pass.
# None = no caps.
OPPONENT_SPEED_CAPS = (23.0, 27.0)
OPPONENT_UNCAPPED_SHARE = 0.25

FINETUNE_OVERRIDES = {
    "learning_rate": 1e-4,
    "n_steps": 256,
    "batch_size": 64,
    "gamma": GAMMA,
}
RUN_LABEL = f"overtake{OVERTAKE_REWARD:g}" + ("_slip" if SLIPSTREAM else "")  # added to snapshot names


class OvertakeReward(gym.Wrapper):
    """Adds `bonus` per overtake and subtracts it per time overtaken.

    Uses the pass counts RaceEnv already tracks (info["race"]), so it counts
    exactly what race evaluation reports as overtakes / overtaken.
    """

    def __init__(self, env, bonus):
        super().__init__(env)
        self.bonus = bonus
        self.overtakes = 0
        self.times_overtaken = 0

    def reset(self, **kwargs):
        self.overtakes = 0
        self.times_overtaken = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        race = info["race"]
        gained = race["overtakes"] - self.overtakes
        lost = race["times_overtaken"] - self.times_overtaken
        self.overtakes = race["overtakes"]
        self.times_overtaken = race["times_overtaken"]
        return obs, reward + self.bonus * (gained - lost), terminated, truncated, info


def make_training_env(opponent_pool):
    env = TrackReward(
        make_race_env(
            opponent_pool,
            speed_cap_range=OPPONENT_SPEED_CAPS,
            uncapped_share=OPPONENT_UNCAPPED_SHARE,
        ),
        w1=PROGRESS_WEIGHT,
        w3=OFF_TRACK_PENALTY,
        collision_penalty=CRASH_PENALTY,
    )
    return OvertakeReward(env, OVERTAKE_REWARD) if OVERTAKE_REWARD else env


def resolve_opponent_pool(pool):
    return [str(SELF_OPPONENT_PATH if entry == "self" else entry) for entry in pool]


def main():
    race_model_file = RACE_MODEL_PATH.with_suffix(".zip")
    continuing = race_model_file.exists()
    source = race_model_file if continuing else START_MODEL
    if not source.exists():
        raise FileNotFoundError(f"No model to start from: {source}")
    print(f"{'Continuing' if continuing else 'Starting race model from'} {source.name}")

    # Freeze a copy of the learner for the "self" opponents before training changes it.
    shutil.copy2(source, SELF_OPPONENT_PATH)
    opponent_pool = resolve_opponent_pool(OPPONENT_POOL)
    print("Training opponents:", ", ".join(sorted({p.split("/")[-1] for p in opponent_pool})))
    print(f"Training on: {TRACK}")
    eval_tracks = race_tracks()
    for track in eval_tracks:
        print(f"Evaluation opponents on {track}:", ", ".join(p.name for p in EVALUATION_OPPONENTS[track]))

    env = make_vec_env(
        partial(make_training_env, opponent_pool),
        n_envs=N_ENVS,
        seed=0,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "spawn"},
    )
    try:
        model = PPO.load(str(source), env=env, custom_objects=FINETUNE_OVERRIDES, device="cpu")
        if continuing:
            back_up_existing_model(model, model_path=RACE_MODEL_PATH)

        baseline = {track: evaluate_race(model, track=track) for track in eval_tracks}
        for track, result in baseline.items():
            print(f"\n[{track}] Race evaluation before training: {result}")

        model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=False)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(RACE_MODEL_PATH))
        snapshot = snapshot_path(model.num_timesteps, RUN_LABEL, model_path=RACE_MODEL_PATH)
        model.save(str(snapshot))
        print(f"Saved {race_model_file.name} and snapshot {snapshot.name}")

        settings = {
            "learning_rate": model.learning_rate,
            "gamma": model.gamma,
            "crash_penalty": CRASH_PENALTY,
            "off_track_penalty": OFF_TRACK_PENALTY,
            "overtake_reward": OVERTAKE_REWARD,
            "run_label": RUN_LABEL,
        }
        for track in eval_tracks:
            trained, trained_noisy = evaluate_race_both(model, track=track)
            print(f"\n[{track}] Race evaluation before training: {baseline[track]}")
            print(f"[{track}] Race evaluation after training:  {trained}")
            print(f"[{track}] After training, with noise:      {trained_noisy}")
            log_race_result(
                snapshot.stem, model.num_timesteps, trained, trained_noisy,
                settings=settings, track=track,
            )
        print(f"Logged to {RACE_LOG_PATH} (one row per track)")
    finally:
        env.close()


if __name__ == "__main__":
    main()
