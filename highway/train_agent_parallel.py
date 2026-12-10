import hashlib
import pprint
import re
import shutil

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from env_config import EVALUATION_TRACKS, FINETUNED_MODEL_PATH, MODEL_DIR, MODEL_PATH, TRACK, make_env
from evaluation import EVALUATION_WORKERS, LOG_PATH, append_to_log, evaluate_runs
from observations.rays import MAX_RANGE
from train_agent import TrackReward


# ---- Training knobs ------------------------------------------------------
N_ENVS = 8  # parallel simulator processes
TOTAL_TIMESTEPS = 500_000  # per run; runs continue from the saved model

# Reward (see TrackReward in train_agent.py)
PROGRESS_WEIGHT = 1.0  # reward per metre driven along the track
# 100 was tried for two runs (r150_p100): the car got faster and worse, so
# back to 10 while testing the steering input on its own.
OFF_TRACK_PENALTY = 10.0
CRASH_PENALTY = 10.0

# Discount factor: how far ahead the car "looks" (about 1 / (1 - GAMMA)
# steps). 0.99 ~ 100 steps (20 s), 0.995 ~ 200 steps (40 s). Higher makes
# a crash cost more of the future, so the car should take fewer risks.
# 0.995 since the sliced_rays 6560k run: at 0.99 going off only cost ~20 s
# of future driving, so each run traded a little reliability for speed.
GAMMA = 0.995


# Used when MODEL_PATH does not exist yet (fresh model).
NEW_MODEL_KWARGS = {
    "learning_rate": 3e-4,
    "n_steps": 256,
    "batch_size": 64,
    "ent_coef": 0.005,  # keep exploring so swerves can be discovered
    "gamma": GAMMA,
}
# Overrides applied when continuing an existing model.
FINETUNE_OVERRIDES = {
    # 2e-5 for polishing a well-trained model: at 5e-5 sliced_rays runs swung
    # up and down (7068k -> 7576k), and at 3e-5 the best model so far (8591k)
    # lost Monza and Shanghai in the next run (9099k), so updates are smaller.
    "learning_rate": 2e-5,
    "n_steps": 1024,
    "batch_size": 64,
    "gamma": GAMMA,
}


# Start training episodes anywhere around the lap instead of on the grid, so
# every corner (the Rettifilo especially) gets practised from many speeds and
# an early off doesn't stop the rest of the lap being trained. Evaluation
# always starts on the grid, so results stay comparable with earlier runs.
RANDOM_START = True


def make_training_env():
    return TrackReward(
        make_env(random_start=RANDOM_START),
        w1=PROGRESS_WEIGHT,
        w3=OFF_TRACK_PENALTY,
        collision_penalty=CRASH_PENALTY,
    )


def _short(number):
    """1e-4 -> "1e-4", 2.5e-4 -> "2.5e-4", 100.0 -> "100", 0.995 -> "0.995"."""
    if 0 < abs(number) < 0.01:
        mantissa, exponent = f"{number:e}".split("e")
        return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"
    return f"{number:g}"


def run_label(learning_rate, gamma=GAMMA, crash_penalty=CRASH_PENALTY,
              off_track_penalty=OFF_TRACK_PENALTY, track=TRACK, max_range=MAX_RANGE,
              throttle_noise=None, random_start=RANDOM_START):
    """Snapshot label built from the run's actual settings, always in the same
    order, so names describe the whole setup, e.g. "r150_p100_lr5e-5":
    r = ray range (m), p = off-track and crash penalty (c.._o.. if they
    differ), lr = learning rate, n = throttle training noise at the start of
    the run (if given), g = gamma (only if not 0.99), rs = random start
    positions in training (if on), then the track (only if not "mixed")."""
    if crash_penalty == off_track_penalty:
        penalty = f"p{_short(off_track_penalty)}"
    else:
        penalty = f"c{_short(crash_penalty)}_o{_short(off_track_penalty)}"
    parts = [f"r{_short(max_range)}", penalty, f"lr{_short(learning_rate)}"]
    if throttle_noise is not None:
        parts.append(f"n{_short(round(throttle_noise, 2))}")
    if gamma != 0.99:
        parts.append(f"g{_short(gamma)}")
    if random_start:
        parts.append("rs")
    if track != "mixed":
        parts.append(track)
    return "_".join(parts)


def _file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_source_snapshot(model_path=MODEL_PATH):
    """Name of the labelled snapshot the current model is a copy of (the model
    this run starts from), or the model's own name if none matches. Bare
    "<steps>k" backups are skipped: they're copies made by this script."""
    source = model_path.with_suffix(".zip")
    if not source.exists():
        return "new model"
    target = _file_hash(source)
    snapshots = sorted(
        (p for p in model_path.parent.glob(f"{model_path.name}_*.zip") if not re.search(r"_\d+k\.zip$", p.name)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for snapshot in snapshots:
        if snapshot.stat().st_size == source.stat().st_size and _file_hash(snapshot) == target:
            return snapshot.stem
    return source.stem


def ignore_steering_input(model):
    """Zero the first-layer weights from the "ego" steering input, in both the
    policy and value networks, so the model acts exactly as if the input
    weren't there. Used once to carry a model trained before the steering
    input existed (that slot was always 0, so its weights were never trained
    and still held random starting values) over to the new observation;
    training then learns to use the input from there."""
    import numpy as np
    import torch
    from observations.rays import EGO_STEERING_INDEX

    offset = 0
    for key, space in model.observation_space.spaces.items():  # extractor order
        if key == "ego":
            break
        offset += int(np.prod(space.shape))
    column = offset + EGO_STEERING_INDEX
    with torch.no_grad():
        for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
            net[0].weight[:, column] = 0.0
    return model


def scale_closing_speed_weights(model, factor):
    """Multiply the first-layer weights from every ray's closing-speed input
    by `factor` (policy and value networks). Used to carry a "rays" model
    over to "sliced_rays", where closing speed is divided by 40 instead of
    20: readings halve, so doubling the weights keeps the model's decisions
    the same for any closing speed under 20 m/s."""
    import numpy as np
    import torch

    offset = 0
    for key, space in model.observation_space.spaces.items():  # extractor order
        if key == "rays":
            break
        offset += int(np.prod(space.shape))
    n_rays, n_values = model.observation_space["rays"].shape
    columns = [offset + ray * n_values + 2 for ray in range(n_rays)]  # [wall, car, closing]
    with torch.no_grad():
        for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
            net[0].weight[:, columns] *= factor
    return model


THROTTLE_ACTION_INDEX = 0  # actions are [throttle, steering]


def set_throttle_noise(model, std):
    """Set the training noise on the throttle (the spread of the random
    exploration added to each throttle action) to `std`, keeping the
    steering noise and the car's chosen (noise-free) actions unchanged.

    The spread is learned, but on the throttle it never shrank (~0.65 on a
    -1..1 scale): on straights throttle noise is mostly free, so nothing
    pushed it down, while in braking zones it ruined most training episodes.
    It can drift back up during training; check model.policy.log_std."""
    import math
    import torch

    with torch.no_grad():
        model.policy.log_std[THROTTLE_ACTION_INDEX] = math.log(std)
    return model


def snapshot_path(num_timesteps, label="", model_path=MODEL_PATH):
    """models/<model name>_<total steps in thousands>k[_<label>].zip"""
    suffix = f"_{label}" if label else ""
    return MODEL_DIR / f"{model_path.name}_{round(num_timesteps / 1000)}k{suffix}.zip"


def back_up_existing_model(model, model_path=MODEL_PATH):
    """Keep a snapshot of the model as loaded, before this run changes it."""
    source = model_path.with_suffix(".zip")
    target = snapshot_path(model.num_timesteps, model_path=model_path)
    if source.exists() and not target.exists():
        shutil.copy2(source, target)
        print(f"Backed up {source.name} -> {target.name}")


def load_or_create_model(env):
    if MODEL_PATH.with_suffix(".zip").exists():
        print(f"Fine-tuning existing model {MODEL_PATH.name}")
        return PPO.load(
            str(MODEL_PATH),
            env=env,
            custom_objects=FINETUNE_OVERRIDES,
            device="cpu",
        )

    print(f"No model at {MODEL_PATH.name}; training a fresh one")
    return PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        device="cpu",
        **NEW_MODEL_KWARGS,
    )


def main():
    env = make_vec_env(
        make_training_env,
        n_envs=N_ENVS,
        seed=0,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "spawn"},
    )
    try:
        started_from = find_source_snapshot()
        model = load_or_create_model(env)
        back_up_existing_model(model)
        throttle_noise = float(model.policy.log_std.detach()[THROTTLE_ACTION_INDEX].exp())
        label = run_label(model.learning_rate, throttle_noise=throttle_noise)
        print(f"Starting from {started_from}; this run's label: {label}")

        print(f"Training on: {TRACK}")
        print(f"Evaluating on {EVALUATION_WORKERS} worker processes")
        baseline = dict(zip(EVALUATION_TRACKS, evaluate_runs(
            model, [(track, True) for track in EVALUATION_TRACKS]
        )))
        for track, result in baseline.items():
            print(f"\nEvaluation before training ({track}): {result}")

        print("=== Default config ===")
        pprint.pprint(env.get_attr("config")[0])

        print("\n=== Observation space ===")
        print(env.observation_space)

        print("\n=== Action space ===")
        print(env.action_space)

        obs = env.reset()
        print(
            "\nObservation shapes:",
            {key: value.shape for key, value in obs.items()},
        )

        model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=False)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(FINETUNED_MODEL_PATH))  # latest, used by other scripts
        snapshot = snapshot_path(model.num_timesteps, label)
        model.save(str(snapshot))  # permanent copy of this point in training
        print(f"Saved {FINETUNED_MODEL_PATH.name}.zip and snapshot {snapshot.name}")

        settings = {
            "learning_rate": model.learning_rate,
            "gamma": model.gamma,
            "crash_penalty": CRASH_PENALTY,
            "off_track_penalty": OFF_TRACK_PENALTY,
            "run_label": label,
            "started_from": started_from,
        }
        runs = [(track, deterministic) for track in EVALUATION_TRACKS for deterministic in (True, False)]
        results = dict(zip(runs, evaluate_runs(model, runs)))  # all episodes in one pool
        for track in EVALUATION_TRACKS:
            trained, trained_noisy = results[track, True], results[track, False]
            print(f"\n[{track}] Evaluation before training: {baseline[track]}")
            print(f"[{track}] Evaluation after training:  {trained}")
            print(f"[{track}] After training, with noise: {trained_noisy}")
            append_to_log(
                snapshot.stem,
                model.num_timesteps,
                trained,
                trained_noisy,
                settings=settings,
                track=track,
            )
        print(f"Logged to {LOG_PATH} (one row per track)")
    finally:
        env.close()


if __name__ == "__main__":
    main()
