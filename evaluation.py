import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean

import numpy as np

from env_config import make_env


EVALUATION_SEEDS = range(1000, 1050)
NOISY_EVALUATION_SEED = 0  # seeds the sampled action noise, for repeatable results

# One row per evaluated snapshot. Not in models/ (gitignored) so it can be committed.
LOG_PATH = Path(__file__).resolve().parent / "results" / "training_log.csv"
SETTING_FIELDS = [
    "learning_rate",
    "gamma",
    "crash_penalty",
    "off_track_penalty",
    "run_label",
]
RESULT_FIELDS = [
    "crash_rate",
    "off_road_rate",
    "finish_rate",
    "mean_speed",
    "km_per_episode",
    "km_per_crash",
    "km_per_off_road",
]


def log_fields(result_fields=RESULT_FIELDS):
    return (
        ["logged_at", "snapshot", "steps_k"]
        + SETTING_FIELDS
        + [f"{mode}_{field}" for mode in ("det", "noisy") for field in result_fields]
    )


@dataclass
class EvaluationResult:
    episodes: int
    crash_rate: float
    off_road_rate: float
    timeout_rate: float
    mean_speed: float
    mean_episode_length: float
    total_distance_km: float
    crashes: int
    off_roads: int

    @property
    def mean_distance_km(self):
        return self.total_distance_km / self.episodes

    @property
    def km_per_crash(self):
        # inf when there were no crashes
        return self.total_distance_km / self.crashes if self.crashes else float("inf")

    @property
    def km_per_off_road(self):
        return self.total_distance_km / self.off_roads if self.off_roads else float("inf")

    def as_log_fields(self):
        return {
            "crash_rate": round(self.crash_rate, 3),
            "off_road_rate": round(self.off_road_rate, 3),
            "finish_rate": round(self.timeout_rate, 3),
            "mean_speed": round(self.mean_speed, 2),
            "km_per_episode": round(self.mean_distance_km, 3),
            "km_per_crash": round(self.km_per_crash, 3),
            "km_per_off_road": round(self.km_per_off_road, 3),
        }

    def __str__(self):
        return (
            f"episodes={self.episodes} "
            f"crash_rate={self.crash_rate:.0%} "
            f"off_road_rate={self.off_road_rate:.0%} "
            f"finished_rate={self.timeout_rate:.0%} "
            f"mean_speed={self.mean_speed:.1f} m/s "
            f"mean_len={self.mean_episode_length:.1f} steps\n"
            f"  distance: total={self.total_distance_km:.1f} km "
            f"per_episode={self.mean_distance_km:.2f} km "
            f"km_per_crash={self.km_per_crash:.2f} "
            f"km_per_off_road={self.km_per_off_road:.2f}"
        )


def evaluate_model(model, seeds=EVALUATION_SEEDS, deterministic=True):
    """Run the policy and report how episodes end.

    deterministic=True drives with the policy's mean action (the normal
    evaluation). deterministic=False samples actions with the same noise
    the car had during training.

    Each episode is counted once: crash (contact with another car) takes
    priority over off-road, and anything reaching the time limit is
    "finished". Distance is the path actually driven (position change per
    step); it is a reported metric only and does not affect the reward.
    """
    env = make_env()
    crashes = off_roads = timeouts = 0
    episode_lengths = []
    speeds = []
    total_distance = 0.0
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            episode_length = 0
            while True:
                action, _ = model.predict(obs, deterministic=deterministic)
                previous_position = env.unwrapped.vehicle.position.copy()
                obs, _, terminated, truncated, _ = env.step(action)
                episode_length += 1
                vehicle = env.unwrapped.vehicle
                total_distance += float(
                    np.linalg.norm(vehicle.position - previous_position)
                )
                speeds.append(float(vehicle.speed))
                if terminated or truncated:
                    if vehicle.crashed:
                        crashes += 1
                    elif not vehicle.on_road:
                        off_roads += 1
                    elif truncated:
                        timeouts += 1
                    episode_lengths.append(episode_length)
                    break
    finally:
        env.close()

    episodes = len(episode_lengths)
    return EvaluationResult(
        episodes=episodes,
        crash_rate=crashes / episodes,
        off_road_rate=off_roads / episodes,
        timeout_rate=timeouts / episodes,
        mean_speed=fmean(speeds),
        mean_episode_length=fmean(episode_lengths),
        total_distance_km=total_distance / 1000.0,
        crashes=crashes,
        off_roads=off_roads,
    )


def evaluate_both(model, seeds=EVALUATION_SEEDS):
    """(deterministic result, noisy result) on the same episodes."""
    deterministic = evaluate_model(model, seeds)
    model.set_random_seed(NOISY_EVALUATION_SEED)
    noisy = evaluate_model(model, seeds, deterministic=False)
    return deterministic, noisy


def append_to_log(snapshot_name, num_timesteps, deterministic, noisy, settings=None,
                  log_path=LOG_PATH, result_fields=RESULT_FIELDS):
    """Add one row to the CSV log, creating it with a header if needed.

    settings: optional dict with any of SETTING_FIELDS; missing ones are left
    blank (e.g. when logging an old snapshot whose settings weren't recorded).
    """
    settings = settings or {}
    row = {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "snapshot": snapshot_name,
        "steps_k": round(num_timesteps / 1000),
        **{field: settings.get(field, "") for field in SETTING_FIELDS},
    }
    for mode, result in (("det", deterministic), ("noisy", noisy)):
        for field, value in result.as_log_fields().items():
            row[f"{mode}_{field}"] = value

    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with open(log_path, "a", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=log_fields(result_fields))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    from stable_baselines3 import PPO

    from env_config import MODEL_PATH, OBSERVATION

    parser = argparse.ArgumentParser(description="Evaluate saved models.")
    parser.add_argument(
        "models",
        nargs="*",
        help="model .zip files to evaluate (default: the current model)",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help=f"run both evaluations and append each model to {LOG_PATH.name}",
    )
    args = parser.parse_args()
    paths = [Path(p) for p in args.models] or [MODEL_PATH.with_suffix(".zip")]

    for path in paths:
        print(f"Evaluating {path.name} (observation={OBSERVATION})")
        model = PPO.load(str(path), device="cpu")
        if not args.log:
            print(evaluate_model(model))
            continue
        deterministic, noisy = evaluate_both(model)
        print(f"  without noise: {deterministic}")
        print(f"  with noise:    {noisy}")
        append_to_log(path.stem, model.num_timesteps, deterministic, noisy)
        print(f"  logged to {LOG_PATH}")


if __name__ == "__main__":
    main()
