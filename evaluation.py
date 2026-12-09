import argparse
import csv
import multiprocessing as mp
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import numpy as np

from env_config import EVALUATION_TRACKS, make_env


EVALUATION_SEEDS = range(1000, 1050)
NOISY_EVALUATION_SEED = 0  # seeds the sampled action noise, for repeatable results
# Processes that run evaluation episodes side by side (F1_EVAL_WORKERS to change).
EVALUATION_WORKERS = int(os.environ.get("F1_EVAL_WORKERS", max(1, (os.cpu_count() or 2) - 2)))

# One row per evaluated snapshot and track. Not in models/ (gitignored) so it can be committed.
LOG_PATH = Path(__file__).resolve().parent / "results" / "training_log.csv"
SETTING_FIELDS = [
    "learning_rate",
    "gamma",
    "crash_penalty",
    "off_track_penalty",
    "overtake_reward",  # race training only
    "run_label",
    "started_from",  # snapshot the run continued from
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
        ["logged_at", "snapshot", "steps_k", "track"]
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


def _run_episode(model, env, seed, deterministic):
    """Drive one seeded episode. Returns how it ended plus its totals."""
    if not deterministic:
        # Seed the action noise per episode, so noisy results don't depend
        # on episode order or on how episodes are split between workers.
        model.set_random_seed(NOISY_EVALUATION_SEED + seed)
    obs, _ = env.reset(seed=seed)
    length = 0
    distance = speed_sum = 0.0
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        previous_position = env.unwrapped.vehicle.position.copy()
        obs, _, terminated, truncated, _ = env.step(action)
        length += 1
        vehicle = env.unwrapped.vehicle
        distance += float(np.linalg.norm(vehicle.position - previous_position))
        speed_sum += float(vehicle.speed)
        if terminated or truncated:
            if vehicle.crashed:
                outcome = "crash"
            elif not vehicle.on_road:
                outcome = "off_road"
            elif truncated:
                outcome = "finished"
            else:
                outcome = "other"
            return {"outcome": outcome, "length": length, "distance": distance, "speed_sum": speed_sum}


def _summarise(episodes):
    count = len(episodes)
    outcomes = [episode["outcome"] for episode in episodes]
    steps = sum(episode["length"] for episode in episodes)
    return EvaluationResult(
        episodes=count,
        crash_rate=outcomes.count("crash") / count,
        off_road_rate=outcomes.count("off_road") / count,
        timeout_rate=outcomes.count("finished") / count,
        mean_speed=sum(episode["speed_sum"] for episode in episodes) / steps,
        mean_episode_length=steps / count,
        total_distance_km=sum(episode["distance"] for episode in episodes) / 1000.0,
        crashes=outcomes.count("crash"),
        off_roads=outcomes.count("off_road"),
    )


# ---- Worker processes (used when workers > 1) ------------------------------
_worker_model = None
_worker_envs = {}


def _init_worker(model_path):
    global _worker_model
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)  # many workers, one core each
    _worker_model = PPO.load(model_path, device="cpu")


def _worker_episode(task):
    run, track, deterministic, seed = task
    if track not in _worker_envs:
        _worker_envs[track] = make_env(track=track)
    return run, seed, _run_episode(_worker_model, _worker_envs[track], seed, deterministic)


def evaluate_runs(model, runs, seeds=EVALUATION_SEEDS, workers=None):
    """Evaluate several (track, deterministic) runs, one result per run.

    Every episode of every run goes to one pool of `workers` processes
    (default EVALUATION_WORKERS); workers=1 runs everything here instead.
    Results don't depend on the number of workers.
    """
    runs = list(runs)
    seeds = list(seeds)
    workers = EVALUATION_WORKERS if workers is None else workers
    tasks = [
        (run, track, deterministic, seed)
        for run, (track, deterministic) in enumerate(runs)
        for seed in seeds
    ]
    episodes = [dict() for _ in runs]
    if workers <= 1:
        envs = {}
        try:
            for run, track, deterministic, seed in tasks:
                if track not in envs:
                    envs[track] = make_env(track=track)
                episodes[run][seed] = _run_episode(model, envs[track], seed, deterministic)
        finally:
            for env in envs.values():
                env.close()
    else:
        with tempfile.TemporaryDirectory() as directory:
            model_path = str(Path(directory) / "model.zip")
            model.save(model_path)
            context = mp.get_context("spawn")
            with context.Pool(min(workers, len(tasks)), _init_worker, (model_path,)) as pool:
                for run, seed, episode in pool.imap_unordered(_worker_episode, tasks):
                    episodes[run][seed] = episode
    return [_summarise([by_seed[seed] for seed in seeds]) for by_seed in episodes]


def evaluate_model(model, seeds=EVALUATION_SEEDS, deterministic=True, track="oval", workers=None):
    """Run the policy on one track and report how episodes end.

    deterministic=True drives with the policy's mean action (the normal
    evaluation). deterministic=False samples actions with the same noise
    the car had during training.

    Each episode is counted once: crash (contact with another car) takes
    priority over off-road, and anything reaching the time limit is
    "finished". Distance is the path actually driven (position change per
    step); it is a reported metric only and does not affect the reward.
    """
    (result,) = evaluate_runs(model, [(track, deterministic)], seeds, workers)
    return result


def evaluate_both(model, seeds=EVALUATION_SEEDS, track="oval", workers=None):
    """(deterministic result, noisy result) on the same episodes."""
    deterministic, noisy = evaluate_runs(model, [(track, True), (track, False)], seeds, workers)
    return deterministic, noisy


def _upgrade_log_header(log_path, fieldnames):
    """Rewrite an existing log whose columns differ (e.g. from before the
    "track" column), keeping every row. Rows without a track were oval runs."""
    with open(log_path, newline="") as log_file:
        reader = csv.DictReader(log_file)
        if reader.fieldnames == fieldnames:
            return
        rows = list(reader)
    with open(log_path, "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            row["track"] = row.get("track") or "oval"
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def append_to_log(snapshot_name, num_timesteps, deterministic, noisy, settings=None,
                  log_path=LOG_PATH, result_fields=RESULT_FIELDS, track="oval"):
    """Add one row to the CSV log, creating it with a header if needed.

    settings: optional dict with any of SETTING_FIELDS; missing ones are left
    blank (e.g. when logging an old snapshot whose settings weren't recorded).
    """
    settings = settings or {}
    row = {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "snapshot": snapshot_name,
        "steps_k": round(num_timesteps / 1000),
        "track": track,
        **{field: settings.get(field, "") for field in SETTING_FIELDS},
    }
    for mode, result in (("det", deterministic), ("noisy", noisy)):
        for field, value in result.as_log_fields().items():
            row[f"{mode}_{field}"] = value

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = log_fields(result_fields)
    write_header = not log_path.exists()
    if not write_header:
        _upgrade_log_header(log_path, fieldnames)
    with open(log_path, "a", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fieldnames)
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
    parser.add_argument(
        "--track",
        choices=EVALUATION_TRACKS,
        action="append",
        help="track to evaluate on (repeatable; default: all of them)",
    )
    args = parser.parse_args()
    paths = [Path(p) for p in args.models] or [MODEL_PATH.with_suffix(".zip")]
    tracks = args.track or EVALUATION_TRACKS

    for path in paths:
        print(f"Evaluating {path.name} (observation={OBSERVATION})")
        model = PPO.load(str(path), device="cpu")
        modes = (True, False) if args.log else (True,)
        runs = [(track, deterministic) for track in tracks for deterministic in modes]
        results = dict(zip(runs, evaluate_runs(model, runs)))  # all episodes in one pool
        for track in tracks:
            if not args.log:
                print(f"  {track}: {results[track, True]}")
                continue
            deterministic, noisy = results[track, True], results[track, False]
            print(f"  {track} without noise: {deterministic}")
            print(f"  {track} with noise:    {noisy}")
            append_to_log(path.stem, model.num_timesteps, deterministic, noisy, track=track)
        if args.log:
            print(f"  logged to {LOG_PATH}")


if __name__ == "__main__":
    main()
