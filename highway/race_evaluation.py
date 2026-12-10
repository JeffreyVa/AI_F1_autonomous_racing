"""Evaluate a model as car 0 in a four-car race against fixed opponents.

Opponents are always the same models (EVALUATION_OPPONENTS, one set per
track), so results are comparable between training runs even when training
uses self-play. A track whose opponent file doesn't exist yet is skipped.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np

from env_config import BEST_MIXED_MODEL, BEST_OVAL_MODEL, EVALUATION_TRACKS, MODEL_DIR, OBSERVATION
from evaluation import NOISY_EVALUATION_SEED, append_to_log
from race_env import CAR_COUNT, make_race_env


RACE_SEEDS = range(2000, 2040)  # 40 races; the seed also picks the start slot
# Fixed opponents per track. The oval model can't get round Monza (no
# braking), so Monza uses the best mixed-track model. The oval keeps 3011k
# so oval results stay comparable with the earlier race runs.
EVALUATION_OPPONENTS = {
    "oval": [BEST_OVAL_MODEL],
    "monza": [BEST_MIXED_MODEL],
}
# Opponent top speeds (m/s), drawn per race from the seed, so every model
# meets the same field. Keep in step with train_race.py.
EVALUATION_SPEED_CAPS = (23.0, 27.0)
EVALUATION_UNCAPPED_SHARE = 0.25
# One race model, every track. "_race_mixed" starts from BEST_MIXED_MODEL;
# the older oval-only race model is ppo_f1_agent_<observation>_race.zip
# (= ..._race_4014k.zip).
RACE_MODEL_PATH = MODEL_DIR / f"ppo_f1_agent_{OBSERVATION}_race_mixed"
RACE_LOG_PATH = Path(__file__).resolve().parent / "results" / "race_log.csv"
RACE_RESULT_FIELDS = [
    "crash_rate",
    "off_road_rate",
    "finish_rate",
    "mean_speed",
    "km_per_race",
    "mean_position",
    "win_rate",
    "positions_gained",
    "overtakes_per_race",
    "overtaken_per_race",
]


@dataclass
class RaceResult:
    races: int
    crash_rate: float
    off_road_rate: float
    finish_rate: float
    mean_speed: float
    km_per_race: float
    mean_position: float  # 1 = won; a car that retires is classified behind every car still racing
    win_rate: float  # first place and still racing at the end
    positions_gained: float  # start position - final position, per race
    overtakes_per_race: float
    overtaken_per_race: float

    def as_log_fields(self):
        return {
            "crash_rate": round(self.crash_rate, 3),
            "off_road_rate": round(self.off_road_rate, 3),
            "finish_rate": round(self.finish_rate, 3),
            "mean_speed": round(self.mean_speed, 2),
            "km_per_race": round(self.km_per_race, 3),
            "mean_position": round(self.mean_position, 2),
            "win_rate": round(self.win_rate, 3),
            "positions_gained": round(self.positions_gained, 2),
            "overtakes_per_race": round(self.overtakes_per_race, 2),
            "overtaken_per_race": round(self.overtaken_per_race, 2),
        }

    def __str__(self):
        return (
            f"races={self.races} crash_rate={self.crash_rate:.0%} "
            f"off_road_rate={self.off_road_rate:.0%} finished_rate={self.finish_rate:.0%} "
            f"mean_speed={self.mean_speed:.1f} m/s km_per_race={self.km_per_race:.2f}\n"
            f"  race: mean_position={self.mean_position:.2f} of {CAR_COUNT} "
            f"win_rate={self.win_rate:.0%} positions_gained={self.positions_gained:+.2f} "
            f"overtakes={self.overtakes_per_race:.2f} overtaken={self.overtaken_per_race:.2f} per race"
        )


def race_tracks():
    """Evaluation tracks whose fixed opponents exist; prints the ones skipped."""
    ready = []
    for track in EVALUATION_TRACKS:
        if track not in EVALUATION_OPPONENTS:
            print(f"Skipping {track} race evaluation: no fixed opponent set for it")
            continue
        missing = [path.name for path in EVALUATION_OPPONENTS[track] if not path.exists()]
        if missing:
            print(f"Skipping {track} race evaluation: no {', '.join(missing)} yet")
        else:
            ready.append(track)
    return ready


def evaluate_race(model, opponents=None, seeds=RACE_SEEDS, deterministic=True, track="oval"):
    """Race `model` as car 0 on `track` once per seed and summarise how it did."""
    env = make_race_env(
        opponents or EVALUATION_OPPONENTS[track],
        speed_cap_range=EVALUATION_SPEED_CAPS,
        uncapped_share=EVALUATION_UNCAPPED_SHARE,
        track=track,
    )
    crashes = off_roads = finishes = wins = 0
    speeds, distances, positions, gained, overtakes, overtaken = [], [], [], [], [], []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            distance = 0.0
            while True:
                action, _ = model.predict(obs, deterministic=deterministic)
                vehicle = env.unwrapped.vehicle
                previous_position = vehicle.position.copy()
                obs, _, terminated, truncated, info = env.step(action)
                distance += float(np.linalg.norm(vehicle.position - previous_position))
                speeds.append(float(vehicle.speed))
                if terminated or truncated:
                    break
            race = info["race"]
            finished = not race["retired"][0]
            if vehicle.crashed:
                crashes += 1
            elif not finished:
                off_roads += 1
            else:
                finishes += 1
            # A car that retires can't win, even if every other car retired first.
            wins += finished and race["ego_position"] == 1
            distances.append(distance / 1000.0)
            positions.append(race["ego_position"])
            gained.append(race["start_position"] - race["ego_position"])
            overtakes.append(race["overtakes"])
            overtaken.append(race["times_overtaken"])
    finally:
        env.close()

    races = len(positions)
    return RaceResult(
        races=races,
        crash_rate=crashes / races,
        off_road_rate=off_roads / races,
        finish_rate=finishes / races,
        mean_speed=fmean(speeds),
        km_per_race=fmean(distances),
        mean_position=fmean(positions),
        win_rate=wins / races,
        positions_gained=fmean(gained),
        overtakes_per_race=fmean(overtakes),
        overtaken_per_race=fmean(overtaken),
    )


def evaluate_race_both(model, opponents=None, seeds=RACE_SEEDS, track="oval"):
    """(deterministic result, noisy result) on the same races."""
    deterministic = evaluate_race(model, opponents, seeds, track=track)
    model.set_random_seed(NOISY_EVALUATION_SEED)
    noisy = evaluate_race(model, opponents, seeds, deterministic=False, track=track)
    return deterministic, noisy


def log_race_result(snapshot_name, num_timesteps, deterministic, noisy, settings=None,
                    track="oval"):
    append_to_log(
        snapshot_name,
        num_timesteps,
        deterministic,
        noisy,
        settings=settings,
        log_path=RACE_LOG_PATH,
        result_fields=RACE_RESULT_FIELDS,
        track=track,
    )


def main():
    from stable_baselines3 import PPO

    parser = argparse.ArgumentParser(description="Race saved models against fixed opponents.")
    parser.add_argument(
        "models", nargs="*", help="model .zip files to race (default: the race model)"
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help=f"run with and without noise and append each model to {RACE_LOG_PATH.name}",
    )
    parser.add_argument(
        "--track",
        choices=EVALUATION_TRACKS,
        action="append",
        help="track to race on (repeatable; default: every track with opponents)",
    )
    args = parser.parse_args()
    paths = [Path(p) for p in args.models] or [RACE_MODEL_PATH.with_suffix(".zip")]
    tracks = args.track or race_tracks()
    for track in tracks:
        print(f"Opponents on {track}: {', '.join(p.name for p in EVALUATION_OPPONENTS[track])}")

    for path in paths:
        print(f"Racing {path.name}")
        model = PPO.load(str(path), device="cpu")
        for track in tracks:
            if not args.log:
                print(f"  {track}: {evaluate_race(model, track=track)}")
                continue
            deterministic, noisy = evaluate_race_both(model, track=track)
            print(f"  {track} without noise: {deterministic}")
            print(f"  {track} with noise:    {noisy}")
            log_race_result(path.stem, model.num_timesteps, deterministic, noisy, track=track)
        if args.log:
            print(f"  logged to {RACE_LOG_PATH}")


if __name__ == "__main__":
    main()
