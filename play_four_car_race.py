"""Watch a four-car race on the whole track. Each car has its own driver.

Track: F1_TRACK (default "mixed" = random each race), e.g.
    F1_TRACK=monza python play_four_car_race.py

Cars that crash or leave the track retire and the race continues until the
time limit (or every car is out). Prints the final classification.
"""
import numpy as np

from env_config import BEST_MIXED_MODEL, MODEL_DIR, OBSERVATION, SteeringRateLimit
from observations import wrap_observation
from race_env import (
    CAR_COLOR_NAMES,
    CAR_COUNT,
    RaceEnv,
    load_policy,
    observe_for_car,
    race_config,
)
from race_evaluation import RACE_MODEL_PATH


BEST_SOLO_MODEL = MODEL_DIR / f"ppo_f1_agent_{OBSERVATION}_best_3011k.zip"
CAUTIOUS_MODEL = MODEL_DIR / f"ppo_f1_agent_{OBSERVATION}_1505k.zip"
AGGRESSIVE_MODEL = MODEL_DIR / f"ppo_f1_agent_{OBSERVATION}_3512k_lr1e-4_pen10.zip"

LATEST_RACE_MODEL = RACE_MODEL_PATH.with_suffix(".zip")

# Cars per track, one entry per car (car 1 is green, then blue, orange, purple):
#   (model, top speed in m/s or None for no cap, grid slot: 0 = pole ... 3 = last)
# Faster cars starting behind slower ones is what makes them meet and race.
# Every car runs the latest race model (trained in traffic, drives both
# tracks); the speed caps are what tell them apart. Older options:
# BEST_SOLO_MODEL / CAUTIOUS_MODEL / AGGRESSIVE_MODEL are oval-only (they crash
# at Monza's first chicane), BEST_MIXED_MODEL drives Monza but tangles in
# close traffic. Grid slots must match across tracks ("mixed" picks the track
# during reset).
CARS_BY_TRACK = {
    "oval": [
        (LATEST_RACE_MODEL, None, 3),
        (LATEST_RACE_MODEL, 24.0, 0),
        (LATEST_RACE_MODEL, None, 1),
        (LATEST_RACE_MODEL, None, 2),
    ],
    "monza": [
        (LATEST_RACE_MODEL, None, 3),
        (LATEST_RACE_MODEL, 24.0, 0),
        (LATEST_RACE_MODEL, None, 1),
        (LATEST_RACE_MODEL, 27.0, 2),
    ],
}
RACE_SEED = 1
# "track" (whole track), "leader" (follow the car in front) or a car index
# (0 = green); None uses the track's default (race_env.CAMERAS).
CAMERA = None


def load_drivers(cars, fallback):
    drivers = []
    for path, _, _ in cars:
        if not path.exists():
            print(f"{path.name} not found, using {fallback.name} instead")
            path = fallback
        drivers.append((path.name, load_policy(path)))
    return drivers


def main():
    slots = None
    for track, cars in CARS_BY_TRACK.items():
        if len(cars) != CAR_COUNT:
            raise ValueError(f"CARS_BY_TRACK[{track!r}] needs {CAR_COUNT} entries, got {len(cars)}")
        track_slots = [slot for _, _, slot in cars]
        if slots is not None and track_slots != slots:
            raise ValueError("Grid slots must be the same on every track in CARS_BY_TRACK")
        slots = track_slots

    base_env = RaceEnv(
        config=race_config(),
        render_mode="human",
        race_until="all_out",
        start_slots=slots,
        camera=CAMERA,
    )
    env = wrap_observation(base_env, OBSERVATION)
    steering_limiters = [SteeringRateLimit(env) for _ in range(CAR_COUNT)]

    try:
        env.reset(seed=RACE_SEED)
        cars = CARS_BY_TRACK.get(base_env.current_track, CARS_BY_TRACK["monza"])
        fallback = BEST_SOLO_MODEL if base_env.current_track == "oval" else BEST_MIXED_MODEL
        drivers = load_drivers(cars, fallback)
        base_env.speed_caps = [cap for _, cap, _ in cars]
        print(
            f"Track: {base_env.current_track}, {base_env.config['duration']} s race, "
            f"camera: {base_env.camera_mode}"
        )
        for index, (name, _) in enumerate(drivers):
            cap = base_env.speed_caps[index]
            print(
                f"Car {index + 1} ({CAR_COLOR_NAMES[index]}): {name}, "
                f"grid P{base_env.grid_slots[index] + 1}, "
                f"{f'capped at {cap:.0f} m/s' if cap else 'no speed cap'}"
            )

        terminated = truncated = False
        while not (terminated or truncated):
            actions = np.zeros((CAR_COUNT, 2), dtype=np.float32)
            for index, (_, model) in enumerate(drivers):
                if base_env.retired[index]:
                    continue
                action, _ = model.predict(observe_for_car(env, index), deterministic=True)
                actions[index] = steering_limiters[index].action(action)
            _, _, terminated, truncated, info = env.step(actions)

        print("Race over:", "time limit" if truncated else "every car retired")
        for place, index in enumerate(info["race"]["classification"], start=1):
            car = base_env.controlled_vehicles[index]
            status = "crashed" if car.crashed else "off track" if base_env.retired[index] else "running"
            print(
                f"  P{place}: car {index + 1} ({CAR_COLOR_NAMES[index]}, {drivers[index][0]}), "
                f"{base_env.progress[index] / 1000:.2f} km, {status}"
            )
        print(
            f"Car 1 overtakes: {info['race']['overtakes']}, "
            f"times overtaken: {info['race']['times_overtaken']}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
