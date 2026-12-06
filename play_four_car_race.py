"""Watch a four-car race on the whole track. Each car has its own driver.

Track: F1_TRACK (default "mixed" = random each race), e.g.
    F1_TRACK=monza python play_four_car_race.py

Cars that crash or leave the track retire and the race continues until the
time limit (or every car is out). Prints the final classification.
"""
import numpy as np

from env_config import MODEL_DIR, OBSERVATION, SteeringRateLimit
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

# One entry per car (car 1 is green, then blue, orange, purple):
#   (model, top speed in m/s or None for no cap, grid slot: 0 = pole ... 3 = last)
# Faster cars starting behind slower ones is what makes them meet and race.
CARS = [
    (RACE_MODEL_PATH.with_suffix(".zip"), None, 3),
    (BEST_SOLO_MODEL, 24.0, 0),
    (CAUTIOUS_MODEL, None, 1),
    (AGGRESSIVE_MODEL, None, 2),
]
RACE_SEED = 3
# "track" (whole track), "leader" (follow the car in front) or a car index
# (0 = green); None uses the track's default (race_env.CAMERAS).
CAMERA = None


def main():
    if len(CARS) != CAR_COUNT:
        raise ValueError(f"CARS needs {CAR_COUNT} entries, got {len(CARS)}")
    drivers = []
    for path, _, _ in CARS:
        if not path.exists():
            print(f"{path.name} not found, using {BEST_SOLO_MODEL.name} instead")
            path = BEST_SOLO_MODEL
        drivers.append((path.name, load_policy(path)))

    base_env = RaceEnv(
        config=race_config(),
        render_mode="human",
        race_until="all_out",
        start_slots=[slot for _, _, slot in CARS],
        camera=CAMERA,
    )
    env = wrap_observation(base_env, OBSERVATION)
    steering_limiters = [SteeringRateLimit(env) for _ in range(CAR_COUNT)]

    try:
        env.reset(seed=RACE_SEED)
        base_env.speed_caps = [cap for _, cap, _ in CARS]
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
