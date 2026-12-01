"""Watch a four-car race. Each car can be driven by a different model.

Cars that crash or leave the track retire and the race continues until the
time limit (or every car is out). Prints the final classification.
"""
import numpy as np

from env_config import MODEL_DIR, OBSERVATION, SteeringRateLimit
from observations import wrap_observation
from race_env import CAR_COUNT, RaceEnv, load_policy, observe_for_car, race_config
from race_evaluation import RACE_MODEL_PATH


BEST_SOLO_MODEL = MODEL_DIR / f"ppo_f1_agent_{OBSERVATION}_best_3011k.zip"
# One model per car, in grid order (car 1 starts on pole). Mix models to
# compare driving styles, e.g. a cautious and an aggressive snapshot.
CAR_MODELS = [
    RACE_MODEL_PATH.with_suffix(".zip"),
    BEST_SOLO_MODEL,
    BEST_SOLO_MODEL,
    BEST_SOLO_MODEL,
]
RACE_SEED = 3


def main():
    models = []
    for path in CAR_MODELS:
        if not path.exists():
            print(f"{path.name} not found, using {BEST_SOLO_MODEL.name} instead")
            path = BEST_SOLO_MODEL
        models.append((path.name, load_policy(path)))
    if len(models) != CAR_COUNT:
        raise ValueError(f"CAR_MODELS needs {CAR_COUNT} entries, got {len(models)}")

    base_env = RaceEnv(config=race_config(), render_mode="human", race_until="all_out")
    env = wrap_observation(base_env, OBSERVATION)
    steering_limiters = [SteeringRateLimit(env) for _ in range(CAR_COUNT)]

    try:
        env.reset(seed=RACE_SEED)
        terminated = truncated = False
        while not (terminated or truncated):
            actions = np.zeros((CAR_COUNT, 2), dtype=np.float32)
            for index, (_, model) in enumerate(models):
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
                f"  P{place}: car {index + 1} ({models[index][0]}), "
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
