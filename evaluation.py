from dataclasses import dataclass
from statistics import fmean

import numpy as np

from env_config import make_env


EVALUATION_SEEDS = range(1000, 1050)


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


def evaluate_model(model, seeds=EVALUATION_SEEDS):
    """Run the policy deterministically and report how episodes end.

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
                action, _ = model.predict(obs, deterministic=True)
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


def main():
    from stable_baselines3 import PPO

    from env_config import MODEL_PATH, OBSERVATION

    print(f"Evaluating {MODEL_PATH.name} (observation={OBSERVATION})")
    model = PPO.load(str(MODEL_PATH), device="cpu")
    print(evaluate_model(model))


if __name__ == "__main__":
    main()
