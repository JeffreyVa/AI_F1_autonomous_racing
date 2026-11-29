import pprint

import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from env_config import FINETUNED_MODEL_PATH, MODEL_PATH, make_env
from highway_env.utils import are_polygons_intersecting


class TrackReward(gym.Wrapper):
    def __init__(
        self,
        env,
        w1=1.0,
        w3=10.0,
        collision_penalty=10.0,
        collision_course_penalty=6.0,
        prediction_horizon=1.0,
    ):
        super().__init__(env)
        self.w1 = w1
        self.w3 = w3
        self.collision_penalty = collision_penalty
        self.collision_course_penalty = collision_course_penalty
        self.prediction_horizon = prediction_horizon

    def step(self, action):
        vehicle = self.unwrapped.vehicle
        old_position = vehicle.position.copy()
        old_heading = vehicle.heading

        obs, _old_reward, terminated, truncated, info = self.env.step(action)

        vehicle = self.unwrapped.vehicle
        forward = np.array([np.cos(old_heading), np.sin(old_heading)])
        displacement = vehicle.position - old_position
        progress = float(np.dot(displacement, forward))
        off_track = float(not vehicle.on_road)
        crashed = float(vehicle.crashed)
        collision_course_cost = 0.0
        for other in self.unwrapped.road.vehicles:
            if other is vehicle:
                continue
            _, will_intersect, _ = are_polygons_intersecting(
                vehicle.polygon(),
                other.polygon(),
                vehicle.velocity * self.prediction_horizon,
                other.velocity * self.prediction_horizon,
            )
            collision_course_cost += (
                self.collision_course_penalty * will_intersect
            )

        reward = (
            self.w1 * progress
            - self.w3 * off_track
            - self.collision_penalty * crashed
            - collision_course_cost
        )
        return obs, reward, terminated, truncated, info 


def main():
    env = TrackReward(make_env(), w1=1.0, w3=10.0)
    try:
        model = PPO.load(
            str(MODEL_PATH),
            env=env,
            custom_objects={"learning_rate": 3e-5},
            device="cpu",
        )

        print("=== Default config ===")
        pprint.pprint(env.unwrapped.config)

        print("\n=== Observation space ===")
        print(env.observation_space)

        print("\n=== Action space ===")
        print(env.action_space)

        obs, _ = env.reset(seed=0)
        print("\nObservation shapes:", {key: value.shape for key, value in obs.items()})

        model.learn(total_timesteps=500_000, reset_num_timesteps=False)
        FINETUNED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(FINETUNED_MODEL_PATH))
    finally:
        env.close()


if __name__ == "__main__":
    main()
