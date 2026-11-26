import pprint

import numpy as np
import gymnasium as gym
import highway_env
from stable_baselines3 import PPO

ENV_ID = "racetrack-oval-v1"

import numpy as np
import gymnasium as gym


class TrackReward(gym.Wrapper):
    def __init__(self, env, w1=1.0, w3=10.0, collision_penalty=10.0):
        super().__init__(env)
        self.w1 = w1
        self.w3 = w3
        self.collision_penalty = collision_penalty

    def step(self, action):
        vehicle = self.unwrapped.vehicle
        old_position = vehicle.position.copy()
        old_heading = vehicle.heading

        obs, _old_reward, terminated, truncated, info = self.env.step(action)

        vehicle = self.unwrapped.vehicle
        forward = np.array([np.cos(old_heading), np.sin(old_heading)])
        displacement = vehicle.position - old_position
        progress = max(0.0, float(np.dot(displacement, forward)))
        off_track = float(not vehicle.on_road)
        crashed = float(vehicle.crashed)

        reward = (
            self.w1 * progress
            - self.w3 * off_track
            - self.collision_penalty * crashed
        )
        return obs, reward, terminated, truncated, info 

#render_mode="human" - to see gui
env = TrackReward(gym.make(
        ENV_ID,
        config={
            "action": {
                "type": "ContinuousAction",
                "longitudinal": True,
                "lateral": True,
                "dynamical": True,
            }
        },
    ), w1=1.0, w3=10.0)
model = PPO.load(
    "ppo_f1_agent_collision_aware",
    env=env,
    custom_objects={"learning_rate": 3e-5},
)

print("=== Default config ===")
pprint.pprint(env.unwrapped.config)

print("\n=== Observation space ===")
print(env.observation_space)

print("\n=== Action space ===")
print(env.action_space)

obs, info = env.reset(seed=0)
print("\nObservation shape:", obs.shape)

model.learn(total_timesteps=200_000)
model.save("ppo_f1_agent_collision_aware_2")

env.close()
