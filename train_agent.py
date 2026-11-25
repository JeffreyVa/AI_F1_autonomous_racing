import pprint

import numpy as np
import gymnasium as gym
import highway_env
from stable_baselines3 import PPO

ENV_ID = "racetrack-oval-v1"

import numpy as np
import gymnasium as gym


class TrackReward(gym.Wrapper):
    def __init__(self, env, w1=1.0, w3=10.0):
        super().__init__(env)
        self.w1 = w1
        self.w3 = w3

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

        reward = self.w1 * progress - self.w3 * off_track
        return obs, reward, terminated, truncated, info 

#render_mode="human" - to see gui
env = TrackReward(gym.make(ENV_ID), w1=1.0, w3=10.0)
model = PPO("MlpPolicy", env, verbose=1)

print("=== Default config ===")
pprint.pprint(env.unwrapped.config)

print("\n=== Observation space ===")
print(env.observation_space)

print("\n=== Action space ===")
print(env.action_space)

obs, info = env.reset(seed=0)
print("\nObservation shape:", obs.shape)

model.learn(total_timesteps=500_000)
model.save("ppo_f1_agent")

env.close()
