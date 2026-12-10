"""Step 1: look at the racetrack environment before training anything.

Run:  python explore_env.py
"""
import pprint

import gymnasium as gym
import highway_env  # noqa: F401  (registers the highway-env environments)

ENV_ID = "racetrack-oval-v1"

env = gym.make(ENV_ID, render_mode="human")

print("=== Default config ===")
pprint.pprint(env.unwrapped.config)

print("\n=== Observation space ===")
print(env.observation_space)

print("\n=== Action space ===")
print(env.action_space)

obs, info = env.reset(seed=0)
print("\nObservation shape:", obs.shape)

# Drive randomly for a bit so you can see the track and the car
total_reward = 0.0
for step in range(300):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    if terminated or truncated:
        print(f"Episode ended at step {step}, total reward {total_reward:.2f}, "
              f"crashed={info.get('crashed')}")
        total_reward = 0.0
        obs, info = env.reset()

env.close()
