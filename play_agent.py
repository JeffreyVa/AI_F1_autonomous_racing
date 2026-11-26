import gymnasium as gym
import highway_env
from stable_baselines3 import PPO

env = gym.make(
    "racetrack-oval-v1",
    render_mode="human",
    config={
        "action": {
            "type": "ContinuousAction",
            "longitudinal": True,
            "lateral": True,
            "dynamical": True,
        }
    },
)
model = PPO.load("ppo_f1_agent_collision_aware_2", env=env)

try:
    obs, _ = env.reset(seed=0)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
finally:
    env.close()