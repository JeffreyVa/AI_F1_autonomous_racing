from stable_baselines3 import PPO
from env_config import MODEL_PATH, make_env

env = make_env(render_mode="human")
model = PPO.load(str(MODEL_PATH), env=env)

try:
    obs, _ = env.reset(seed=0)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
finally:
    env.close()