from stable_baselines3 import PPO
from env_config import FINETUNED_MODEL_PATH, make_env, MODEL_PATH

env = make_env(render_mode="human")
model = PPO.load(str(FINETUNED_MODEL_PATH), env=env)

try:
    obs, _ = env.reset(seed=0)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
finally:
    env.close()