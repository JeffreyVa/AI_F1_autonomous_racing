import pprint

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from env_config import FINETUNED_MODEL_PATH, MODEL_DIR, MODEL_PATH, make_env
from train_agent import TrackReward


def make_training_env():
    return TrackReward(make_env(), w1=1.0, w3=10.0)


def main():
    env = make_vec_env(
        make_training_env,
        n_envs=8,
        seed=0,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "spawn"},
    )
    try:
        model = PPO.load(
            str(MODEL_PATH),
            env=env,
            custom_objects={
                "learning_rate": 3e-5,
                "n_steps": 256,
                "batch_size": 64,
            },
            device="cpu",
        )

        print("=== Default config ===")
        pprint.pprint(env.get_attr("config")[0])

        print("\n=== Observation space ===")
        print(env.observation_space)

        print("\n=== Action space ===")
        print(env.action_space)

        obs = env.reset()
        print(
            "\nObservation shapes:",
            {key: value.shape for key, value in obs.items()},
        )

        model.learn(total_timesteps=500_000, reset_num_timesteps=False)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(FINETUNED_MODEL_PATH))
    finally:
        env.close()


if __name__ == "__main__":
    main()
