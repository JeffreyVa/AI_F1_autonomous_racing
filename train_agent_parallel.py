import pprint
from statistics import fmean

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from env_config import FINETUNED_MODEL_PATH, MODEL_DIR, MODEL_PATH, make_env
from train_agent import TrackReward


EVALUATION_SEEDS = range(1000, 1050)


def make_training_env():
    return TrackReward(make_env(), w1=1.0, w3=10.0)


def evaluate_episode_length_mean(model):
    env = make_env()
    episode_lengths = []
    try:
        for seed in EVALUATION_SEEDS:
            obs, _ = env.reset(seed=seed)
            episode_length = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)
                episode_length += 1
                if terminated or truncated:
                    episode_lengths.append(episode_length)
                    break
    finally:
        env.close()

    return fmean(episode_lengths)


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
                "learning_rate": 1e-5,
                "n_steps": 256,
                "batch_size": 64,
            },
            device="cpu",
        )

        baseline_len_mean = evaluate_episode_length_mean(model)
        print(f"\nEvaluation episode length mean before training: {baseline_len_mean:.1f}")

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

        model.learn(total_timesteps=200_000, reset_num_timesteps=False)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(FINETUNED_MODEL_PATH))

        trained_len_mean = evaluate_episode_length_mean(model)
        delta = trained_len_mean - baseline_len_mean
        print(f"Evaluation episode length mean after training: {trained_len_mean:.1f}")
        print(f"Evaluation episode length mean delta: {delta:+.1f} steps")
    finally:
        env.close()


if __name__ == "__main__":
    main()
