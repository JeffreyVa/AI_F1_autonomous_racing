import pprint
import shutil

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from env_config import FINETUNED_MODEL_PATH, MODEL_DIR, MODEL_PATH, make_env
from evaluation import evaluate_model
from train_agent import TrackReward


# ---- Training knobs ------------------------------------------------------
N_ENVS = 8  # parallel simulator processes
TOTAL_TIMESTEPS = 500_000  # per run; runs continue from the saved model

# Reward (see TrackReward in train_agent.py)
PROGRESS_WEIGHT = 1.0  # reward per metre driven along the track
OFF_TRACK_PENALTY = 10.0
CRASH_PENALTY = 10.0

# Used when MODEL_PATH does not exist yet (fresh model).
NEW_MODEL_KWARGS = {
    "learning_rate": 3e-4,
    "n_steps": 256,
    "batch_size": 64,
    "ent_coef": 0.005,  # keep exploring so swerves can be discovered
}
# Overrides applied when continuing an existing model.
FINETUNE_OVERRIDES = {
    "learning_rate": 3e-4,
    "n_steps": 256,
    "batch_size": 64,
}


def make_training_env():
    return TrackReward(
        make_env(),
        w1=PROGRESS_WEIGHT,
        w3=OFF_TRACK_PENALTY,
        collision_penalty=CRASH_PENALTY,
    )


def snapshot_path(num_timesteps):
    """models/<model name>_<total steps in thousands>k.zip"""
    return MODEL_DIR / f"{MODEL_PATH.name}_{round(num_timesteps / 1000)}k.zip"


def back_up_existing_model(model):
    """Keep a snapshot of the model as loaded, before this run changes it."""
    source = MODEL_PATH.with_suffix(".zip")
    target = snapshot_path(model.num_timesteps)
    if source.exists() and not target.exists():
        shutil.copy2(source, target)
        print(f"Backed up {source.name} -> {target.name}")


def load_or_create_model(env):
    if MODEL_PATH.with_suffix(".zip").exists():
        print(f"Fine-tuning existing model {MODEL_PATH.name}")
        return PPO.load(
            str(MODEL_PATH),
            env=env,
            custom_objects=FINETUNE_OVERRIDES,
            device="cpu",
        )

    print(f"No model at {MODEL_PATH.name}; training a fresh one")
    return PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        device="cpu",
        **NEW_MODEL_KWARGS,
    )


def main():
    env = make_vec_env(
        make_training_env,
        n_envs=N_ENVS,
        seed=0,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "spawn"},
    )
    try:
        model = load_or_create_model(env)
        back_up_existing_model(model)

        baseline = evaluate_model(model)
        print(f"\nEvaluation before training: {baseline}")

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

        model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=False)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(FINETUNED_MODEL_PATH))  # latest, used by other scripts
        snapshot = snapshot_path(model.num_timesteps)
        model.save(str(snapshot))  # permanent copy of this point in training
        print(f"Saved {FINETUNED_MODEL_PATH.name}.zip and snapshot {snapshot.name}")

        trained = evaluate_model(model)
        print(f"\nEvaluation before training: {baseline}")
        print(f"Evaluation after training:  {trained}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
