import pprint
import shutil

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from env_config import EVALUATION_TRACKS, FINETUNED_MODEL_PATH, MODEL_DIR, MODEL_PATH, TRACK, make_env
from evaluation import EVALUATION_WORKERS, LOG_PATH, append_to_log, evaluate_runs
from train_agent import TrackReward


# ---- Training knobs ------------------------------------------------------
N_ENVS = 8  # parallel simulator processes
TOTAL_TIMESTEPS = 500_000  # per run; runs continue from the saved model

# Reward (see TrackReward in train_agent.py)
PROGRESS_WEIGHT = 1.0  # reward per metre driven along the track
OFF_TRACK_PENALTY = 10.0
CRASH_PENALTY = 10.0

# Discount factor: how far ahead the car "looks" (about 1 / (1 - GAMMA)
# steps). 0.99 ~ 100 steps (20 s), 0.995 ~ 200 steps (40 s). Higher makes
# a crash cost more of the future, so the car should take fewer risks.
GAMMA = 0.99  # SB3 default

# Added to snapshot names so runs branching from the same model don't
# overwrite each other, e.g. "gamma0.995" -> ppo_f1_agent_rays_2007k_gamma0.995.zip.
RUN_LABEL = "real4_lr5e-5"  # Monza, Silverstone, Shanghai, Spa at real size

# Used when MODEL_PATH does not exist yet (fresh model).
NEW_MODEL_KWARGS = {
    "learning_rate": 3e-4,
    "n_steps": 256,
    "batch_size": 64,
    "ent_coef": 0.005,  # keep exploring so swerves can be discovered
    "gamma": GAMMA,
}
# Overrides applied when continuing an existing model.
FINETUNE_OVERRIDES = {
    "learning_rate": 5e-5,
    "n_steps": 1024,
    "batch_size": 64,
    "gamma": GAMMA,
}


def make_training_env():
    return TrackReward(
        make_env(),
        w1=PROGRESS_WEIGHT,
        w3=OFF_TRACK_PENALTY,
        collision_penalty=CRASH_PENALTY,
    )


def snapshot_path(num_timesteps, label="", model_path=MODEL_PATH):
    """models/<model name>_<total steps in thousands>k[_<label>].zip"""
    suffix = f"_{label}" if label else ""
    return MODEL_DIR / f"{model_path.name}_{round(num_timesteps / 1000)}k{suffix}.zip"


def back_up_existing_model(model, model_path=MODEL_PATH):
    """Keep a snapshot of the model as loaded, before this run changes it."""
    source = model_path.with_suffix(".zip")
    target = snapshot_path(model.num_timesteps, model_path=model_path)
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

        print(f"Training on: {TRACK}")
        print(f"Evaluating on {EVALUATION_WORKERS} worker processes")
        baseline = dict(zip(EVALUATION_TRACKS, evaluate_runs(
            model, [(track, True) for track in EVALUATION_TRACKS]
        )))
        for track, result in baseline.items():
            print(f"\nEvaluation before training ({track}): {result}")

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
        snapshot = snapshot_path(model.num_timesteps, RUN_LABEL)
        model.save(str(snapshot))  # permanent copy of this point in training
        print(f"Saved {FINETUNED_MODEL_PATH.name}.zip and snapshot {snapshot.name}")

        settings = {
            "learning_rate": model.learning_rate,
            "gamma": model.gamma,
            "crash_penalty": CRASH_PENALTY,
            "off_track_penalty": OFF_TRACK_PENALTY,
            "run_label": RUN_LABEL,
        }
        runs = [(track, deterministic) for track in EVALUATION_TRACKS for deterministic in (True, False)]
        results = dict(zip(runs, evaluate_runs(model, runs)))  # all episodes in one pool
        for track in EVALUATION_TRACKS:
            trained, trained_noisy = results[track, True], results[track, False]
            print(f"\n[{track}] Evaluation before training: {baseline[track]}")
            print(f"[{track}] Evaluation after training:  {trained}")
            print(f"[{track}] After training, with noise: {trained_noisy}")
            append_to_log(
                snapshot.stem,
                model.num_timesteps,
                trained,
                trained_noisy,
                settings=settings,
                track=track,
            )
        print(f"Logged to {LOG_PATH} (one row per track)")
    finally:
        env.close()


if __name__ == "__main__":
    main()
