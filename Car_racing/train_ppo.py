"""
Train a PPO agent to drive CarRacing-v3.

Usage:
    python train_ppo.py                         # default: 3M steps, 16 parallel envs
    python train_ppo.py --timesteps 500000      # shorter run
    python train_ppo.py --resume runs/<run>/checkpoints/ppo_1000000_steps.zip

Everything for a run is written to runs/ppo_carracing_<timestamp>/:
    train_episodes.csv   true game score of every training episode
    eval_scores.csv      periodic evaluation of the deterministic policy on 10 fixed tracks
    learning_curve.png   plot of both (refreshed after every evaluation)
    checkpoints/         model snapshots, so you can watch the agent at any stage
    best_model.zip       highest evaluation score so far
    final_model.zip      model at the end of training
    config.json          hyperparameters used
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecNormalize

from Car_racing.plot_progress import plot_run
from Car_racing.racing_env import make_vec_env

EVAL_SEED = 10_000  # evaluation always uses the same set of tracks -> comparable scores over time


def linear_schedule(initial: float):
    return lambda progress_remaining: progress_remaining * initial


class ProgressRecorder(BaseCallback):
    """Logs the true game score of every training episode and periodically evaluates the policy."""

    def __init__(self, run_dir: Path, eval_env, eval_freq: int, n_eval_episodes: int, verbose: int = 1):
        super().__init__(verbose)
        self.run_dir = run_dir
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.next_eval = 0
        self.best_mean = -np.inf
        self.recent = deque(maxlen=100)
        self.episodes = 0
        self.start_time = time.time()

        self.train_file = (run_dir / "train_episodes.csv").open("a", newline="")
        self.train_writer = csv.writer(self.train_file)
        self.eval_file = (run_dir / "eval_scores.csv").open("a", newline="")
        self.eval_writer = csv.writer(self.eval_file)
        if self.train_file.tell() == 0:
            self.train_writer.writerow(["timestep", "episode", "score", "early_stop", "wall_time_s"])
        if self.eval_file.tell() == 0:
            self.eval_writer.writerow(["timestep", "mean_score", "std_score", "min_score", "max_score", "wall_time_s"])

    def _on_training_start(self) -> None:
        self.next_eval = self.num_timesteps  # evaluate the starting policy as a baseline
        self.model.save(self.run_dir / "checkpoints" / f"ppo_{self.num_timesteps}_steps")

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "raw_score" in info:
                self.episodes += 1
                score = float(info["raw_score"])
                self.recent.append(score)
                self.train_writer.writerow([self.num_timesteps, self.episodes, f"{score:.2f}",
                                            int(info.get("early_stop", False)),
                                            f"{time.time() - self.start_time:.0f}"])
        if self.recent:
            self.logger.record("rollout/true_score_mean100", float(np.mean(self.recent)))

        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval = self.num_timesteps + self.eval_freq
        return True

    def _evaluate(self) -> None:
        self.eval_env.seed(EVAL_SEED)
        scores, _ = evaluate_policy(self.model, self.eval_env, n_eval_episodes=self.n_eval_episodes,
                                    deterministic=True, return_episode_rewards=True, warn=False)
        scores = np.asarray(scores)
        mean, std = float(scores.mean()), float(scores.std())
        self.eval_writer.writerow([self.num_timesteps, f"{mean:.2f}", f"{std:.2f}", f"{scores.min():.2f}",
                                   f"{scores.max():.2f}", f"{time.time() - self.start_time:.0f}"])
        self.eval_file.flush()
        self.train_file.flush()
        self.logger.record("eval/mean_score", mean)

        tag = ""
        if mean > self.best_mean:
            self.best_mean = mean
            self.model.save(self.run_dir / "best_model")
            tag = "  <- new best, saved best_model.zip"
        if self.verbose:
            train_avg = f"{np.mean(self.recent):7.1f}" if self.recent else "    n/a"
            print(f"[eval] step {self.num_timesteps:>9,} | eval score {mean:7.1f} +/- {std:5.1f} "
                  f"| training avg(100) {train_avg} | episodes {self.episodes}{tag}", flush=True)
        try:
            plot_run(self.run_dir)
        except Exception as exc:  # plotting must never kill a long training run
            print(f"[plot] failed: {exc}")

    def _on_training_end(self) -> None:
        self._evaluate()
        self.train_file.close()
        self.eval_file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timesteps", type=int, default=3_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--eval-freq", type=int, default=50_000, help="evaluate every N agent steps")
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--checkpoint-freq", type=int, default=250_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None, help="path to a saved model .zip to continue from")
    parser.add_argument("--run-dir", type=str, default=None, help="reuse an existing run directory (with --resume)")
    args = parser.parse_args()

    # env worker processes are idle during PPO updates, so give the update almost all cores
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    root = Path(__file__).parent
    run_dir = Path(args.run_dir) if args.run_dir else root / "runs" / f"ppo_carracing_{datetime.now():%Y%m%d_%H%M%S}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    # Rollout of n_envs * n_steps = 4096 transitions per PPO update.
    n_steps = max(64, 4096 // args.n_envs)
    hyperparams = dict(
        policy="CnnPolicy",
        n_steps=n_steps,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        learning_rate=1e-4,  # linearly decayed to 0
        # generalized State-Dependent Exploration: smooth, correlated exploration noise
        # works much better than independent per-step Gaussian noise for steering.
        use_sde=True,
        sde_sample_freq=4,
    )
    policy_kwargs = dict(log_std_init=-2, ortho_init=False, activation_fn=nn.GELU,
                         net_arch=dict(pi=[256], vf=[256]))
    (run_dir / "config.json").write_text(json.dumps(
        {**hyperparams, "policy_kwargs": {**policy_kwargs, "activation_fn": "GELU"}, **vars(args)}, indent=2))

    train_env = make_vec_env(args.n_envs, training=True, seed=args.seed)
    # Normalise rewards only (pixel observations are scaled to [0,1] by the CNN policy itself).
    train_env = VecNormalize(train_env, norm_obs=False, norm_reward=True, gamma=hyperparams["gamma"])
    eval_env = make_vec_env(min(args.eval_episodes, 5), training=False, seed=EVAL_SEED)

    if args.resume:
        model = PPO.load(args.resume, env=train_env, device="cpu")
        print(f"Resumed from {args.resume} at step {model.num_timesteps:,}")
    else:
        lr = hyperparams.pop("learning_rate")
        model = PPO(env=train_env, learning_rate=linear_schedule(lr), policy_kwargs=policy_kwargs,
                    seed=args.seed, device="cpu", verbose=1, **hyperparams)

    callbacks = CallbackList([
        ProgressRecorder(run_dir, eval_env, args.eval_freq, args.eval_episodes),
        CheckpointCallback(save_freq=max(1, args.checkpoint_freq // args.n_envs),
                           save_path=str(run_dir / "checkpoints"), name_prefix="ppo"),
    ])
    print(f"Run directory: {run_dir}")
    try:
        model.learn(total_timesteps=args.timesteps, callback=callbacks,
                    reset_num_timesteps=not args.resume, progress_bar=False)
    except KeyboardInterrupt:
        print("Interrupted - saving current model.")
    finally:
        model.save(run_dir / "final_model")
        train_env.close()
        eval_env.close()
        print(f"Saved final model. Learning curve: {run_dir / 'learning_curve.png'}")


if __name__ == "__main__":
    main()
