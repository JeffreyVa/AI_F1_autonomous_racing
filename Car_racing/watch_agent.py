"""
Watch or record a trained agent, or score every checkpoint of a run to see how it improved.

Usage:
    python watch_agent.py                               # watch best model of latest run in a window
    python watch_agent.py --model runs/<run>/checkpoints/ppo_250000_steps.zip
    python watch_agent.py --record                      # save MP4s to <run>/videos instead of a window
    python watch_agent.py --all-checkpoints --record    # one video + score per checkpoint (before -> after)
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from Car_racing.plot_progress import latest_run
from Car_racing.racing_env import (ACTION_REPEAT, ENV_ID, FRAME_STACK, AccelSteerAction, ActionRepeat,
                        PreprocessObservation, TrueScoreTracker)
import gymnasium as gym


def build_env(render_mode: str, video_dir: Path | None, name: str, seed: int):
    def _init():
        env = gym.make(ENV_ID, render_mode=render_mode)
        if video_dir is not None:
            env = RecordVideo(env, str(video_dir), name_prefix=name, episode_trigger=lambda _: True,
                              disable_logger=True)
        env = AccelSteerAction(env)
        env = ActionRepeat(env, ACTION_REPEAT)
        env = TrueScoreTracker(env)
        env = PreprocessObservation(env)
        return env

    venv = VecFrameStack(DummyVecEnv([_init]), n_stack=FRAME_STACK)
    venv.seed(seed)
    return venv


def run_episodes(model_path: Path, episodes: int, record_dir: Path | None, seed: int) -> list[float]:
    model = PPO.load(model_path, device="cpu")
    env = build_env("rgb_array" if record_dir else "human", record_dir, model_path.stem, seed)
    scores = []
    obs = env.reset()
    while len(scores) < episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = env.step(action)
        if dones[0]:
            scores.append(float(infos[0]["raw_score"]))
            print(f"  {model_path.stem}: episode {len(scores)} score {scores[-1]:.1f}")
    env.close()
    return scores


def steps_of(path: Path) -> int:
    m = re.search(r"_(\d+)_steps", path.stem)
    return int(m.group(1)) if m else -1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=str, default=None, help="run directory (default: latest)")
    p.add_argument("--model", type=str, default=None, help="specific model .zip (default: <run>/best_model.zip)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--record", action="store_true", help="save MP4 videos instead of opening a window")
    p.add_argument("--all-checkpoints", action="store_true", help="evaluate every checkpoint in the run")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    run = Path(args.run) if args.run else (Path(args.model).parent if args.model else latest_run())
    if run.name == "checkpoints":
        run = run.parent
    video_dir = run / "videos" if args.record else None

    if args.all_checkpoints:
        ckpts = sorted((run / "checkpoints").glob("*.zip"), key=steps_of)
        rows = []
        for ck in ckpts:
            scores = run_episodes(ck, args.episodes, video_dir, args.seed)
            rows.append((steps_of(ck), np.mean(scores), np.std(scores)))
        out = run / "checkpoint_scores.csv"
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestep", "mean_score", "std_score"])
            w.writerows([(s, f"{m:.1f}", f"{sd:.1f}") for s, m, sd in rows])
        print("\nScore by training stage (same tracks for every checkpoint):")
        for s, m, sd in rows:
            print(f"  {s:>10,} steps: {m:7.1f} ± {sd:.1f}")
        print(f"Saved {out}" + (f" and videos in {video_dir}" if video_dir else ""))
    else:
        model_path = Path(args.model) if args.model else run / "best_model.zip"
        scores = run_episodes(model_path, args.episodes, video_dir, args.seed)
        print(f"Mean score over {len(scores)} episodes: {np.mean(scores):.1f}")


if __name__ == "__main__":
    main()
