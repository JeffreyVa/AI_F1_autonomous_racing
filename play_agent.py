"""Watch one car drive the track with traffic.

    python play_agent.py                                   # current model, camera follows the car
    python play_agent.py models/ppo_f1_agent_road_traffic_8.zip --camera track
    python play_agent.py --track monza

The observation is worked out from the model file, so old models (e.g. the
road_traffic ones, which use the "grid" observation) load without changing
OBSERVATION. --camera track shows the whole track from a fixed camera.
"""
import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO

from env_config import ENV_ID, FINETUNED_MODEL_PATH, TRACK, SteeringRateLimit, build_env_config
from observations import OBSERVATIONS, wrap_observation
from tracks import TRACK_CHOICES


SEED = 3
CAMERA = "follow"  # "follow" (zoomed in on the car) or "track" (whole track)
TRACK_VIEW_SCREEN_SIZE = (1000, 620)  # window size for the whole-track camera


def observation_for(model):
    """Name of the observation mode whose space matches the model's."""
    for name in OBSERVATIONS:
        env = wrap_observation(gym.make(ENV_ID, config=build_env_config(name)), name)
        try:
            if env.observation_space == model.observation_space:
                return name
        finally:
            env.close()
    raise ValueError(
        f"No observation mode matches this model's input {model.observation_space}"
    )


def main():
    parser = argparse.ArgumentParser(description="Watch one car drive the track.")
    parser.add_argument(
        "model", nargs="?", default=str(FINETUNED_MODEL_PATH.with_suffix(".zip")),
        help="model .zip to watch (default: the current model)",
    )
    parser.add_argument("--camera", choices=("follow", "track"), default=CAMERA)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--track", choices=TRACK_CHOICES, default=TRACK,
        help=f"default: F1_TRACK or {TRACK!r} (mixed = random track)",
    )
    args = parser.parse_args()

    model = PPO.load(args.model, device="cpu")
    observation = observation_for(model)
    config = build_env_config(observation, camera=args.camera, track=args.track)
    if args.camera == "track":
        config["screen_width"], config["screen_height"] = TRACK_VIEW_SCREEN_SIZE
    env = SteeringRateLimit(
        wrap_observation(gym.make(ENV_ID, config=config, render_mode="human"), observation)
    )
    try:
        obs, _ = env.reset(seed=args.seed)
        print(
            f"{Path(args.model).name}: {observation} observation, "
            f"track {env.unwrapped.current_track}, camera {args.camera}"
        )
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                vehicle = env.unwrapped.vehicle
                outcome = "crashed" if vehicle.crashed else "left the track" if terminated else "time up"
                print(f"Episode over: {outcome}")
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
