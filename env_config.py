import os
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import highway_env
import numpy as np

from observations import base_observation_config, wrap_observation
from collision_consistent_env import CollisionConsistentRacetrackEnvOval


ENV_ID = "racetrack-oval-collision-consistent-v0"
if ENV_ID not in gym.registry:
    gym.register(
        id=ENV_ID,
        entry_point=CollisionConsistentRacetrackEnvOval,
    )
# ---- Experiment switches -------------------------------------------------
# Which policy observation to use: "rays" or "relative" (see observations/).
# Can be overridden per run:  F1_OBSERVATION=relative python train_agent_parallel.py
OBSERVATION = os.environ.get("F1_OBSERVATION", "rays")
# Which track: "mixed" (a random track every episode, so one model learns
# them all), "oval" or "monza" (see tracks.py). Per run:
#   F1_TRACK=monza python play_four_car_race.py
TRACK = os.environ.get("F1_TRACK", "mixed")
# Tracks every evaluation reports on, one result (and log row) per track.
EVALUATION_TRACKS = ("oval", "monza")

ENV_CONFIG = {
    "action": {
        "type": "ContinuousAction",
        "longitudinal": True,
        "lateral": True,
        "dynamical": True,
    },
    "other_vehicles": 3,  # IDM traffic cars in single-agent training
    "track": TRACK,
}

MODEL_DIR = Path(__file__).resolve().parent / "models"
# One model per observation, so switching never overwrites the other.
# (Models up to ppo_f1_agent_road_traffic_9 use the original "grid"
# observation; play_agent.py detects it from the model file.)
# The same model drives every track (TRACK only changes where it trains).
MODEL_PATH = MODEL_DIR / f"ppo_f1_agent_{OBSERVATION}"
# Best model on the oval (fixed race-evaluation opponent there).
BEST_OVAL_MODEL = MODEL_DIR / f"ppo_f1_agent_{OBSERVATION}_best_3011k.zip"
FINETUNED_MODEL_PATH = MODEL_PATH


def build_env_config(observation=None, **overrides):
    """ENV_CONFIG plus the highway-env observation the chosen mode needs."""
    config = deepcopy(ENV_CONFIG)
    # Full dict required: highway-env merges config shallowly.
    config["observation"] = base_observation_config(observation or OBSERVATION)
    config.update(overrides)
    return config


class SteeringRateLimit(gym.ActionWrapper):
    def __init__(self, env, max_change_per_step=0.6):
        super().__init__(env)
        self.max_change_per_step = max_change_per_step
        self.previous_steering = 0.0

    def reset(self, **kwargs):
        self.previous_steering = 0.0
        return self.env.reset(**kwargs)

    def action(self, action):
        limited_action = np.asarray(action).copy()
        steering = np.clip(
            limited_action[1],
            self.previous_steering - self.max_change_per_step,
            self.previous_steering + self.max_change_per_step,
        )
        limited_action[1] = steering
        self.previous_steering = float(steering)
        return limited_action


def make_env(render_mode=None, observation=None, track=None):
    """Single-car env. track: "oval", "monza" or "mixed" (default TRACK)."""
    observation = observation or OBSERVATION
    env_kwargs = {}
    if render_mode is not None:
        env_kwargs["render_mode"] = render_mode

    env = gym.make(
        ENV_ID,
        config=build_env_config(observation, track=track or TRACK),
        **env_kwargs,
    )
    env = wrap_observation(env, observation)
    return SteeringRateLimit(env)
