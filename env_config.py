from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import highway_env

from combined_observation import RoadTrafficObservation


ENV_ID = "racetrack-oval-v1"
ENV_CONFIG = {
    "action": {
        "type": "ContinuousAction",
        "longitudinal": True,
        "lateral": True,
        "dynamical": True,
    }
}
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "ppo_f1_agent_road_traffic"


def make_env(render_mode=None):
    env_kwargs = {}
    if render_mode is not None:
        env_kwargs["render_mode"] = render_mode

    env = gym.make(
        ENV_ID,
        config=deepcopy(ENV_CONFIG),
        **env_kwargs,
    )
    return RoadTrafficObservation(env)
