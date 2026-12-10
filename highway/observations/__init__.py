"""Pluggable policy observations.

Each observation mode is a module providing:
  BASE_OBSERVATION_CONFIG  highway-env "observation" config it needs
  a gym.ObservationWrapper that builds the policy input

To add a mode, write a module like rays.py and register it in OBSERVATIONS.
"""
from copy import deepcopy

from observations import grid, rays, relative, sliced_rays


OBSERVATIONS = {
    "relative": (relative.BASE_OBSERVATION_CONFIG, relative.RoadTrafficObservation),
    "rays": (rays.BASE_OBSERVATION_CONFIG, rays.RayObservation),
    # Rays, but each ray sees cars anywhere in its slice (no gaps between
    # rays) and closing speed reads up to 40 m/s. See sliced_rays.py.
    "sliced_rays": (sliced_rays.BASE_OBSERVATION_CONFIG, sliced_rays.SlicedRayObservation),
    # Original observation, only for the old ppo_f1_agent_road_traffic_* models.
    "grid": (grid.BASE_OBSERVATION_CONFIG, grid.GridTrafficObservation),
}


def _lookup(name):
    try:
        return OBSERVATIONS[name]
    except KeyError:
        raise ValueError(
            f"Unknown observation {name!r}; choose one of {sorted(OBSERVATIONS)}"
        ) from None


def base_observation_config(name):
    return deepcopy(_lookup(name)[0])


def wrap_observation(env, name):
    return _lookup(name)[1](env)
