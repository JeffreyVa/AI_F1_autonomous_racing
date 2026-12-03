"""Original grid observation (the ppo_f1_agent_road_traffic_* models).

This is the observation those models were trained with, before the
observations were made pluggable. Use it to load and watch them.

Policy input (dict):
  "road":    ego-aligned occupancy grid, channels [presence, on_road],
             18 m around the car in every direction, 3 m cells (12 x 12).
             (highway-env's default racetrack observation.)
  "traffic": highway-env's KinematicObservation of the 5 nearest vehicles,
             [presence, x, y, vx, vy] relative to the ego, in world axes
             (not rotated into the car's frame), using highway-env's ranges.
"""
from gymnasium import spaces
import gymnasium as gym
from highway_env.envs.common.observation import KinematicObservation


BASE_OBSERVATION_CONFIG = {
    "type": "OccupancyGrid",
    "features": ["presence", "on_road"],
    "grid_size": [[-18, 18], [-18, 18]],
    "grid_step": [3, 3],
    "as_image": False,
    "align_to_vehicle_axes": True,
}


class GridTrafficObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.traffic_observation = KinematicObservation(
            env.unwrapped,
            features=["presence", "x", "y", "vx", "vy"],
            vehicles_count=5,
            absolute=False,
            see_behind=True,
            include_obstacles=False,
        )
        self.observation_space = spaces.Dict(
            {
                "road": env.observation_space,
                "traffic": self.traffic_observation.space(),
            }
        )

    def observation(self, observation):
        return {
            "road": observation,
            "traffic": self.traffic_observation.observe(),
        }
