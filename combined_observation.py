import gymnasium as gym
from gymnasium import spaces
from highway_env.envs.common.observation import KinematicObservation


class RoadTrafficObservation(gym.ObservationWrapper):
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
