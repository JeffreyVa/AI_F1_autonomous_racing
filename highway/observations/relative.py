"""Relative-positioning observation.

Policy input (dict):
  "road":    ego-aligned occupancy grid, channels [presence, on_road],
             12 m behind to 36 m ahead, 18 m to each side, 3 m cells.
  "traffic": nearest cars in the ego frame (see EgoFrameTrafficObservation).
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces


# highway-env's own observation for this mode: becomes the "road" entry.
BASE_OBSERVATION_CONFIG = {
    "type": "OccupancyGrid",
    "features": ["presence", "on_road"],
    "grid_size": [[-12, 36], [-18, 18]],
    "grid_step": [3, 3],
    "as_image": False,
    "align_to_vehicle_axes": True,
}

# Normalization ranges sized for this track (~100-150 m long, 5 m lanes),
# instead of highway-env's defaults (+-200 m, +-80 m/s).
X_RANGE = 50.0  # metres ahead / behind
Y_RANGE = 10.0  # metres to the left / right
RELATIVE_SPEED_RANGE = 20.0  # m/s, for other cars' velocity relative to ego
EGO_SPEED_RANGE = 40.0  # m/s, for ego's own speed


class EgoFrameTrafficObservation:
    """Nearby cars in the ego car's frame: x = ahead, y = sideways.

    Rows: ego first, then the closest other vehicles (in front or behind),
    padded with zeros. Columns: [presence, x, y, vx, vy], all in [-1, 1].
    For other cars, x/y are relative position and vx/vy are relative
    velocity, rotated by the ego heading so "directly ahead in my lane" is
    always x > 0, y ~ 0 no matter where on the oval the ego is.
    The ego row holds its own velocity in its own frame.
    """

    FEATURES = ["presence", "x", "y", "vx", "vy"]

    def __init__(self, env, vehicles_count=5, max_distance=X_RANGE):
        self.env = env
        self.vehicles_count = vehicles_count
        self.max_distance = max_distance

    def space(self):
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.vehicles_count, len(self.FEATURES)),
            dtype=np.float32,
        )

    def observe(self):
        base_env = self.env.unwrapped
        ego = base_env.vehicle
        obs = np.zeros(
            (self.vehicles_count, len(self.FEATURES)), dtype=np.float32
        )
        if ego is None or base_env.road is None:
            return obs

        cos_h, sin_h = np.cos(ego.heading), np.sin(ego.heading)
        # World -> ego frame rotation (rows: forward axis, left axis).
        to_ego = np.array([[cos_h, sin_h], [-sin_h, cos_h]])

        ego_velocity = to_ego @ ego.velocity
        obs[0] = [
            1.0,
            0.0,
            0.0,
            ego_velocity[0] / EGO_SPEED_RANGE,
            ego_velocity[1] / EGO_SPEED_RANGE,
        ]

        others = []
        for vehicle in base_env.road.vehicles:
            if vehicle is ego:
                continue
            offset = vehicle.position - ego.position
            distance = float(np.linalg.norm(offset))
            if distance <= self.max_distance:
                others.append((distance, vehicle, offset))
        others.sort(key=lambda item: item[0])

        for row, (_, vehicle, offset) in enumerate(
            others[: self.vehicles_count - 1], start=1
        ):
            position = to_ego @ offset
            velocity = to_ego @ (vehicle.velocity - ego.velocity)
            obs[row] = [
                1.0,
                position[0] / X_RANGE,
                position[1] / Y_RANGE,
                velocity[0] / RELATIVE_SPEED_RANGE,
                velocity[1] / RELATIVE_SPEED_RANGE,
            ]

        return np.clip(obs, -1.0, 1.0)


class RoadTrafficObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.traffic_observation = EgoFrameTrafficObservation(env)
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
