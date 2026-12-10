"""Vision-ray observation.

Rays are cast from the ego car's centre in directions fixed to the car
(0 deg = straight ahead, positive = to the left). Each ray stops at the
first track edge, so the car can see down the track but not across the
infield. Cars hidden behind a wall are not seen.

Policy input (dict):
  "rays": shape (n_rays, 3), per ray:
          [wall_distance, car_distance, car_closing_speed]
          distances are divided by MAX_RANGE (1.0 = nothing within range);
          closing speed is divided by CLOSING_SPEED_RANGE, positive means
          the car hit by that ray is getting closer, 0 if no car.
  "ego":  [forward_speed / EGO_SPEED_RANGE, steering / STEERING_RANGE].
          steering is the front-wheel angle (positive = right, like the
          steering action), so the car knows where its wheels point.
          (Until Dec 2026 the second value was lateral speed computed from
          highway-env's Vehicle.velocity, which ignores slip and so points
          along the heading: that input was always 0.)
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from highway_env import utils
from highway_env.road.lane import StraightLane


# Metres a ray can see. Braking from top speed (40 m/s) for a hairpin at
# 5 m/s^2 takes ~120 m; at 60 m the car saw slow corners too late on the
# long real-size straights. 150 m is ~4 s of warning at top speed.
MAX_RANGE = 150.0
CLOSING_SPEED_RANGE = 20.0  # m/s
EGO_SPEED_RANGE = 40.0  # m/s (highway-env's Vehicle.MAX_SPEED)
STEERING_RANGE = np.pi / 4  # rad (highway-env's ContinuousAction.STEERING_RANGE)
EGO_STEERING_INDEX = 1  # position of the steering angle in "ego"
EDGE_SAMPLE_SPACING = 1.0  # metres between points on the track-edge polyline

# Denser forward: 21 rays from -60 to +60 deg (6 deg apart), plus 11 rays
# covering the sides and rear (20 deg apart). 32 rays total.
DEFAULT_RAY_ANGLES_DEG = tuple(np.linspace(-60.0, 60.0, 21)) + tuple(
    np.arange(80.0, 281.0, 20.0)
)

# highway-env still computes its own observation every step even though this
# wrapper ignores it, so use the cheapest one available.
BASE_OBSERVATION_CONFIG = {
    "type": "Kinematics",
    "vehicles_count": 2,
    "features": ["presence"],
}


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def ray_segment_distances(origin, directions, starts, ends):
    """Distance along each ray to the nearest segment it crosses.

    origin: (2,), directions: (R, 2) unit vectors, starts/ends: (S, 2).
    Returns (R,) distances, inf where a ray hits nothing.
    """
    if len(starts) == 0:
        return np.full(len(directions), np.inf)
    seg = ends - starts  # (S, 2)
    to_start = starts - origin  # (S, 2)
    d = directions[:, None, :]  # (R, 1, 2)
    denom = _cross(d, seg[None, :, :])  # (R, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(to_start[None, :, :], seg[None, :, :]) / denom
        u = _cross(to_start[None, :, :], d) / denom
    hit = (np.abs(denom) > 1e-9) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
    return np.where(hit, t, np.inf).min(axis=1)


def track_edge_segments(network, spacing=EDGE_SAMPLE_SPACING):
    """Polyline segments along the inner and outer edges of the track.

    For every road segment, the walls are the outside edge of its first lane
    and of its last lane (the edge facing away from the other lanes).
    Returns (starts, ends), each (S, 2).
    """
    starts, ends = [], []
    for from_node, to_nodes in network.graph.items():
        for to_node, lanes in to_nodes.items():
            boundary = []
            if len(lanes) == 1:
                boundary = [(lanes[0], -1.0), (lanes[0], 1.0)]
            else:
                for lane, neighbour in ((lanes[0], lanes[1]), (lanes[-1], lanes[-2])):
                    mid = neighbour.position(neighbour.length / 2, 0.0)
                    _, neighbour_lateral = lane.local_coordinates(mid)
                    boundary.append((lane, -np.sign(neighbour_lateral)))
            for lane, side in boundary:
                # A straight edge is one segment; curves are sampled every `spacing` m.
                if isinstance(lane, StraightLane):
                    count = 2
                else:
                    count = max(2, int(np.ceil(lane.length / spacing)) + 1)
                points = np.array(
                    [
                        lane.position(s, side * lane.width_at(s) / 2)
                        for s in np.linspace(0.0, lane.length, count)
                    ]
                )
                starts.append(points[:-1])
                ends.append(points[1:])
    return np.concatenate(starts), np.concatenate(ends)


class RayObservation(gym.ObservationWrapper):
    closing_speed_range = CLOSING_SPEED_RANGE  # m/s that reads as 1.0

    def __init__(
        self,
        env,
        ray_angles_deg=DEFAULT_RAY_ANGLES_DEG,
        max_range=MAX_RANGE,
    ):
        super().__init__(env)
        self.ray_angles = np.deg2rad(np.asarray(ray_angles_deg, dtype=float))
        self.max_range = max_range
        self._edge_cache_road = None
        self._edges = None
        self.observation_space = spaces.Dict(
            {
                "rays": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(len(self.ray_angles), 3),
                    dtype=np.float32,
                ),
                "ego": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
            }
        )

    def _track_edges(self):
        road = self.env.unwrapped.road
        if road is not self._edge_cache_road:  # new road after each reset
            starts, ends = track_edge_segments(road.network)
            # midpoints and half-lengths, to skip segments out of ray range
            self._edges = (starts, ends, (starts + ends) / 2, np.linalg.norm(ends - starts, axis=1) / 2)
            self._edge_cache_road = road
        return self._edges

    def _edges_in_range(self, position):
        """Edge segments that could be within max_range of `position`.

        Real-size tracks have thousands of edge segments; only those near the
        car can be hit, and readings are capped at max_range anyway, so this
        changes no reading."""
        starts, ends, mids, half = self._track_edges()
        near = np.linalg.norm(mids - position, axis=1) <= self.max_range + half
        return starts[near], ends[near]

    def ray_directions(self, heading):
        angles = heading + self.ray_angles
        return np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def cast(self):
        """Raw (unnormalised) ray readings for the current ego vehicle.

        Returns wall_distance (R,), car_distance (R,), closing_speed (R,);
        distances are capped at max_range.
        """
        base_env = self.env.unwrapped
        ego = base_env.vehicle
        directions = self.ray_directions(ego.heading)

        edge_starts, edge_ends = self._edges_in_range(ego.position)
        wall = ray_segment_distances(ego.position, directions, edge_starts, edge_ends)

        car = np.full(len(directions), np.inf)
        closing = np.zeros(len(directions))
        for vehicle in base_env.road.vehicles:
            if vehicle is ego:
                continue
            if np.linalg.norm(vehicle.position - ego.position) > self.max_range + vehicle.LENGTH:
                continue
            corners = np.asarray(
                utils.rect_corners(
                    vehicle.position, vehicle.LENGTH, vehicle.WIDTH, vehicle.heading
                )
            )
            distance = ray_segment_distances(
                ego.position, directions, corners, np.roll(corners, -1, axis=0)
            )
            closer = distance < car
            car[closer] = distance[closer]
            relative_velocity = vehicle.velocity - ego.velocity
            closing[closer] = -(directions[closer] @ relative_velocity)

        hidden = car >= wall  # behind a track edge
        car[hidden] = np.inf
        closing[hidden] = 0.0

        return (
            np.minimum(wall, self.max_range),
            np.minimum(car, self.max_range),
            closing,
        )

    def observation(self, observation):
        ego = self.env.unwrapped.vehicle
        wall, car, closing = self.cast()
        rays = np.stack(
            [
                wall / self.max_range,
                car / self.max_range,
                closing / self.closing_speed_range,
            ],
            axis=1,
        )
        steering = ego.action.get("steering", 0.0) if isinstance(ego.action, dict) else 0.0
        return {
            "rays": np.clip(rays, -1.0, 1.0).astype(np.float32),
            "ego": np.clip(
                np.array([ego.speed / EGO_SPEED_RANGE, steering / STEERING_RANGE]), -1.0, 1.0
            ).astype(np.float32),
        }
