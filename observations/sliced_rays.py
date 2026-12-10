"""Sliced-ray observation: the "rays" observation, but cars are seen in slices.

Same inputs, same shape and same meaning as observations/rays.py (see there);
the wall readings, speed and steering are computed exactly the same way. Two
things differ, both about other cars:

1. Each ray owns a slice (wedge) of directions around it, reaching halfway to
   the neighbouring ray on each side, so the slices cover all 360 degrees with
   no gaps. A ray's car reading is the nearest visible car anywhere in its
   slice, not only a car its thin line happens to touch. With "rays", a 2 m
   wide car between two forward rays (6 deg apart) was invisible until ~30 m
   away, which left no time to brake from top speed; here it's seen at any
   distance within range. A car that spans several slices (e.g. a close one)
   shows up in each of them. A car hidden behind a track edge stays hidden.
2. Closing speed reads as 1.0 at 40 m/s instead of 20 m/s. Closing on slow
   traffic happens at 25-30 m/s, which "rays" clipped to 1.0.
"""
import numpy as np
from highway_env import utils

from observations.rays import (
    BASE_OBSERVATION_CONFIG,  # noqa: F401  (registry reads it from here)
    RayObservation,
    ray_segment_distances,
)

CLOSING_SPEED_RANGE = 40.0  # m/s, about the car's top speed


def _wrap(angle):
    """Angle in (-pi, pi]."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def slice_bounds(ray_angles):
    """(lower, upper) angle of each ray's slice, halfway to its neighbours.

    Works for uneven spacing and wraps around the back of the car. Angles in
    radians, relative to the car's heading; upper - lower is the slice width."""
    angles = np.mod(np.asarray(ray_angles, dtype=float), 2 * np.pi)
    order = np.argsort(angles)
    sorted_angles = angles[order]
    gap_after = np.diff(np.concatenate([sorted_angles, sorted_angles[:1] + 2 * np.pi]))
    gap_before = np.roll(gap_after, 1)
    lower, upper = np.empty_like(angles), np.empty_like(angles)
    lower[order] = sorted_angles - gap_before / 2
    upper[order] = sorted_angles + gap_after / 2
    return lower, upper


def closest_point_on_polygon(point, corners):
    """Closest point of a convex polygon's outline to `point`, or `point`
    itself if it lies inside."""
    starts, ends = corners, np.roll(corners, -1, axis=0)
    edges = ends - starts
    t = np.clip(np.einsum("ij,ij->i", point - starts, edges) / np.einsum("ij,ij->i", edges, edges), 0.0, 1.0)
    candidates = starts + t[:, None] * edges
    # inside if on the same side of every edge
    cross = edges[:, 0] * (point - starts)[:, 1] - edges[:, 1] * (point - starts)[:, 0]
    if np.all(cross >= 0) or np.all(cross <= 0):
        return point.copy()
    return candidates[np.argmin(np.linalg.norm(candidates - point, axis=1))]


class SlicedRayObservation(RayObservation):
    closing_speed_range = CLOSING_SPEED_RANGE

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self.slice_lower, self.slice_upper = slice_bounds(self.ray_angles)

    def _slices_overlapping(self, low, high):
        """Mask of slices overlapping the car-relative angle interval
        [low, high] (high - low < 2 pi; may extend past +-pi)."""
        width = self.slice_upper - self.slice_lower
        hit = np.zeros(len(self.ray_angles), dtype=bool)
        for shift in (-2 * np.pi, 0.0, 2 * np.pi):
            start = self.slice_lower + shift
            hit |= (start <= high) & (start + width >= low)
        return hit

    def cast(self):
        """Raw readings, like RayObservation.cast, with cars found by slice."""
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
                utils.rect_corners(vehicle.position, vehicle.LENGTH, vehicle.WIDTH, vehicle.heading)
            )
            nearest = closest_point_on_polygon(ego.position, corners)
            offset = nearest - ego.position
            distance = float(np.linalg.norm(offset))
            if distance > self.max_range:
                continue
            if distance > 1e-6:
                toward = offset / distance
                # hidden if a track edge is closer than the car along the line to it
                wall_toward = ray_segment_distances(ego.position, toward[None], edge_starts, edge_ends)[0]
                if wall_toward <= distance:
                    continue
            else:  # touching or overlapping
                toward = np.array([np.cos(ego.heading), np.sin(ego.heading)])
            # angular extent of the car, relative to the ego heading
            centre = vehicle.position - ego.position
            centre_angle = np.arctan2(centre[1], centre[0]) - ego.heading
            corner_vectors = corners - ego.position
            relative = _wrap(np.arctan2(corner_vectors[:, 1], corner_vectors[:, 0]) - ego.heading - centre_angle)
            centre_angle = float(_wrap(centre_angle))
            if distance <= 1e-6:
                low, high = -np.pi, np.pi  # overlapping: seen everywhere
            else:
                low, high = centre_angle + relative.min(), centre_angle + relative.max()
            in_slices = self._slices_overlapping(low, high) & (distance < car)
            car[in_slices] = distance
            relative_velocity = vehicle.velocity - ego.velocity
            closing[in_slices] = -(toward @ relative_velocity)

        return (
            np.minimum(wall, self.max_range),
            np.minimum(car, self.max_range),
            closing,
        )
