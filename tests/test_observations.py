import unittest

import numpy as np

from env_config import make_env
from observations import OBSERVATIONS
from observations.rays import (
    CLOSING_SPEED_RANGE,
    MAX_RANGE,
    RayObservation,
    ray_segment_distances,
)


def park_far_away(vehicles):
    for index, vehicle in enumerate(vehicles):
        vehicle.position = np.array([1000.0 + 50 * index, 1000.0])


def point_on_road(network, point):
    return any(
        lane.on_lane(point)
        for to_nodes in network.graph.values()
        for lanes in to_nodes.values()
        for lane in lanes
    )


class ObservationRegistryTests(unittest.TestCase):
    def test_every_mode_builds_an_env_matching_its_space(self):
        for name in OBSERVATIONS:
            with self.subTest(observation=name):
                env = make_env(observation=name, track="oval")
                try:
                    obs, _ = env.reset(seed=0)
                    self.assertTrue(env.observation_space.contains(obs))
                    obs, *_ = env.step(env.action_space.sample())
                    self.assertTrue(env.observation_space.contains(obs))
                finally:
                    env.close()

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            make_env(observation="sonar", track="oval")


class RaySegmentTests(unittest.TestCase):
    def test_hits_nearest_segment_and_misses_parallel_ones(self):
        origin = np.zeros(2)
        directions = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        starts = np.array([[5.0, -1.0], [8.0, -1.0], [0.0, 3.0]])
        ends = np.array([[5.0, 1.0], [8.0, 1.0], [10.0, 3.0]])

        distances = ray_segment_distances(origin, directions, starts, ends)

        np.testing.assert_allclose(distances, [5.0, 3.0, np.inf])


class RayObservationTests(unittest.TestCase):
    def setUp(self):
        self.env = make_env(observation="rays", track="oval")
        self.env.reset(seed=0)
        self.ray_env = self.env.get_wrapper_attr("cast").__self__
        self.assertIsInstance(self.ray_env, RayObservation)
        self.base = self.env.unwrapped
        self.ego = self.base.vehicle
        self.others = [v for v in self.base.road.vehicles if v is not self.ego]
        # Middle lane of the bottom straight, facing along the track.
        lane = self.base.road.network.get_lane(("a", "b", 1))
        self.ego.position = lane.position(40.0, 0.0)
        self.ego.heading = lane.heading_at(40.0)
        self.forward_ray = int(np.argmin(np.abs(self.ray_env.ray_angles)))

    def tearDown(self):
        self.env.close()

    def test_rays_stop_at_track_edges(self):
        park_far_away(self.others)
        wall, car, _ = self.ray_env.cast()
        directions = self.ray_env.ray_directions(self.ego.heading)
        network = self.base.road.network

        self.assertTrue(np.all(car == MAX_RANGE))
        # Straight left/right of the middle lane: 7.5 m to each edge.
        left = int(np.argmin(np.abs(self.ray_env.ray_angles - np.pi / 2)))
        self.assertAlmostEqual(wall[left], 7.5, delta=0.6)
        for distance, direction in zip(wall, directions):
            if distance >= MAX_RANGE:
                continue
            inside = self.ego.position + direction * (distance - 0.3)
            outside = self.ego.position + direction * (distance + 0.3)
            self.assertTrue(point_on_road(network, inside))
            self.assertFalse(point_on_road(network, outside))

    def test_car_ahead_is_seen_with_closing_speed(self):
        park_far_away(self.others[1:])
        forward = np.array([np.cos(self.ego.heading), np.sin(self.ego.heading)])
        target = self.others[0]
        target.position = self.ego.position + 15.0 * forward
        target.heading = self.ego.heading
        target.speed = 5.0
        self.ego.speed = 15.0

        obs = self.ray_env.observation(None)

        rays = obs["rays"]
        expected_distance = (15.0 - target.LENGTH / 2) / MAX_RANGE
        self.assertAlmostEqual(rays[self.forward_ray, 1], expected_distance, places=3)
        self.assertAlmostEqual(
            rays[self.forward_ray, 2], 10.0 / CLOSING_SPEED_RANGE, places=3
        )
        self.assertAlmostEqual(obs["ego"][0], 15.0 / 40.0, places=3)

    def test_car_behind_a_wall_is_hidden(self):
        park_far_away(self.others[1:])
        # Same x, on the far straight across the infield (y ~ -70).
        far_lane = self.base.road.network.get_lane(("e", "f", 1))
        _, ego_lateral = far_lane.local_coordinates(self.ego.position)
        longitudinal, _ = far_lane.local_coordinates(self.ego.position)
        self.others[0].position = far_lane.position(longitudinal, 0.0)
        self.ego.heading += np.pi / 2  # face the infield
        self.assertLess(
            np.linalg.norm(self.others[0].position - self.ego.position), MAX_RANGE + 20
        )

        _, car, _ = self.ray_env.cast()

        self.assertTrue(np.all(car == MAX_RANGE))


class GridObservationTests(unittest.TestCase):
    def test_grid_matches_the_road_traffic_models_input(self):
        env = make_env(observation="grid", track="oval")
        try:
            obs, _ = env.reset(seed=0)
            self.assertEqual(env.observation_space["road"].shape, (2, 12, 12))
            self.assertEqual(env.observation_space["traffic"].shape, (5, 5))
            self.assertTrue(env.observation_space.contains(obs))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()


class RayRangeCullingTests(unittest.TestCase):
    def test_skipping_far_edges_changes_no_reading(self):
        from observations.rays import track_edge_segments

        for track in ("monza", "shanghai"):
            with self.subTest(track=track):
                env = make_env(observation="rays", track=track)
                try:
                    env.reset(seed=0)
                    rays = env.env  # RayObservation under the steering limiter
                    while not isinstance(rays, RayObservation):
                        rays = rays.env
                    network = env.unwrapped.road.network
                    all_starts, all_ends = track_edge_segments(network)
                    rng = np.random.default_rng(0)
                    lanes = [lane for to_nodes in network.graph.values() for ls in to_nodes.values() for lane in ls]
                    for _ in range(25):
                        lane = lanes[rng.integers(len(lanes))]
                        position = lane.position(rng.uniform(0, lane.length), rng.uniform(-2, 2))
                        directions = rays.ray_directions(rng.uniform(-np.pi, np.pi))
                        full = np.minimum(ray_segment_distances(position, directions, all_starts, all_ends), MAX_RANGE)
                        near = np.minimum(
                            ray_segment_distances(position, directions, *rays._edges_in_range(position)), MAX_RANGE
                        )
                        np.testing.assert_allclose(near, full)
                finally:
                    env.close()


class EgoSteeringInputTests(unittest.TestCase):
    def test_steering_input_follows_the_wheels(self):
        env = make_env(observation="rays", track="monza")
        try:
            obs, _ = env.reset(seed=0)
            self.assertAlmostEqual(float(obs["ego"][1]), 0.0, places=3)
            for steer, check in ((1.0, lambda v: v > 0.5), (-1.0, lambda v: v < -0.5), (0.0, lambda v: abs(v) < 1e-3)):
                for _ in range(3):  # steering changes at most 0.6 per step
                    obs, *_ = env.step(np.array([0.0, steer], dtype=np.float32))
                self.assertTrue(check(float(obs["ego"][1])), (steer, obs["ego"]))
        finally:
            env.close()

    def test_ignoring_the_steering_input_leaves_actions_and_values_unchanged(self):
        import torch
        from stable_baselines3 import PPO
        from train_agent_parallel import ignore_steering_input

        env = make_env(observation="rays", track="monza")
        try:
            model = PPO("MultiInputPolicy", env, device="cpu", seed=0)
            ignore_steering_input(model)
            obs, _ = env.reset(seed=0)
            with_zero = {k: np.repeat(v[None], 4, axis=0) for k, v in obs.items()}
            with_zero["ego"][:, 1] = 0.0
            with_steer = {k: v.copy() for k, v in with_zero.items()}
            with_steer["ego"][:, 1] = [-1.0, -0.3, 0.4, 1.0]
            for batch in (with_zero, with_steer):
                tensors, _ = model.policy.obs_to_tensor(batch)
                with torch.no_grad():
                    batch["out"] = (model.policy.get_distribution(tensors).distribution.mean.numpy(),
                                    model.policy.predict_values(tensors).numpy())
            np.testing.assert_allclose(with_zero["out"][0], with_steer["out"][0], atol=1e-6)
            np.testing.assert_allclose(with_zero["out"][1], with_steer["out"][1], atol=1e-6)
        finally:
            env.close()
