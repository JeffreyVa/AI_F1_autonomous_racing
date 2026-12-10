import unittest

import numpy as np

from env_config import make_env
from observations.rays import MAX_RANGE, RayObservation
from observations.sliced_rays import CLOSING_SPEED_RANGE, SlicedRayObservation, slice_bounds


def unwrap_to(env, cls):
    while not isinstance(env, cls):
        env = env.env
    return env


class SliceBoundsTests(unittest.TestCase):
    def test_slices_cover_the_circle_without_gaps_or_overlaps(self):
        angles = np.deg2rad(tuple(np.linspace(-60.0, 60.0, 21)) + tuple(np.arange(80.0, 281.0, 20.0)))
        lower, upper = slice_bounds(angles)
        self.assertAlmostEqual(float(np.sum(upper - lower)), 2 * np.pi, places=9)
        order = np.argsort(np.mod(angles, 2 * np.pi))
        # each slice starts where the previous one ends
        np.testing.assert_allclose(np.mod(lower[order][1:], 2 * np.pi), np.mod(upper[order][:-1], 2 * np.pi))
        forward = int(np.argmin(np.abs(angles)))
        self.assertAlmostEqual(float(np.rad2deg(upper[forward] - lower[forward])), 6.0, places=6)


class SlicedRayTests(unittest.TestCase):
    def make(self, observation, track):
        env = make_env(observation=observation, track=track)
        env.reset(seed=0)
        self.addCleanup(env.close)
        base = env.unwrapped
        others = [v for v in base.road.vehicles if v is not base.vehicle]
        for index, vehicle in enumerate(others):  # park everyone far away
            vehicle.position = np.array([5000.0 + 50 * index, 5000.0])
        return env, base, base.vehicle, others

    def place(self, vehicle, lane, s, speed):
        vehicle.position = lane.position(s, 0.0)
        vehicle.heading = lane.heading_at(s)
        vehicle.speed = speed

    def test_car_between_rays_far_ahead_is_seen_only_by_slices(self):
        readings = {}
        for observation, cls in (("rays", RayObservation), ("sliced_rays", SlicedRayObservation)):
            env, base, ego, others = self.make(observation, "monza")
            network = base.road.network
            self.place(ego, network.get_lane(("b", "c", 1)), 50.0, 35.0)
            # next lane over (5 m to the side), 110 m ahead: ~2.6 deg off the
            # nose, between the 0 and 6 deg rays
            self.place(others[0], network.get_lane(("b", "c", 0)), 160.0, 10.0)
            readings[observation] = unwrap_to(env, cls).cast()
        _, rays_car, _ = readings["rays"]
        _, sliced_car, sliced_closing = readings["sliced_rays"]
        self.assertTrue(np.all(rays_car == MAX_RANGE))  # invisible to thin rays
        self.assertAlmostEqual(float(sliced_car.min()), 107.6, delta=1.5)  # 110 m minus half a car
        self.assertAlmostEqual(float(sliced_closing[np.argmin(sliced_car)]), 25.0, delta=0.5)

    def test_close_car_dead_ahead_reads_like_rays(self):
        readings = {}
        for observation, cls in (("rays", RayObservation), ("sliced_rays", SlicedRayObservation)):
            env, base, ego, others = self.make(observation, "monza")
            network = base.road.network
            self.place(ego, network.get_lane(("b", "c", 1)), 50.0, 15.0)
            self.place(others[0], network.get_lane(("b", "c", 1)), 65.0, 5.0)
            readings[observation] = (unwrap_to(env, cls), env.unwrapped)
        ray_env, _ = readings["rays"]
        sliced_env, _ = readings["sliced_rays"]
        forward = int(np.argmin(np.abs(ray_env.ray_angles)))
        _, rays_car, rays_closing = ray_env.cast()
        _, sliced_car, sliced_closing = sliced_env.cast()
        self.assertAlmostEqual(float(sliced_car[forward]), float(rays_car[forward]), delta=0.01)
        self.assertAlmostEqual(float(sliced_closing[forward]), float(rays_closing[forward]), delta=0.01)
        obs = sliced_env.observation(None)
        self.assertAlmostEqual(float(obs["rays"][forward, 2]), 10.0 / CLOSING_SPEED_RANGE, places=3)
        # a close car spans several slices
        self.assertGreater(int(np.sum(sliced_car < MAX_RANGE)), 1)

    def test_car_behind_a_wall_is_hidden(self):
        env, base, ego, others = self.make("sliced_rays", "oval")
        network = base.road.network
        self.place(ego, network.get_lane(("a", "b", 1)), 40.0, 20.0)
        # Same x, on the far straight across the infield.
        far_lane = network.get_lane(("e", "f", 1))
        longitudinal, _ = far_lane.local_coordinates(ego.position)
        others[0].position = far_lane.position(longitudinal, 0.0)
        self.assertLess(np.linalg.norm(others[0].position - ego.position), MAX_RANGE)
        _, car, closing = unwrap_to(env, SlicedRayObservation).cast()
        self.assertTrue(np.all(car == MAX_RANGE))
        self.assertTrue(np.all(closing == 0.0))


if __name__ == "__main__":
    unittest.main()


class CarryOverTests(unittest.TestCase):
    def test_doubled_closing_weights_on_halved_readings_give_the_same_decisions(self):
        import torch
        from stable_baselines3 import PPO
        from train_agent_parallel import scale_closing_speed_weights

        env = make_env(observation="rays", track="monza")
        self.addCleanup(env.close)
        model = PPO("MultiInputPolicy", env, device="cpu", seed=0)
        obs, _ = env.reset(seed=0)
        rng = np.random.default_rng(0)
        old = {k: np.repeat(v[None], 5, axis=0) for k, v in obs.items()}
        old["rays"][:, :, 2] = rng.uniform(-1, 1, size=old["rays"].shape[:2])  # closing speeds under 20 m/s
        new = {k: v.copy() for k, v in old.items()}
        new["rays"][:, :, 2] /= 2  # same speeds read on the 40 m/s scale

        def outputs(m, batch):
            tensors, _ = m.policy.obs_to_tensor(batch)
            with torch.no_grad():
                return m.policy.get_distribution(tensors).distribution.mean.numpy(), m.policy.predict_values(tensors).numpy()

        before = outputs(model, old)
        scale_closing_speed_weights(model, 2.0)
        after = outputs(model, new)
        np.testing.assert_allclose(after[0], before[0], atol=1e-5)
        np.testing.assert_allclose(after[1], before[1], atol=1e-5)
