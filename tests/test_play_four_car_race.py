import unittest

import numpy as np

from env_config import OBSERVATION
from observations import wrap_observation
from race_env import (
    CAR_COUNT,
    START_GRID,
    OpponentDrivers,
    RaceEnv,
    StartLine,
    observe_for_car,
    race_config,
)


class StraightDriver:
    """Stands in for a saved model: full throttle, no steering."""

    def predict(self, observation, deterministic=True):
        return np.array([1.0, 0.0], dtype=np.float32), None


class FourCarRaceTests(unittest.TestCase):
    def setUp(self):
        self.base_env = RaceEnv(config=race_config(track="oval"))
        self.env = wrap_observation(self.base_env, OBSERVATION)

    def tearDown(self):
        self.env.close()

    def test_reset_creates_staggered_controlled_grid_and_start_line(self):
        self.env.reset(seed=0)

        self.assertEqual(len(self.base_env.controlled_vehicles), CAR_COUNT)
        self.assertEqual(len(self.base_env.road.vehicles), CAR_COUNT)
        self.assertEqual(
            [vehicle.lane_index[2] for vehicle in self.base_env.controlled_vehicles],
            [0, 1, 0, 1],
        )
        self.assertEqual(
            [vehicle.lane.local_coordinates(vehicle.position)[0]
             for vehicle in self.base_env.controlled_vehicles],
            [slot[1] for slot in START_GRID],
        )
        self.assertEqual(self.base_env.race_info()["classification"], [0, 1, 2, 3])

        start_line = next(
            road_object
            for road_object in self.base_env.road.objects
            if isinstance(road_object, StartLine)
        )
        self.assertFalse(start_line.collidable)
        self.assertFalse(start_line.check_collisions)

    def test_random_grid_puts_car_zero_in_different_slots(self):
        env = RaceEnv(config=race_config(track="oval"), random_grid=True)
        try:
            slots = set()
            for seed in range(20):
                env.reset(seed=seed)
                slots.add(env.grid_slots[0])
                self.assertEqual(sorted(env.grid_slots), list(range(CAR_COUNT)))
            self.assertGreater(len(slots), 1)
        finally:
            env.close()

    def test_policy_observation_can_be_generated_for_each_car(self):
        self.env.reset(seed=0)

        observations = [observe_for_car(self.env, index) for index in range(CAR_COUNT)]

        for observation in observations:
            self.assertTrue(self.env.observation_space.contains(observation))
        self.assertEqual(len(self.base_env.controlled_vehicles), CAR_COUNT)

    def test_step_applies_actions_to_all_four_cars(self):
        self.env.reset(seed=0)
        actions = np.array(
            [[0.0, 0.0], [0.2, 0.1], [0.4, -0.1], [0.6, 0.2]],
            dtype=np.float32,
        )

        self.env.step(actions)

        self.assertTrue(
            all(vehicle.action is not None
                for vehicle in self.base_env.controlled_vehicles)
        )

    def test_crashed_opponent_retires_and_race_goes_on(self):
        self.env.reset(seed=0)
        crashed = self.base_env.controlled_vehicles[2]
        crashed.crashed = True

        _, _, terminated, _, info = self.env.step(np.zeros((CAR_COUNT, 2), dtype=np.float32))

        self.assertFalse(terminated)
        self.assertTrue(info["race"]["retired"][2])
        self.assertNotIn(crashed, self.base_env.road.vehicles)
        self.assertEqual(info["race"]["classification"][-1], 2)

    def test_passing_a_car_counts_as_an_overtake(self):
        self.env.reset(seed=0)
        # Count car 0 as 1 m behind the stationary car 1; at 20 m/s it
        # covers ~4 m in one decision, so it passes car 1 during the step.
        self.base_env.progress[0] = self.base_env.progress[1] - 1.0
        self.base_env.controlled_vehicles[0].speed = 20.0

        _, _, _, _, info = self.env.step(np.zeros((CAR_COUNT, 2), dtype=np.float32))

        self.assertEqual(info["race"]["overtakes"], 1)
        self.assertEqual(info["race"]["ego_position"], 1)


class OpponentDriversTests(unittest.TestCase):
    def test_opponents_drive_and_learner_sees_a_single_car_env(self):
        base_env = RaceEnv(config=race_config(track="oval"))
        env = OpponentDrivers(wrap_observation(base_env, OBSERVATION), ["unused"])
        env.reset = lambda **kwargs: env.env.reset(**kwargs)  # skip model loading
        env.drivers = [None] + [StraightDriver()] * (CAR_COUNT - 1)
        try:
            env.reset(seed=0)
            start = [car.position.copy() for car in base_env.controlled_vehicles]
            for _ in range(5):
                obs, *_ = env.step(np.zeros(2, dtype=np.float32))

            self.assertEqual(env.action_space.shape, (2,))
            self.assertTrue(env.observation_space.contains(obs))
            moved = [
                np.linalg.norm(car.position - origin)
                for car, origin in zip(base_env.controlled_vehicles, start)
            ]
            self.assertLess(moved[0], 1.0)  # learner gave no throttle
            self.assertTrue(all(distance > 1.0 for distance in moved[1:]))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
