from copy import deepcopy
import unittest

import numpy as np

from env_config import OBSERVATION
from observations import wrap_observation
from play_four_car_race import (
    CAR_COUNT,
    RACE_CONFIG,
    FourCarRaceEnv,
    StartLine,
    observe_for_car,
)


class FourCarRaceTests(unittest.TestCase):
    def setUp(self):
        self.base_env = FourCarRaceEnv(config=deepcopy(RACE_CONFIG))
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
            [42.0, 36.0, 30.0, 24.0],
        )

        start_line = next(
            road_object
            for road_object in self.base_env.road.objects
            if isinstance(road_object, StartLine)
        )
        self.assertFalse(start_line.collidable)
        self.assertFalse(start_line.check_collisions)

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


if __name__ == "__main__":
    unittest.main()
