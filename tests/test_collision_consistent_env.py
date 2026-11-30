import unittest
from math import pi

from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.dynamics import BicycleVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.road.lane import StraightLane
from highway_env.road.road import RoadNetwork
from highway_env.utils import are_polygons_intersecting

from collision_consistent_env import (
    CollisionConsistentRacetrackEnvOval,
    ContactOnlyRoad,
)
from env_config import make_env


class CollisionConsistentEnvTests(unittest.TestCase):
    def test_prediction_is_not_a_crash_but_contact_is(self):
        network = RoadNetwork()
        network.add_lane("a", "b", StraightLane([0, 0], [100, 0]))
        network.add_lane("b", "a", StraightLane([100, 0], [0, 0]))
        road = ContactOnlyRoad(network=network)
        first = Vehicle(road, [0.0, 0.0], heading=0.0, speed=0.0)
        second = Vehicle(road, [6.0, 0.0], heading=pi, speed=6.0)
        road.vehicles = [first, second]

        road.step(0.1)

        intersecting, will_intersect, _ = are_polygons_intersecting(
            first.polygon(),
            second.polygon(),
            first.velocity * 0.1,
            second.velocity * 0.1,
        )
        self.assertFalse(intersecting)
        self.assertTrue(will_intersect)
        self.assertFalse(first.crashed)
        self.assertFalse(second.crashed)
        self.assertIsNone(first.impact)
        self.assertIsNone(second.impact)

        road.step(0.1)

        self.assertTrue(first.crashed)
        self.assertTrue(second.crashed)

    def test_custom_env_keeps_dynamic_ego_and_default_idm_opponent(self):
        env = make_env()
        try:
            obs, _ = env.reset(seed=0)
            base_env = env.unwrapped
            self.assertIsInstance(base_env, CollisionConsistentRacetrackEnvOval)
            self.assertIsInstance(base_env.vehicle, BicycleVehicle)
            opponents = [
                vehicle
                for vehicle in base_env.road.vehicles
                if vehicle is not base_env.vehicle
            ]
            self.assertEqual(len(base_env.road.vehicles), 4)
            self.assertEqual(len(opponents), 3)
            self.assertTrue(all(isinstance(vehicle, IDMVehicle) for vehicle in opponents))
            self.assertEqual(int(obs["traffic"][:, 0].sum()), 4)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
