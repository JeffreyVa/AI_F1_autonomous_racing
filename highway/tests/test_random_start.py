import unittest

import numpy as np

from env_config import make_env

TRACKS = ("monza", "spa", "hungaroring")


def ego_and_env(track, random_start, seed):
    env = make_env(track=track, random_start=random_start)
    env.reset(seed=seed)
    return env.unwrapped.controlled_vehicles[0], env


class RandomStartTests(unittest.TestCase):
    def test_grid_start_is_unchanged_without_random_start(self):
        for seed in range(5):
            ego, env = ego_and_env("monza", False, seed)
            try:
                self.assertEqual(ego.lane_index[:2], ("a", "b"))
                self.assertAlmostEqual(ego.speed, 10.0)
                self.assertTrue(20.0 <= ego.lane.local_coordinates(ego.position)[0] <= 50.0)
            finally:
                env.close()

    def test_random_start_spreads_the_car_around_the_lap(self):
        edges = set()
        for seed in range(40):
            ego, env = ego_and_env("monza", True, seed)
            try:
                edges.add(ego.lane_index[:2])
                low, high = env.unwrapped.RANDOM_START_SPEED
                self.assertTrue(low <= ego.speed <= high)
                self.assertTrue(ego.on_road)
            finally:
                env.close()
        self.assertGreater(len(edges), 10)

    def test_traffic_starts_ahead_and_clear_of_the_car(self):
        for track in TRACKS:
            for seed in range(10):
                ego, env = ego_and_env(track, True, seed)
                try:
                    road = env.unwrapped.road
                    ahead, edge = [], ego.lane_index[:2]
                    for _ in range(5):
                        edge = env.unwrapped._next_edge(edge)
                        ahead.append(edge)
                    others = [v for v in road.vehicles if v is not ego]
                    self.assertEqual(len(others), 3)
                    self.assertTrue(any(v.lane_index[:2] in ahead for v in others))
                    for other in others:
                        self.assertGreaterEqual(np.linalg.norm(other.position - ego.position), 20.0)
                finally:
                    env.close()

    def test_random_start_episode_runs(self):
        ego, env = ego_and_env("spa", True, 3)
        try:
            for _ in range(20):
                _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0]))
                if terminated or truncated:
                    break
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
