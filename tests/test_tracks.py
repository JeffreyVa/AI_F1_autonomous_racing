import unittest

import numpy as np

from env_config import OBSERVATION, build_env_config
from collision_consistent_env import CollisionConsistentRacetrackEnvOval
from observations import wrap_observation
from observations.rays import track_edge_segments
from race_env import CAR_COUNT, START_GRID, RaceEnv, race_config
from tracks import (
    LANE_WIDTH,
    MONZA_LAYOUT,
    RACE_DURATIONS,
    build_network,
    lap_length,
    monza_network,
    solve_closing_lengths,
)


def angle_difference(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


class MonzaLayoutTests(unittest.TestCase):
    def setUp(self):
        self.network = monza_network(3)

    def test_every_lane_runs_into_the_same_lane_of_the_next_piece(self):
        for to_nodes in self.network.graph.values():
            for end_node, lanes in to_nodes.items():
                (next_lanes,) = self.network.graph[end_node].values()
                for lane, next_lane in zip(lanes, next_lanes, strict=True):
                    gap = np.linalg.norm(lane.position(lane.length, 0.0) - next_lane.position(0.0, 0.0))
                    self.assertLessEqual(gap, 1.0 + 1e-6)  # straights overlap by 1 m
                    self.assertAlmostEqual(
                        angle_difference(lane.heading_at(lane.length), next_lane.heading_at(0.0)),
                        0.0,
                    )

    def test_lanes_sit_side_by_side_one_lane_width_apart(self):
        for to_nodes in self.network.graph.values():
            for lanes in to_nodes.values():
                for left, right in zip(lanes, lanes[1:]):
                    s = left.length / 2
                    _, lateral = right.local_coordinates(left.position(s * right.length / left.length, 0.0))
                    self.assertAlmostEqual(abs(lateral), LANE_WIDTH, delta=0.5)

    def test_lap_is_about_1_5_km_and_starts_on_a_long_straight(self):
        self.assertAlmostEqual(lap_length(self.network), 1470.0, delta=30.0)
        start = self.network.get_lane(("a", "b", 0))
        self.assertGreater(start.length, max(longitudinal for _, longitudinal in START_GRID) + 20)

    def test_closing_straights_are_solved_and_layout_must_turn_a_full_lap(self):
        lengths = solve_closing_lengths()
        self.assertTrue(all(length > 0 for length in lengths.values()))
        broken = tuple(
            (name, kind, (16.0, 90.0) if name == "Rettifilo 1" else params)
            for name, kind, params in MONZA_LAYOUT
        )
        with self.assertRaises(ValueError):
            build_network(broken, 3)

    def test_straight_edges_are_single_ray_segments(self):
        starts, _ = track_edge_segments(self.network)
        arc_length = sum(
            lane.length
            for to_nodes in self.network.graph.values()
            for lanes in to_nodes.values()
            for lane in (lanes[0], lanes[-1])
            if hasattr(lane, "radius")
        )
        self.assertLess(len(starts), arc_length + 200)


class MonzaEnvTests(unittest.TestCase):
    def test_single_car_env_builds_monza(self):
        env = wrap_observation(
            CollisionConsistentRacetrackEnvOval(config=build_env_config(track="monza")),
            OBSERVATION,
        )
        try:
            obs, _ = env.reset(seed=0)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertAlmostEqual(lap_length(env.unwrapped.road.network), 1470.0, delta=30.0)
            self.assertTrue(env.unwrapped.vehicle.on_road)
        finally:
            env.close()

    def test_race_starts_on_the_monza_grid(self):
        env = RaceEnv(config=race_config(track="monza"))
        try:
            env.reset(seed=0)
            self.assertEqual(env.config["duration"], RACE_DURATIONS["monza"])
            self.assertEqual(len(env.controlled_vehicles), CAR_COUNT)
            self.assertTrue(all(car.on_road for car in env.controlled_vehicles))
            self.assertGreater(env.track_size[0], 500.0)
        finally:
            env.close()

    def test_monza_camera_follows_the_leader_and_oval_shows_the_track(self):
        monza = RaceEnv(config=race_config(track="monza"))
        oval = RaceEnv(config=race_config(track="oval"))
        try:
            monza.reset(seed=0)
            oval.reset(seed=0)
            self.assertEqual(monza.camera_mode, "leader")
            leader = monza.classification()[0]
            np.testing.assert_array_equal(
                monza.camera_target(), monza.controlled_vehicles[leader].position
            )
            self.assertEqual(oval.camera_mode, "track")
            np.testing.assert_array_equal(oval.camera_target(), oval.track_centre)
            monza.camera = 2
            np.testing.assert_array_equal(
                monza.camera_target(), monza.controlled_vehicles[2].position
            )
        finally:
            monza.close()
            oval.close()

    def test_single_car_track_camera_fits_the_whole_track(self):
        env = CollisionConsistentRacetrackEnvOval(config=build_env_config(camera="track"))
        try:
            env.reset(seed=0)
            self.assertEqual(env.camera_mode, "track")
            np.testing.assert_array_equal(env.camera_target(), env.track_centre)
            scaling = env.camera_scaling()
            self.assertLessEqual(env.track_size[0] * scaling, env.config["screen_width"])
            self.assertLessEqual(env.track_size[1] * scaling, env.config["screen_height"])
        finally:
            env.close()

    def test_mixed_track_picks_both_tracks_and_sets_race_length(self):
        env = RaceEnv(config=race_config(track="mixed"))
        try:
            seen = {}
            for seed in range(20):
                env.reset(seed=seed)
                seen[env.current_track] = env.config["duration"]
            self.assertEqual(seen, {name: RACE_DURATIONS[name] for name in ("oval", "monza")})
            env.reset(seed=3)
            first = env.current_track
            env.reset(seed=3)
            self.assertEqual(env.current_track, first)  # same seed, same track
        finally:
            env.close()

    def test_oval_track_is_highway_envs_oval(self):
        env = CollisionConsistentRacetrackEnvOval(config=build_env_config(track="oval"))
        try:
            env.reset(seed=0)
            self.assertEqual(env.current_track, "oval")
            self.assertEqual(env.camera_mode, "follow")
            self.assertEqual(len(env.road.network.graph), 8)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
