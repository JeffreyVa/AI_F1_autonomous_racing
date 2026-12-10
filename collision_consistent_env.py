import numpy as np

from highway_env.envs.racetrack_env import ConnectedLaneRacetrackEnvOval
from highway_env.road.road import Road
from highway_env.utils import are_polygons_intersecting
from highway_env.vehicle.behavior import IDMVehicle

from tracks import build_road_network, pick_track, track_bounds


class ContactOnlyRoad(Road):
    def step(self, dt: float) -> None:
        for vehicle in self.vehicles:
            vehicle.step(dt)

        for index, vehicle in enumerate(self.vehicles):
            for other in self.vehicles[index + 1 :]:
                self._handle_contact(vehicle, other)
            for obstacle in self.objects:
                self._handle_contact(vehicle, obstacle)

    @staticmethod
    def _handle_contact(first, second) -> None:
        if first is second or not (first.check_collisions or second.check_collisions):
            return
        if not (first.collidable and second.collidable):
            return

        intersecting, _, _ = are_polygons_intersecting(
            first.polygon(),
            second.polygon(),
            np.zeros(2),
            np.zeros(2),
        )
        if not intersecting:
            return

        if first.solid and second.solid:
            first.crashed = True
            second.crashed = True
        if not first.solid:
            first.hit = True
        if not second.solid:
            second.hit = True


class CollisionConsistentRacetrackEnvOval(ConnectedLaneRacetrackEnvOval):
    """Racetrack where only touching counts as a crash.

    config["track"] picks the layout: "oval" (highway-env's own), any other
    name in tracks.TRACKS, or "mixed" for a random track every episode.
    current_track is the one built for this episode. Despite the class
    name, every track works.
    config["camera"] when watching: "follow" (highway-env's camera that
    follows the car) or "track" (fixed, zoomed out to show the whole track).
    config["random_start"]: False (default) starts the car on the grid, 20-50 m
    into the first piece at 10 m/s. True starts it anywhere around the lap
    (every metre equally likely) at RANDOM_START_SPEED, so training practises
    every corner from many speeds instead of always meeting them in lap order.
    Evaluation keeps the grid start so results stay comparable.
    """

    RANDOM_START_SPEED = (10.0, 25.0)  # m/s, uniform

    TRACK_VIEW_MARGIN = 0.92  # share of the window the whole track fills

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config["track"] = "oval"
        config["camera"] = "follow"
        config["random_start"] = False
        return config

    @property
    def camera_mode(self):
        return self.config["camera"]

    def camera_target(self):
        """World position a non-"follow" camera is centred on."""
        return self.track_centre

    def camera_scaling(self):
        """Pixels per metre for a non-"follow" camera: fit the whole track."""
        return self.TRACK_VIEW_MARGIN * min(
            self.config["screen_width"] / self.track_size[0],
            self.config["screen_height"] / self.track_size[1],
        )

    def render(self):
        if (
            self.viewer is None
            and self.render_mode is not None
            and self.camera_mode != "follow"
        ):
            from highway_env.envs.common.graphics import EnvViewer

            self.config["scaling"] = self.camera_scaling()
            self.config["centering_position"] = [0.5, 0.5]
            self.viewer = EnvViewer(self)
            self.viewer.window_position = self.camera_target
        return super().render()

    def _make_road(self) -> None:
        self.current_track = track = pick_track(self.config["track"], self.np_random)
        if track == "oval":
            super()._make_road()
        else:
            self.road = Road(
                network=build_road_network(track, self.config["no_lanes"]),
                np_random=self.np_random,
                record_history=self.config["show_trajectories"],
                neighbour_vehicles_connected_lanes=self.config[
                    "neighbour_vehicles_connected_lanes"
                ],
            )
        source_road = self.road
        self.road = ContactOnlyRoad(
            network=source_road.network,
            vehicles=source_road.vehicles,
            road_objects=source_road.objects,
            np_random=source_road.np_random,
            record_history=source_road.record_history,
            neighbour_vehicles_connected_lanes=(
                source_road.neighbour_vehicles_connected_lanes
            ),
        )
        for road_entity in self.road.vehicles + self.road.objects:
            road_entity.road = self.road
        self.track_centre, self.track_size = track_bounds(self.road.network)
        if self.viewer is not None and self.camera_mode != "follow":
            # The track can change between episodes ("mixed"): refit the camera.
            self.viewer.sim_surface.scaling = self.camera_scaling()

    def _make_vehicles(self) -> None:
        rng = self.np_random
        self.controlled_vehicles = []
        no_lanes = self.config["no_lanes"]
        lane_index = None

        for index in range(self.config["controlled_vehicles"]):
            speed = None  # lane speed limit (10 m/s)
            if index == 0 and self.config["random_start"]:
                edge, longitudinal = self._random_lap_position()
                lane_index = (*edge, rng.integers(no_lanes))
                speed = rng.uniform(*self.RANDOM_START_SPEED)
            elif index == 0:
                lane_index = ("a", "b", rng.integers(no_lanes))
                longitudinal = rng.uniform(20.0, 50.0)
            else:
                lane_index = self.road.network.random_lane_index(rng)
                longitudinal = rng.uniform(20.0, 50.0)
            vehicle = self.action_type.vehicle_class.make_on_lane(
                self.road,
                lane_index,
                speed=speed,
                longitudinal=longitudinal,
            )
            self.controlled_vehicles.append(vehicle)
            self.road.vehicles.append(vehicle)

        opponent_count = self.config["other_vehicles"]
        if opponent_count < 0:
            raise ValueError("other_vehicles must be non-negative")
        if opponent_count == 0:
            return
        if lane_index is None:
            raise ValueError("At least one controlled vehicle is required")

        # One opponent always starts on the piece ahead of the car (or the
        # next one with room, if that piece is too short to keep 20 m clear).
        ego_lane = self.controlled_vehicles[0].lane_index
        edge = ego_lane[:2]
        for _ in range(5):
            edge = self._next_edge(edge)
            front_lane_index = (*edge, ego_lane[-1])
            length = self.road.network.get_lane(front_lane_index).length
            if any(
                self._spawn_spaced_opponent(front_lane_index, rng.uniform(0.0, length))
                for _ in range(100)
            ):
                break
        else:
            raise RuntimeError("Could not place the front opponent with safe spacing")

        while len(self.road.vehicles) < len(self.controlled_vehicles) + opponent_count:
            for _ in range(100):
                random_lane_index = self.road.network.random_lane_index(rng)
                longitudinal = rng.uniform(
                    low=0.0,
                    high=self.road.network.get_lane(random_lane_index).length,
                )
                if self._spawn_spaced_opponent(random_lane_index, longitudinal):
                    break
            else:
                raise RuntimeError(
                    f"Could not place {opponent_count} opponents with safe spacing"
                )

    def _next_edge(self, edge):
        """The track piece after edge, e.g. ("a", "b") -> ("b", "c")."""
        _, end = edge
        return end, next(iter(self.road.network.graph[end]))

    def _random_lap_position(self):
        """A uniformly random point along the lap: (edge, metres into it)."""
        graph = self.road.network.graph
        edges = [(start, end) for start in graph for end in graph[start]]
        lengths = np.array([graph[start][end][0].length for start, end in edges])
        distance = self.np_random.uniform(0.0, lengths.sum())
        index = int(np.searchsorted(np.cumsum(lengths), distance, side="right"))
        index = min(index, len(edges) - 1)
        return edges[index], distance - (lengths[:index].sum())

    def _spawn_spaced_opponent(
        self, lane_index: tuple[str, str, int], longitudinal: float
    ) -> bool:
        lane = self.road.network.get_lane(lane_index)
        vehicle = IDMVehicle.make_on_lane(
            self.road,
            lane_index,
            longitudinal=longitudinal,
            speed=6.0 + self.np_random.uniform(high=3.0),
        )
        if any(
            np.linalg.norm(vehicle.position - other.position) < 20.0
            for other in self.road.vehicles
        ):
            return False
        self.road.vehicles.append(vehicle)
        return True
