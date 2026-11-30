import numpy as np

from highway_env.envs.racetrack_env import ConnectedLaneRacetrackEnvOval
from highway_env.road.road import Road
from highway_env.utils import are_polygons_intersecting
from highway_env.vehicle.behavior import IDMVehicle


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
    def _make_road(self) -> None:
        super()._make_road()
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

    def _make_vehicles(self) -> None:
        rng = self.np_random
        self.controlled_vehicles = []
        no_lanes = self.config["no_lanes"]
        lane_index = None

        for index in range(self.config["controlled_vehicles"]):
            lane_index = (
                ("a", "b", rng.integers(no_lanes))
                if index == 0
                else self.road.network.random_lane_index(rng)
            )
            vehicle = self.action_type.vehicle_class.make_on_lane(
                self.road,
                lane_index,
                speed=None,
                longitudinal=rng.uniform(20.0, 50.0),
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

        front_lane_index = ("b", "c", lane_index[-1])
        for _ in range(100):
            longitudinal = rng.uniform(
                low=0.0,
                high=self.road.network.get_lane(front_lane_index).length,
            )
            if self._spawn_spaced_opponent(front_lane_index, longitudinal):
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
