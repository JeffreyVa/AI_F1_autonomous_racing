from copy import deepcopy

import gymnasium as gym
import numpy as np
from highway_env.vehicle.objects import Landmark
from stable_baselines3 import PPO

from collision_consistent_env import CollisionConsistentRacetrackEnvOval
from env_config import (
    FINETUNED_MODEL_PATH,
    OBSERVATION,
    SteeringRateLimit,
    build_env_config,
)
from observations import wrap_observation


CAR_COUNT = 4
TRACK_LENGTH = 150
START_LINE_LONGITUDINAL = 55.0
START_GRID = ((0, 42.0), (1, 36.0), (0, 30.0), (1, 24.0))
RACE_CONFIG = build_env_config(
    controlled_vehicles=CAR_COUNT,
    other_vehicles=0,
    no_lanes=2,
    length=TRACK_LENGTH,
)


class StartLine(Landmark):
    LENGTH = 10.0
    WIDTH = 0.6

    def __init__(self, road):
        super().__init__(
            road,
            position=[START_LINE_LONGITUDINAL, 2.5],
            heading=np.pi / 2,
        )
        self.collidable = False
        self.solid = False
        self.check_collisions = False


class FourCarRaceEnv(CollisionConsistentRacetrackEnvOval):
    def define_spaces(self):
        super().define_spaces()
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(CAR_COUNT, 2),
            dtype=np.float32,
        )

    def _make_road(self):
        super()._make_road()
        self.road.objects.append(StartLine(self.road))

    def _make_vehicles(self):
        self.controlled_vehicles = []
        for lane, longitudinal in START_GRID:
            vehicle = self.action_type.vehicle_class.make_on_lane(
                self.road,
                ("a", "b", lane),
                longitudinal=longitudinal,
                speed=0.0,
            )
            self.controlled_vehicles.append(vehicle)
            self.road.vehicles.append(vehicle)

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != self.action_space.shape:
            raise ValueError(
                f"Expected actions with shape {self.action_space.shape}, "
                f"got {actions.shape}"
            )

        for vehicle, action in zip(self.controlled_vehicles[1:], actions[1:]):
            vehicle.act(self.action_type.get_action(action))

        return super().step(actions[0])

    def _is_terminated(self):
        if self.config["terminate_off_road"]:
            return any(
                vehicle.crashed or not vehicle.on_road
                for vehicle in self.controlled_vehicles
            )
        return any(vehicle.crashed for vehicle in self.controlled_vehicles)


def observe_for_car(env, car_index):
    base_env = env.unwrapped
    original_order = base_env.controlled_vehicles
    base_env.controlled_vehicles = [
        original_order[car_index],
        *original_order[:car_index],
        *original_order[car_index + 1 :],
    ]
    try:
        raw_observation = base_env.observation_type.observe()
        return env.observation(raw_observation)
    finally:
        base_env.controlled_vehicles = original_order


def main():
    model = PPO.load(str(FINETUNED_MODEL_PATH), device="cpu")
    base_env = FourCarRaceEnv(
        config=deepcopy(RACE_CONFIG),
        render_mode="human",
    )
    env = wrap_observation(base_env, OBSERVATION)
    steering_limiters = [SteeringRateLimit(env) for _ in range(CAR_COUNT)]

    try:
        env.reset(seed=3)
        observations = [
            observe_for_car(env, index) for index in range(CAR_COUNT)
        ]
        terminated = truncated = False
        while not (terminated or truncated):
            actions = []
            for index, observation in enumerate(observations):
                action, _ = model.predict(observation, deterministic=True)
                actions.append(steering_limiters[index].action(action))

            _, _, terminated, truncated, _ = env.step(
                np.asarray(actions, dtype=np.float32)
            )
            if not (terminated or truncated):
                observations = [
                    observe_for_car(env, index) for index in range(CAR_COUNT)
                ]

        crashed = [
            index + 1
            for index, vehicle in enumerate(base_env.controlled_vehicles)
            if vehicle.crashed
        ]
        off_road = [
            index + 1
            for index, vehicle in enumerate(base_env.controlled_vehicles)
            if not vehicle.on_road
        ]
        reason = "time limit" if truncated else "crash/off-road"
        print(
            f"Race ended ({reason}); crashed cars: {crashed or 'none'}, "
            f"off-road cars: {off_road or 'none'}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
