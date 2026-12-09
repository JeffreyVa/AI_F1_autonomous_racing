"""Four-car race on the training track (TRACK: oval, Monza, or a random one each race).

RaceEnv runs the race itself: every car gets its own action each step, a
car that crashes or leaves the track retires (it's removed from the road
and the race goes on), and positions and overtakes are tracked.

For training, OpponentDrivers turns the race into a normal single-car env:
car 0 is the learner, and cars 1-3 are driven by saved models. The learner
can then be trained with the usual PPO setup (see train_race.py).
"""
from copy import deepcopy

import gymnasium as gym
import numpy as np
from highway_env.vehicle.objects import Landmark

from collision_consistent_env import CollisionConsistentRacetrackEnvOval
from env_config import OBSERVATION, TRACK, SteeringRateLimit, build_env_config
from observations import wrap_observation
from tracks import RACE_DURATIONS


# ---- Race settings ---------------------------------------------------------
CAR_COUNT = 4
RACE_LANES = 3  # same track as single-car training, so solo models transfer
TRACK_LENGTH = 100  # oval only: length of the straights (highway-env default, as in training)
# Race length in seconds is per track (tracks.RACE_DURATIONS), set every
# reset so "mixed" races get the right length; 5 decisions a second.
START_LINE_LONGITUDINAL = 66.0
# (lane, metres along the start straight), pole position first. Every track
# starts on a straight from node "a" to "b" at least ~70 m long. 12 m between
# slots: with 6 m, the solo models swerve around the cars ahead and run off.
START_GRID = ((0, 60.0), (1, 48.0), (0, 36.0), (1, 24.0))
START_SPEED = 0.0  # m/s; 0 = standing start
# Car colours when watching, car 1 first (crashed cars are removed, so red is free).
CAR_COLORS = ((50, 200, 0), (30, 120, 255), (255, 150, 0), (180, 60, 220))
CAR_COLOR_NAMES = ("green", "blue", "orange", "purple")
# How hard a speed-capped car brakes per m/s over its cap (1.0 = full brake).
SPEED_CAP_GAIN = 0.5
# Slipstream. There is no drag in the sim: cars are limited by corners, not
# power (the solo models cruise at 30-35 m/s with the hard cap at 40). So
# racing gets an engine top speed that only bites on the straights, and a car
# in another's tow may go up to SLIPSTREAM_BOOST faster: it can close up and
# pass into the next braking zone. SLIPSTREAM = False restores the old physics.
SLIPSTREAM = False  # off: back to single-car training for now
# m/s, every car, out of the tow. Per track, set just under the solo models'
# top speed there (oval ~33.5, Monza ~36.5), so it only bites on the straights.
ENGINE_TOP_SPEED = {"oval": 31.0, "monza": 34.0}  # other tracks: 34
SLIPSTREAM_BOOST = 4.0  # m/s extra top speed in a full tow
SLIPSTREAM_FULL = 10.0  # m behind the car ahead (nose to nose): full tow
SLIPSTREAM_RANGE = 25.0  # m: the tow fades to nothing by here
SLIPSTREAM_WIDTH = 2.5  # m sideways from the car ahead's line
SLIPSTREAM_MAX_ANGLE = np.radians(30)  # cars must point roughly the same way
# Window size in pixels when watching.
SCREEN_SIZE = (1000, 620)
# Camera when watching, per track:
#   "track"  = fixed, zoomed out to show the whole track
#   "leader" = follows the car in the lead (switches when it changes)
#   a car index (0-3) = follows that car
# The oval fits on screen; Monza zoomed out makes the cars ~8 px long.
CAMERAS = {"oval": "track", "monza": "leader", "silverstone": "leader", "shanghai": "leader", "spa": "leader", "hungaroring": "leader"}
FOLLOW_VIEW_WIDTH = 200.0  # metres of track across the window when following a car


def race_config(observation=None, **overrides):
    settings = {
        "controlled_vehicles": CAR_COUNT,
        "other_vehicles": 0,
        "no_lanes": RACE_LANES,
        "length": TRACK_LENGTH,
        "track": TRACK,
        "screen_width": SCREEN_SIZE[0],
        "screen_height": SCREEN_SIZE[1],
    }
    settings.update(overrides)
    return build_env_config(observation, **settings)


RACE_CONFIG = race_config()


class StartLine(Landmark):
    """Painted line across the start straight; cars drive over it."""

    WIDTH = 0.6

    def __init__(self, road, position, length):
        super().__init__(road, position=position, heading=np.pi / 2)
        self.LENGTH = length
        self.collidable = False
        self.solid = False
        self.check_collisions = False


class RaceEnv(CollisionConsistentRacetrackEnvOval):
    """Several cars racing, each controlled by its own action.

    Car 0 is the "ego": env.vehicle, the car the observation describes.
    step() takes actions of shape (car_count, 2), one row per car.

    race_until: "ego_out" ends the episode when car 0 retires (training);
                "all_out" runs until every car has retired or time is up.
    random_grid: start car 0 from a random grid slot each reset, so it has
                 to learn to race from anywhere, not just from pole.
    start_slots: fixed grid slot for each car, e.g. [3, 0, 1, 2] starts
                 car 0 last (ignored when random_grid is set).
    speed_caps:  per-car top speed in m/s (None = no cap); reset to no caps
                 on every reset, so set it after reset().
    camera:      "track", "leader" or a car index (see CAMERAS); None = the
                 track's default.
    """

    def __init__(self, config=None, render_mode=None, race_until="ego_out",
                 random_grid=False, start_slots=None, camera=None):
        if race_until not in ("ego_out", "all_out"):
            raise ValueError(f"race_until must be 'ego_out' or 'all_out', got {race_until!r}")
        self.race_until = race_until
        self.camera = camera
        self.random_grid = random_grid
        self.start_slots = list(start_slots) if start_slots is not None else None
        self.speed_caps = []
        self.track_centre = np.zeros(2)
        self.track_size = np.ones(2)
        self.retired = []
        self.progress = np.zeros(0)
        self.grid_slots = []
        self.overtakes = 0
        self.times_overtaken = 0
        self.slipstream = np.zeros(0)  # tow strength per car, 0-1, this step
        self.ego_tow_steps = 0
        super().__init__(config=deepcopy(config or RACE_CONFIG), render_mode=render_mode)

    @property
    def car_count(self):
        return self.config["controlled_vehicles"]

    def define_spaces(self):
        super().define_spaces()
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.car_count, 2), dtype=np.float32
        )

    def _make_road(self):
        super()._make_road()
        self.config["duration"] = RACE_DURATIONS[self.current_track]
        network = self.road.network
        first = network.get_lane(("a", "b", 0))
        last = network.get_lane(("a", "b", self.config["no_lanes"] - 1))
        centre = (
            first.position(START_LINE_LONGITUDINAL, 0.0)
            + last.position(START_LINE_LONGITUDINAL, 0.0)
        ) / 2
        width = first.width_at(START_LINE_LONGITUDINAL) * self.config["no_lanes"]
        self.road.objects.append(StartLine(self.road, centre, width))

    @property
    def camera_mode(self):
        if self.camera is not None:
            return self.camera
        return CAMERAS.get(getattr(self, "current_track", "oval"), "track")

    def camera_target(self):
        """World position the camera is centred on."""
        mode = self.camera_mode
        if mode == "track":
            return self.track_centre
        index = self.classification()[0] if mode == "leader" else int(mode)
        return self.controlled_vehicles[index].position

    def camera_scaling(self):
        if self.camera_mode == "track":
            return super().camera_scaling()
        return self.config["screen_width"] / FOLLOW_VIEW_WIDTH

    def _make_vehicles(self):
        if self.car_count > len(START_GRID):
            raise ValueError(f"START_GRID only has {len(START_GRID)} slots")
        slots = list(range(self.car_count))
        if self.random_grid:
            slots = [int(slot) for slot in self.np_random.permutation(self.car_count)]
        elif self.start_slots is not None:
            if sorted(self.start_slots) != slots:
                raise ValueError(f"start_slots must use each of {slots} once")
            slots = list(self.start_slots)
        self.grid_slots = slots
        self.controlled_vehicles = []
        for index, slot in enumerate(slots):
            lane, longitudinal = START_GRID[slot]
            vehicle = self.action_type.vehicle_class.make_on_lane(
                self.road, ("a", "b", lane), longitudinal=longitudinal, speed=START_SPEED
            )
            vehicle.color = CAR_COLORS[index % len(CAR_COLORS)]
            self.controlled_vehicles.append(vehicle)
            self.road.vehicles.append(vehicle)
        self.retired = [False] * self.car_count
        self.speed_caps = [None] * self.car_count
        # Distance along the track; starts at the grid position so the
        # order at the start matches the grid.
        self.progress = np.array([START_GRID[slot][1] for slot in slots], dtype=float)
        self.overtakes = 0
        self.times_overtaken = 0
        self.slipstream = np.zeros(self.car_count)
        self.ego_tow_steps = 0

    def _tow_strength(self, follower, leader):
        """0-1: how much of `leader`'s slipstream `follower` is in."""
        if abs(np.angle(np.exp(1j * (leader.heading - follower.heading)))) > SLIPSTREAM_MAX_ANGLE:
            return 0.0
        forward = np.array([np.cos(follower.heading), np.sin(follower.heading)])
        offset = leader.position - follower.position
        ahead = float(np.dot(offset, forward))
        sideways = abs(float(forward[0] * offset[1] - forward[1] * offset[0]))
        if ahead <= 0.0 or ahead >= SLIPSTREAM_RANGE or sideways > SLIPSTREAM_WIDTH:
            return 0.0
        return float(np.clip((SLIPSTREAM_RANGE - ahead) / (SLIPSTREAM_RANGE - SLIPSTREAM_FULL), 0.0, 1.0))

    def _apply_slipstream(self):
        """Set each racing car's top speed from the tow it's in."""
        cars = self.controlled_vehicles
        racing = [index for index in range(self.car_count) if not self.retired[index]]
        for index in racing:
            self.slipstream[index] = max(
                (self._tow_strength(cars[index], cars[other]) for other in racing if other != index),
                default=0.0,
            )
            # Instance attribute: highway-env's clip_actions stops acceleration above it.
            cars[index].MAX_SPEED = (
                ENGINE_TOP_SPEED.get(self.current_track, 34.0) + SLIPSTREAM_BOOST * self.slipstream[index]
            )
        if not self.retired[0] and self.slipstream[0] > 0.0:
            self.ego_tow_steps += 1

    def _car_is_out(self, vehicle):
        if vehicle.crashed:
            return True
        return self.config["terminate_off_road"] and not vehicle.on_road

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != self.action_space.shape:
            raise ValueError(
                f"Expected actions with shape {self.action_space.shape}, got {actions.shape}"
            )
        cars = self.controlled_vehicles
        actions = actions.copy()
        for index, cap in enumerate(self.speed_caps):
            if cap is not None:
                # Ease off near the cap and brake above it.
                limit = SPEED_CAP_GAIN * (cap - cars[index].speed)
                actions[index, 0] = np.clip(min(actions[index, 0], limit), -1.0, 1.0)
        for index in range(1, self.car_count):
            if not self.retired[index]:
                cars[index].act(self.action_type.get_action(actions[index]))

        if SLIPSTREAM:
            self._apply_slipstream()

        before = [(car.position.copy(), car.heading) for car in cars]
        racing_before = [not out for out in self.retired]
        ahead_before = self.progress[0] > self.progress

        obs, reward, terminated, truncated, info = super().step(actions[0])

        for index, car in enumerate(cars):
            if not racing_before[index]:
                continue
            position, heading = before[index]
            forward = np.array([np.cos(heading), np.sin(heading)])
            self.progress[index] += float(np.dot(car.position - position, forward))

        for index, car in enumerate(cars):
            if racing_before[index] and self._car_is_out(car):
                self.retired[index] = True
                if car in self.road.vehicles:
                    self.road.vehicles.remove(car)

        # A pass only counts while both cars are still racing, so a car
        # retiring in front of the ego isn't an overtake.
        if not self.retired[0]:
            ahead_after = self.progress[0] > self.progress
            for index in range(1, self.car_count):
                if not (racing_before[index] and not self.retired[index]):
                    continue
                if ahead_after[index] and not ahead_before[index]:
                    self.overtakes += 1
                elif ahead_before[index] and not ahead_after[index]:
                    self.times_overtaken += 1

        if self.race_until == "all_out":
            terminated = all(self.retired)
        info["race"] = self.race_info()
        return obs, reward, terminated, truncated, info

    def classification(self):
        """Car indices in race order: cars still racing by distance, then retired ones."""
        return sorted(
            range(self.car_count),
            key=lambda index: (not self.retired[index], self.progress[index]),
            reverse=True,
        )

    def race_info(self):
        order = self.classification()
        return {
            "classification": order,
            "ego_position": order.index(0) + 1,
            "start_position": int(self.grid_slots[0]) + 1,
            "overtakes": self.overtakes,
            "times_overtaken": self.times_overtaken,
            "tow_steps": self.ego_tow_steps,  # decisions car 0 spent in a slipstream
            "retired": list(self.retired),
        }


def observe_for_car(env, car_index):
    """Policy observation from car `car_index`'s point of view.

    env is the observation wrapper around a RaceEnv. Observations always
    describe car 0, so the cars are briefly reordered.
    """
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


_POLICY_CACHE = {}


def load_policy(path):
    """Load a saved model once per process (opponents reuse it)."""
    key = str(path)
    if key not in _POLICY_CACHE:
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)  # many env processes run at once
        _POLICY_CACHE[key] = PPO.load(key, device="cpu")
    return _POLICY_CACHE[key]


class OpponentDrivers(gym.Wrapper):
    """Cars 1..n-1 are driven by saved models; the outside world drives car 0.

    Each reset, every opponent picks a model at random from opponent_pool,
    so the learner faces a mix of driving styles.

    speed_cap_range: (low, high) m/s. Each reset, every opponent gets a top
    speed drawn from this range, or no cap with probability uncapped_share.
    Slower cars spread out the field so the learner has cars to pass.
    None = opponents always drive at full speed.
    """

    def __init__(self, env, opponent_pool, deterministic=True,
                 speed_cap_range=None, uncapped_share=0.0):
        super().__init__(env)
        if not opponent_pool:
            raise ValueError("opponent_pool needs at least one model path")
        self.opponent_pool = [str(path) for path in opponent_pool]
        self.deterministic = deterministic
        self.speed_cap_range = speed_cap_range
        self.uncapped_share = uncapped_share
        self.car_count = env.unwrapped.car_count
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.limiters = [SteeringRateLimit(env) for _ in range(self.car_count)]
        self.drivers = [None] * self.car_count
        self.driver_paths = [None] * self.car_count

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        rng = self.env.unwrapped.np_random
        for index in range(1, self.car_count):
            path = self.opponent_pool[int(rng.integers(len(self.opponent_pool)))]
            self.driver_paths[index] = path
            self.drivers[index] = load_policy(path)
            if self.speed_cap_range is not None and rng.random() >= self.uncapped_share:
                self.env.unwrapped.speed_caps[index] = float(rng.uniform(*self.speed_cap_range))
        for limiter in self.limiters:
            limiter.previous_steering = 0.0
        return obs, info

    def step(self, action):
        base_env = self.env.unwrapped
        actions = np.zeros((self.car_count, 2), dtype=np.float32)
        actions[0] = action
        for index in range(1, self.car_count):
            if base_env.retired[index]:
                continue
            observation = observe_for_car(self.env, index)
            opponent_action, _ = self.drivers[index].predict(
                observation, deterministic=self.deterministic
            )
            actions[index] = self.limiters[index].action(opponent_action)
        return self.env.step(actions)


def make_race_env(opponent_pool, render_mode=None, observation=None,
                  race_until="ego_out", random_grid=True, deterministic_opponents=True,
                  speed_cap_range=None, uncapped_share=0.0, track=None):
    """Single-car view of a race: car 0 is controlled, the rest by opponent_pool.

    track: one of tracks.TRACKS, or "mixed" (default TRACK)."""
    observation = observation or OBSERVATION
    base_env = RaceEnv(
        config=race_config(observation, track=track or TRACK),
        render_mode=render_mode,
        race_until=race_until,
        random_grid=random_grid,
    )
    env = wrap_observation(base_env, observation)
    env = OpponentDrivers(
        env,
        opponent_pool,
        deterministic=deterministic_opponents,
        speed_cap_range=speed_cap_range,
        uncapped_share=uncapped_share,
    )
    return SteeringRateLimit(env)
