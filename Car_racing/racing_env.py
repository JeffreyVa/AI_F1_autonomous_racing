"""
Environment construction for training a PPO agent on Gymnasium's CarRacing-v3.

How the underlying game works (CarRacing-v3):
  * Observation: 96x96 RGB top-down image (the bottom strip shows speed, ABS,
    steering and gyro indicators).
  * Action (continuous): [steer in -1..1, gas in 0..1, brake in 0..1].
  * Reward: +1000/N for every new track tile visited (N = number of tiles,
    ~250-320), -0.1 every frame, and -100 if the car leaves the playfield.
    An episode ends when ~95% of the tiles are visited (lap complete), when the
    car leaves the playfield, or after 1000 frames. Score >= 900 is "solved".

What we change to make learning faster and more stable:
  1. AccelSteerAction: the agent outputs 2 numbers [steer, accel] instead of 3.
     accel > 0 -> gas, accel < 0 -> brake. This removes the useless/harmful
     "gas and brake at the same time" combinations from the search space.
  2. ActionRepeat: each agent decision is held for 2 frames. Halves the number
     of decisions per lap, which makes credit assignment easier.
  3. PreprocessObservation: grayscale + resize to 64x64 (colour carries little
     information here, and smaller images train much faster on CPU).
  4. RewardShaping (TRAINING ONLY):
       - small extra penalty while all four wheels are off the tarmac
         (on grass the car is slow and loses tiles; this teaches it to stay on
         track sooner than the time penalty alone would),
       - early termination when no new tile has been reached for a while
         (stops wasting samples on a car that is stuck / spinning on grass).
     The *true* game score is always tracked separately and reported in
     info["raw_score"], so all recorded progress uses the real game reward.
  5. Frame stacking (done at the VecEnv level) so the agent can perceive
     speed and direction of motion.

The evaluation environment uses only 1-3 + frame stacking (no shaping, no early
termination), so evaluation scores are exactly the official game score.
"""
from __future__ import annotations

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

ENV_ID = "CarRacing-v3"
FRAME_SIZE = 64
ACTION_REPEAT = 2
FRAME_STACK = 4


class AccelSteerAction(gym.ActionWrapper):
    """Map a 2-D action [steer, accel] in [-1, 1]^2 to CarRacing's [steer, gas, brake]."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def action(self, action):
        steer, accel = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        gas = max(accel, 0.0)
        brake = max(-accel, 0.0) * 0.8  # full brake locks the wheels; cap it like the keyboard controls
        return np.array([steer, gas, brake], dtype=np.float32)


class ActionRepeat(gym.Wrapper):
    """Repeat each action for `repeat` frames, summing the rewards."""

    def __init__(self, env: gym.Env, repeat: int = ACTION_REPEAT):
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total_reward = 0.0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class RewardShaping(gym.Wrapper):
    """Training-only reward shaping + early termination. Tracks the true game score."""

    def __init__(self, env: gym.Env, offtrack_penalty: float = 0.2, patience: int = 80):
        super().__init__(env)
        self.offtrack_penalty = offtrack_penalty
        self.patience = patience  # agent steps without reaching a new tile
        self.raw_score = 0.0
        self.steps_without_progress = 0

    def reset(self, **kwargs):
        self.raw_score = 0.0
        self.steps_without_progress = 0
        return self.env.reset(**kwargs)

    def _all_wheels_off_track(self) -> bool:
        car = self.env.unwrapped.car
        return all(len(wheel.tiles) == 0 for wheel in car.wheels)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.raw_score += reward
        shaped = reward

        if self._all_wheels_off_track():
            shaped -= self.offtrack_penalty

        # A positive step reward means a new tile was reached (tile bonus > time penalty).
        if reward > 0:
            self.steps_without_progress = 0
        else:
            self.steps_without_progress += 1
            if self.steps_without_progress >= self.patience and not (terminated or truncated):
                terminated = True
                info["early_stop"] = True

        if terminated or truncated:
            info["raw_score"] = self.raw_score
        return obs, shaped, terminated, truncated, info


class TrueScoreTracker(gym.Wrapper):
    """Eval-side counterpart of RewardShaping: just reports the raw episode score."""

    def reset(self, **kwargs):
        self.raw_score = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.raw_score += reward
        if terminated or truncated:
            info["raw_score"] = self.raw_score
        return obs, reward, terminated, truncated, info


class PreprocessObservation(gym.ObservationWrapper):
    """RGB 96x96 -> grayscale 64x64x1 uint8."""

    def __init__(self, env: gym.Env, size: int = FRAME_SIZE):
        super().__init__(env)
        self.size = size
        self.observation_space = spaces.Box(low=0, high=255, shape=(size, size, 1), dtype=np.uint8)

    def observation(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return small[:, :, None]


def make_env(training: bool, seed: int = 0, render_mode: str | None = None):
    """Return a thunk creating a single wrapped CarRacing env (for use in VecEnvs)."""

    def _init():
        env = gym.make(ENV_ID, render_mode=render_mode)
        env = AccelSteerAction(env)
        env = ActionRepeat(env, ACTION_REPEAT)
        env = RewardShaping(env) if training else TrueScoreTracker(env)
        env = PreprocessObservation(env)
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return env

    return _init


def make_vec_env(n_envs: int, training: bool, seed: int = 0, subprocess: bool = True):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack

    fns = [make_env(training, seed=seed + i) for i in range(n_envs)]
    if subprocess and n_envs > 1:
        venv = SubprocVecEnv(fns, start_method="spawn")
    else:
        venv = DummyVecEnv(fns)
    return VecFrameStack(venv, n_stack=FRAME_STACK)
