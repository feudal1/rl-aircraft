"""Collective-thrust and body-rate quadrotor hover task.

Dynamics are a rigid body with a first-order rate loop. Action 0 commands
hover thrust, so a zero action holds altitude when the vehicle is upright.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class QuadrotorHoverEnv(gym.Env):
    """Hover a quadrotor at a point in 3D.

    Action (4,), each in [-1, 1]:
        0: collective thrust. 0 commands weight (hover).
        1-3: desired body rates, scaled to ``max_rate`` rad/s.

    Observation (12,):
        position error to the goal (3), world linear velocity (3),
        gravity direction expressed in the body frame (3),
        body angular velocity (3).
    """

    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 400):
        super().__init__()
        self.max_steps = max_steps
        self.mass = 0.5
        self.gravity = 9.81
        self.drag = 0.2
        self.dt = 0.02
        self.tau = 0.12
        self.max_rate = 3.0
        self.goal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(12,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        self._rng = np.random.default_rng()
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.w = np.zeros(3)
        self.steps = 0
        self.crashed = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.p = self.goal + self._rng.uniform(-0.2, 0.2, size=3)
        self.p[2] = float(np.clip(self.p[2], 0.5, 1.5))
        self.v = self._rng.uniform(-0.15, 0.15, size=3)
        axis = self._rng.normal(size=3)
        axis = axis / (np.linalg.norm(axis) + 1e-8)
        angle = float(self._rng.uniform(-0.2, 0.2))
        self.q = _quat_from_rotvec(axis * angle)
        self.w = self._rng.uniform(-0.15, 0.15, size=3)
        self.steps = 0
        self.crashed = False
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if not self.crashed:
            thrust = self.mass * self.gravity * (1.0 + float(action[0]))
            rate_cmd = action[1:] * self.max_rate
            alpha = 1.0 - np.exp(-self.dt / self.tau)
            self.w = self.w + alpha * (rate_cmd - self.w)
            self.q = _quat_normalize(
                _quat_mul(self.q, _quat_from_rotvec(self.w * self.dt))
            )
            rotation = _quat_to_R(self.q)
            accel = rotation @ np.array([0.0, 0.0, thrust / self.mass])
            accel = accel - np.array([0.0, 0.0, self.gravity])
            accel = accel - (self.drag / self.mass) * self.v
            self.v = self.v + accel * self.dt
            self.p = self.p + self.v * self.dt
            distance = float(np.linalg.norm(self.p - self.goal))
            upright = float(rotation[2, 2])
            if self.p[2] < 0.05 or distance > 3.0 or upright < 0.2:
                self.crashed = True
        else:
            distance = float(np.linalg.norm(self.p - self.goal))
            upright = float(_quat_to_R(self.q)[2, 2])
        self.steps += 1
        if self.crashed:
            reward = -1.0
        else:
            reward = (
                np.exp(-2.0 * distance)
                - 0.05 * float(np.dot(self.v, self.v))
                - 0.01 * float(np.dot(self.w, self.w))
                - 0.005 * float(np.dot(action, action))
            )
        info = {
            "position": self.p.copy(),
            "distance": distance,
            "upright": upright,
            "crashed": self.crashed,
        }
        return self._obs(), float(reward), False, self.steps >= self.max_steps, info

    def teleport(self, position, velocity, quaternion, angular_velocity):
        """Place the vehicle at an exact state. Used by physics checks."""
        self.p = np.asarray(position, dtype=np.float64).copy()
        self.v = np.asarray(velocity, dtype=np.float64).copy()
        self.q = _quat_normalize(np.asarray(quaternion, dtype=np.float64))
        self.w = np.asarray(angular_velocity, dtype=np.float64).copy()
        self.steps = 0
        self.crashed = False

    def _obs(self):
        rotation = _quat_to_R(self.q)
        gravity_body = rotation.T @ np.array([0.0, 0.0, -1.0])
        obs = np.concatenate(
            [self.p - self.goal, self.v, gravity_body, self.w]
        ).astype(np.float32)
        return np.clip(obs, -5.0, 5.0)


def _quat_mul(left, right):
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_rotvec(rotvec):
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = np.asarray(rotvec, dtype=np.float64) / angle
    half = angle * 0.5
    scale = np.sin(half)
    return np.array(
        [np.cos(half), axis[0] * scale, axis[1] * scale, axis[2] * scale],
        dtype=np.float64,
    )


def _quat_normalize(quaternion):
    return quaternion / np.linalg.norm(quaternion)


def _quat_to_R(quaternion):
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
