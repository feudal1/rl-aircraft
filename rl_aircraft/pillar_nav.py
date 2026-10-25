"""Navigation policy over the existing rate loop.

The action is a velocity in the goal-horizontal frame, limited to about
1.15 m/s. ``action_for_velocity`` turns that into collective thrust and body
rates. The teach-page radar push stays out of this loop: training would
otherwise credit a velocity the vehicle never flew.

Each reset resamples the start, the goal, and the pillars, and leaves a gap
around anything too tall to crest at the higher waypoint. A few episodes are
left empty so the velocity command is learnable on a CPU rollout.

Collision and arrival end the episode on that step. There is no frozen tail
of -1 rewards.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rl_aircraft.radar_avoid import (
    NAV_OBS_DIM,
    SPEED_LIMIT,
    RadarAvoidEnv,
    to_world,
)

MAX_SPEED = SPEED_LIMIT
NEAR_CLEARANCE = 0.7
SUCCESS_DISTANCE = 0.5
SUCCESS_BONUS = 10.0
OPEN_PROBABILITY = 0.2


def _wrap(angle):
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _pillar(center, radius, top):
    return {
        "c": np.asarray(center, dtype=np.float64).copy(),
        "r": float(radius),
        "z0": 0.0,
        "z1": float(top),
    }


class PillarNavEnv(gym.Env):
    """Fly to a resampled goal. Action is goal-frame velocity in [-1, 1]."""

    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 500):
        super().__init__()
        self.max_steps = max_steps
        self.sim = RadarAvoidEnv()
        self.observation_space = spaces.Box(
            low=-12.0, high=12.0, shape=(NAV_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )
        self._steps = 0
        self._finished = False
        self._success = False
        self._terminated = False
        self._truncated = False
        self._prev_cmd = np.zeros(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.sim._rng = np.random.default_rng(seed)
        self._sample_layout()
        self._begin_episode()
        return self.observation(), self._info()

    def configure(self, start, goal, obstacles):
        """Place one fixed scene. Used by checks; training always resamples."""
        start = np.asarray(start, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        self.sim.set_points(start, goal)
        self.sim.obstacles = [_pillar(o["c"], o["r"], o["z1"]) for o in obstacles]
        for src, dst in zip(obstacles, self.sim.obstacles):
            if "z0" in src:
                dst["z0"] = float(src["z0"])
        self._spawn(start, goal, velocity=np.zeros(3))
        self._begin_episode()
        return self.observation(), self._info()

    def step(self, action):
        if self._finished:
            return self.observation(), 0.0, self._terminated, self._truncated, self._info()
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        x_axis, y_axis = self.sim.goal_axes()
        velocity = to_world(action * MAX_SPEED, x_axis, y_axis)
        delta = self.sim.goal - self.sim.p
        dist = float(np.linalg.norm(delta))
        unit = delta / max(dist, 1e-6)
        yaw_err = _wrap(float(np.arctan2(delta[1], delta[0])) - self.sim.yaw())
        yaw_rate = float(np.clip(1.8 * yaw_err, -1.4, 1.4))
        self.sim.step(self.sim.action_for_velocity(velocity, yaw_rate))
        self._steps += 1
        # The rate loop takes about 0.12 s to catch a new speed, so the reward
        # uses the commanded velocity. Measured speed is what the command becomes.
        progress = float(np.clip(np.dot(velocity, unit), -MAX_SPEED, MAX_SPEED))
        clearance = self.sim.obstacle_clearance()
        capped = min(clearance, NEAR_CLEARANCE)
        safety = float(np.log(np.clip(capped, 0.05, NEAR_CLEARANCE) / NEAR_CLEARANCE))
        smooth = -0.05 * float(np.linalg.norm(velocity - self._prev_cmd))
        self._prev_cmd = velocity.copy()
        crashed = bool(self.sim.crashed)
        now = float(np.linalg.norm(self.sim.goal - self.sim.p))
        success = (not crashed) and now < SUCCESS_DISTANCE
        reward = progress + safety + smooth
        if success:
            reward += SUCCESS_BONUS
        self._success = success
        self._terminated = crashed or success
        self._truncated = (not self._terminated) and self._steps >= self.max_steps
        self._finished = self._terminated or self._truncated
        info = self._info()
        info["progress"] = progress
        info["safety"] = safety
        return self.observation(), float(reward), self._terminated, self._truncated, info

    def observation(self):
        obs = self.sim.nav_observation()
        if obs.shape != (NAV_OBS_DIM,):
            raise RuntimeError(f"nav obs {obs.shape}")
        return obs

    def _begin_episode(self):
        self._steps = 0
        self._finished = False
        self._success = False
        self._terminated = False
        self._truncated = False
        self._prev_cmd = np.zeros(3)

    def _spawn(self, start, goal, velocity):
        delta = goal[:2] - start[:2]
        yaw = float(np.arctan2(delta[1], delta[0]))
        self.sim.place(start, velocity=velocity, yaw=yaw)
        norm = float(np.linalg.norm(delta))
        if norm >= 1e-6:
            self.sim._heading = np.array([delta[0] / norm, delta[1] / norm, 0.0])
        self.sim.trace = [self.sim.p.tolist()]

    def _sample_layout(self):
        rng = self.sim._rng
        for _ in range(40):
            start, goal = _sample_points(rng)
            if rng.random() < OPEN_PROBABILITY:
                pillars = []
            else:
                pillars = _sample_pillars(rng, start, goal)
                if pillars is None:
                    continue
                if not _corridor_open(start, goal, pillars):
                    continue
            self.sim.set_points(start, goal)
            self.sim.obstacles = pillars
            self._spawn(start, goal, velocity=rng.uniform(-0.05, 0.05, size=3))
            if self.sim._hit():
                continue
            return
        start = np.array([-1.6, 0.0, 0.6])
        goal = np.array([3.0, 0.2, 1.5])
        pillars = [
            _pillar([0.7, 0.9], 0.24, 0.9),
            _pillar([1.6, -0.8], 0.3, 2.2),
        ]
        self.sim.set_points(start, goal)
        self.sim.obstacles = pillars
        self._spawn(start, goal, velocity=np.zeros(3))

    def _info(self):
        return {
            "distance": float(np.linalg.norm(self.sim.p - self.sim.goal)),
            "success": self._success,
            "crashed": bool(self.sim.crashed),
            "clearance": self.sim.obstacle_clearance(),
            "tall": any(float(obs["z1"]) >= 1.6 for obs in self.sim.obstacles),
            "n_obstacles": len(self.sim.obstacles),
            "position": self.sim.p.copy(),
        }


def _sample_points(rng):
    for _ in range(30):
        start = np.array(
            [
                float(rng.uniform(-2.5, 2.5)),
                float(rng.uniform(-2.5, 2.5)),
                float(rng.uniform(0.45, 1.05)),
            ]
        )
        angle = float(rng.uniform(-np.pi, np.pi))
        dist = float(rng.uniform(3.5, 6.0))
        goal = np.array(
            [
                start[0] + dist * np.cos(angle),
                start[1] + dist * np.sin(angle),
                float(rng.uniform(0.55, 1.85)),
            ]
        )
        if abs(goal[0]) <= 3.2 and abs(goal[1]) <= 3.2:
            return start, goal
    return np.array([-1.5, 0.0, 0.6]), np.array([2.8, 0.4, 1.4])


def _sample_pillars(rng, start, goal):
    n = int(rng.integers(2, 5))
    pillars = []
    for index in range(n):
        kind = "low" if index == 0 else "tall" if index == 1 else ("low" if rng.random() < 0.5 else "tall")
        placed = None
        along_axis = goal[:2] - start[:2]
        length = float(np.linalg.norm(along_axis)) + 1e-6
        forward = along_axis / length
        side = np.array([-forward[1], forward[0]])
        for _ in range(50):
            center = start[:2] + float(rng.uniform(0.28, 0.72)) * along_axis
            center = center + side * float(rng.uniform(-1.5, 1.5))
            if abs(center[0]) > 4.5 or abs(center[1]) > 4.5:
                continue
            radius = float(rng.uniform(0.18, 0.36))
            if kind == "low":
                top = float(rng.uniform(0.55, 1.15))
            else:
                top = float(rng.uniform(1.9, 2.6))
            if not _fits(center, radius, start, goal, pillars):
                continue
            placed = _pillar(center, radius, top)
            break
        if placed is None:
            return None
        pillars.append(placed)
    return pillars


def _fits(center, radius, start, goal, pillars):
    for point in (start, goal):
        if np.linalg.norm(point[:2] - center) < radius + 0.9:
            return False
    for other in pillars:
        if np.linalg.norm(other["c"] - center) < other["r"] + radius + 0.55:
            return False
    return True


def _corridor_open(start, goal, pillars):
    """Reject layouts that wall off every path around pillars too tall to crest."""
    fly = max(float(start[2]), float(goal[2])) + 0.25
    blocks = []
    for obs in pillars:
        if float(obs["z1"]) > fly:
            blocks.append((float(obs["c"][0]), float(obs["c"][1]), float(obs["r"]) + 0.32))
    if not blocks:
        return True
    pad = 1.8
    res = 0.3
    xmin = min(float(start[0]), float(goal[0])) - pad
    xmax = max(float(start[0]), float(goal[0])) + pad
    ymin = min(float(start[1]), float(goal[1])) - pad
    ymax = max(float(start[1]), float(goal[1])) + pad
    nx = int((xmax - xmin) / res) + 1
    ny = int((ymax - ymin) / res) + 1
    if nx < 2 or ny < 2 or nx * ny > 5000:
        return False

    def blocked(ix, iy):
        x = xmin + ix * res
        y = ymin + iy * res
        for cx, cy, rad in blocks:
            if (x - cx) ** 2 + (y - cy) ** 2 < rad * rad:
                return True
        return False

    def cell(point):
        return (
            int(round((float(point[0]) - xmin) / res)),
            int(round((float(point[1]) - ymin) / res)),
        )

    sx, sy = cell(start)
    gx, gy = cell(goal)
    if not (0 <= sx < nx and 0 <= sy < ny and 0 <= gx < nx and 0 <= gy < ny):
        return False
    if blocked(sx, sy) or blocked(gx, gy):
        return False
    seen = {(sx, sy)}
    queue = [(sx, sy)]
    head = 0
    while head < len(queue):
        x, y = queue[head]
        head += 1
        if (x, y) == (gx, gy):
            return True
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            u, v = x + dx, y + dy
            if 0 <= u < nx and 0 <= v < ny and (u, v) not in seen and not blocked(u, v):
                seen.add((u, v))
                queue.append((u, v))
    return False
