"""Radar avoidance around a taught start and goal.

Start and goal keep independent heights. The web page flies the vehicle
with on-screen sticks; nothing here reads a radio or gamepad.
"""

from __future__ import annotations

import numpy as np

from rl_aircraft.quad_hover import (
    _quat_from_rotvec,
    _quat_mul,
    _quat_normalize,
    _quat_to_R,
)


def _cylinders():
    # Low pillar can be climbed over. Tall pillar has to be flown around.
    return [
        {"c": np.array([1.15, 0.05]), "r": 0.28, "z0": 0.0, "z1": 1.05},
        {"c": np.array([1.85, 0.62]), "r": 0.30, "z0": 0.0, "z1": 2.35},
    ]


class RadarAvoidEnv:
    """CTBR quadrotor with a short-range radar and two taught waypoints."""

    def __init__(self):
        self.mass = 0.5
        self.gravity = 9.81
        self.drag = 0.2
        self.dt = 0.02
        self.tau = 0.12
        self.max_rate = 3.0
        self.body_radius = 0.12
        self.radar_range = 3.0
        self._rng = np.random.default_rng()
        self.obstacles = _cylinders()
        self.max_obstacles = 16
        self.start = np.array([0.0, 0.0, 0.55], dtype=np.float64)
        self.goal = np.array([2.7, -0.15, 1.75], dtype=np.float64)
        self.p = self.start.copy()
        self.v = np.zeros(3)
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.w = np.zeros(3)
        self.crashed = False
        self.trace: list[list[float]] = []

    def place(self, position, velocity=None):
        self.p = np.asarray(position, dtype=np.float64).copy()
        self.v = np.zeros(3) if velocity is None else np.asarray(velocity, dtype=np.float64).copy()
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.w = np.zeros(3)
        self.crashed = False

    def mark_start(self):
        self.start = self.p.copy()
        return self.start.copy()

    def mark_goal(self):
        self.goal = self.p.copy()
        return self.goal.copy()

    def set_points(self, start, goal):
        self.start = np.asarray(start, dtype=np.float64).copy()
        self.goal = np.asarray(goal, dtype=np.float64).copy()

    def add_obstacle(self, kind="random"):
        """Place one cylinder. ``low`` can be flown over, ``tall`` must be avoided."""
        if len(self.obstacles) >= self.max_obstacles:
            return False
        if kind not in ("low", "tall"):
            kind = "low" if self._rng.random() < 0.5 else "tall"
        for _ in range(50):
            center = np.array(
                [float(self._rng.uniform(0.35, 2.45)), float(self._rng.uniform(-1.25, 1.25))]
            )
            radius = float(self._rng.uniform(0.16, 0.36))
            if self._overlaps(center, radius):
                continue
            top = float(self._rng.uniform(0.55, 1.15) if kind == "low" else self._rng.uniform(1.55, 2.45))
            self.obstacles.append({"c": center, "r": radius, "z0": 0.0, "z1": top})
            return True
        return False

    def add_random(self, count=4):
        added = 0
        for _ in range(int(np.clip(count, 1, 8))):
            added += int(self.add_obstacle("random"))
        return added

    def clear_obstacles(self):
        self.obstacles.clear()

    def _overlaps(self, center, radius):
        for point in (self.p, self.start, self.goal):
            if np.linalg.norm(point[:2] - center) < radius + 0.5:
                return True
        for obs in self.obstacles:
            if np.linalg.norm(obs["c"] - center) < obs["r"] + radius + 0.1:
                return True
        return False

    def reset_to_start(self):
        self.place(self.start)
        self.trace = [self.p.tolist()]

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if not self.crashed:
            thrust = self.mass * self.gravity * (1.0 + float(action[0]))
            rate_cmd = action[1:] * self.max_rate
            alpha = 1.0 - np.exp(-self.dt / self.tau)
            self.w = self.w + alpha * (rate_cmd - self.w)
            self.q = _quat_normalize(_quat_mul(self.q, _quat_from_rotvec(self.w * self.dt)))
            rotation = _quat_to_R(self.q)
            accel = rotation @ np.array([0.0, 0.0, thrust / self.mass])
            accel = accel - np.array([0.0, 0.0, self.gravity])
            accel = accel - (self.drag / self.mass) * self.v
            self.v = self.v + accel * self.dt
            self.p = self.p + self.v * self.dt
            self.crashed = self._hit()
        if len(self.trace) == 0 or np.linalg.norm(self.p - np.asarray(self.trace[-1])) > 0.05:
            self.trace.append(self.p.tolist())
            if len(self.trace) > 600:
                self.trace = self.trace[-600:]
        return self.snapshot()

    def _hit(self):
        if self.p[2] < 0.04 or self.p[2] > 4.0:
            return True
        if abs(self.p[0]) > 6 or abs(self.p[1]) > 6:
            return True
        if float(_quat_to_R(self.q)[2, 2]) < 0.25:
            return True
        for obs in self.obstacles:
            if obs["z0"] - 0.02 <= self.p[2] <= obs["z1"] + 0.02:
                if np.linalg.norm(self.p[:2] - obs["c"]) < obs["r"] + self.body_radius:
                    return True
        return False

    def yaw(self):
        forward = _quat_to_R(self.q)[:, 0]
        return float(np.arctan2(forward[1], forward[0]))

    def radar(self):
        """Body-frame beams. Each hit is distance in meters and a world direction."""
        yaw = self.yaw()
        beams = []
        specs = []
        for i in range(12):
            specs.append((yaw + i * np.pi / 6, 0.0))
        for i in range(5):
            specs.append((yaw + (i - 2) * np.pi / 6, 0.45))
        specs.append((yaw, -0.55))
        for bearing, elev in specs:
            direction = np.array(
                [
                    np.cos(elev) * np.cos(bearing),
                    np.cos(elev) * np.sin(bearing),
                    np.sin(elev),
                ]
            )
            dist = self._ray(direction)
            beams.append(
                {
                    "bearing": float(bearing - yaw),
                    "elev": float(elev),
                    "dist": float(dist),
                    "dir": direction.tolist(),
                }
            )
        return beams

    def _ray(self, direction):
        best = self.radar_range
        if direction[2] < -1e-6:
            t = -self.p[2] / direction[2]
            if 0.02 < t < best:
                best = t
        for obs in self.obstacles:
            t = _ray_cylinder(self.p, direction, obs["c"], obs["r"], obs["z0"], obs["z1"])
            if t is not None and t < best:
                best = t
        return best

    def avoidance_velocity(self):
        """Fly toward the goal, including its own height, and shove off radar hits."""
        delta = self.goal - self.p
        dist = float(np.linalg.norm(delta))
        if dist < 1e-6:
            desired = np.zeros(3)
        else:
            desired = delta / dist * min(1.05, dist)
        for beam in self.radar():
            if beam["dist"] >= 1.15:
                continue
            strength = (1.15 - beam["dist"]) / 1.15
            desired = desired - np.asarray(beam["dir"]) * (1.6 * strength)
        speed = float(np.linalg.norm(desired))
        if speed > 1.15:
            desired = desired * (1.15 / speed)
        yaw_err = _wrap(float(np.arctan2(delta[1], delta[0])) - self.yaw())
        yaw_rate = float(np.clip(1.8 * yaw_err, -1.4, 1.4))
        return desired, yaw_rate

    def action_for_velocity(self, velocity, yaw_rate=0.0):
        velocity = np.asarray(velocity, dtype=np.float64)
        accel = 3.4 * (velocity - self.v)
        accel[2] = float(np.clip(accel[2], -3.5, 5.0))
        force = np.array([accel[0], accel[1], self.gravity + accel[2]])
        horiz = float(np.linalg.norm(force[:2]))
        limit = np.tan(np.deg2rad(28)) * max(float(force[2]), 0.2)
        if horiz > limit > 0:
            force[:2] *= limit / horiz
        rotation = _quat_to_R(self.q)
        body_z = rotation[:, 2]
        desired_z = force / max(float(np.linalg.norm(force)), 1e-6)
        rate = rotation.T @ np.cross(body_z, desired_z) * 9.0
        rate[2] = yaw_rate
        thrust = float(np.dot(force, body_z))
        return np.array(
            [
                np.clip(thrust / self.gravity - 1.0, -1.0, 1.0),
                np.clip(rate[0] / self.max_rate, -1.0, 1.0),
                np.clip(rate[1] / self.max_rate, -1.0, 1.0),
                np.clip(rate[2] / self.max_rate, -1.0, 1.0),
            ]
        )

    def snapshot(self):
        beams = self.radar()
        nearest = min(b["dist"] for b in beams)
        return {
            "position": [round(float(v), 4) for v in self.p],
            "velocity": [round(float(v), 4) for v in self.v],
            "yaw": round(self.yaw(), 4),
            "quat": [round(float(v), 5) for v in self.q],
            "start": [round(float(v), 4) for v in self.start],
            "goal": [round(float(v), 4) for v in self.goal],
            "start_z": round(float(self.start[2]), 4),
            "goal_z": round(float(self.goal[2]), 4),
            "height_delta": round(float(self.goal[2] - self.start[2]), 4),
            "distance": round(float(np.linalg.norm(self.p - self.goal)), 4),
            "crashed": self.crashed,
            "nearest": round(float(nearest), 4),
            "radar": [
                {"bearing": round(b["bearing"], 4), "elev": round(b["elev"], 4), "dist": round(b["dist"], 4)}
                for b in beams
            ],
            "obstacles": [
                {
                    "x": float(o["c"][0]),
                    "y": float(o["c"][1]),
                    "r": float(o["r"]),
                    "z0": float(o["z0"]),
                    "z1": float(o["z1"]),
                }
                for o in self.obstacles
            ],
            "trace": self.trace[-240:],
        }


def _wrap(angle):
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def _ray_cylinder(origin, direction, center, radius, z0, z1):
    ox = float(origin[0] - center[0])
    oy = float(origin[1] - center[1])
    dx = float(direction[0])
    dy = float(direction[1])
    a = dx * dx + dy * dy
    best = None
    if a > 1e-10:
        b = 2.0 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - radius * radius
        disc = b * b - 4.0 * a * c
        if disc >= 0:
            root = np.sqrt(disc)
            for t in ((-b - root) / (2 * a), (-b + root) / (2 * a)):
                if t < 0.02:
                    continue
                z = float(origin[2] + t * direction[2])
                if z0 <= z <= z1 and (best is None or t < best):
                    best = float(t)
    return best
