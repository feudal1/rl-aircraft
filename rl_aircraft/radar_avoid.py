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
from rl_aircraft.airframe import FRAME_COLLISION_RADIUS

# Goal-frame radar for the navigation policy. The teach page keeps the
# 18-beam body radar below; this grid is separate.
NAV_RANGE = 4.0
NAV_H_RES_DEG = 10.0
NAV_H_BEAMS = int(round(360.0 / NAV_H_RES_DEG))
NAV_V_DEG = (-30.0, -10.0, 10.0, 30.0)
NAV_PILLARS = 4
NAV_PILLAR_FEAT = 5
NAV_STATE_DIM = 8
NAV_LIDAR_DIM = NAV_H_BEAMS * len(NAV_V_DEG)
NAV_OBS_DIM = NAV_STATE_DIM + NAV_LIDAR_DIM + NAV_PILLARS * NAV_PILLAR_FEAT
# Teach-page speed cap. The navigation policy uses the same limit.
SPEED_LIMIT = 1.15


def to_goal(vec, x_axis, y_axis):
    """Express a world vector in the goal-horizontal frame. Z stays up."""
    vec = np.asarray(vec, dtype=np.float64)
    return np.array(
        [float(np.dot(vec, x_axis)), float(np.dot(vec, y_axis)), float(vec[2])],
        dtype=np.float64,
    )


def to_world(vec, x_axis, y_axis):
    """Map a goal-frame vector back to the world. Z stays up."""
    vec = np.asarray(vec, dtype=np.float64)
    return vec[0] * x_axis + vec[1] * y_axis + np.array([0.0, 0.0, vec[2]])


def normalize_nav_obs(obs):
    """Scale the navigation observation to about unit size for the policy network.

    The stored observation stays in meters. This view is only for the network.
    """
    out = np.asarray(obs, dtype=np.float32).copy()
    out[3] = out[3] / 6.0
    out[4] = out[4] / 2.0
    out[5:8] = out[5:8] / np.float32(SPEED_LIMIT)
    lidar_end = NAV_STATE_DIM + NAV_LIDAR_DIM
    out[NAV_STATE_DIM:lidar_end] = out[NAV_STATE_DIM:lidar_end] / np.float32(NAV_RANGE)
    for index in range(NAV_PILLARS):
        slot = lidar_end + index * NAV_PILLAR_FEAT
        out[slot : slot + 3] = out[slot : slot + 3] / np.float32(NAV_RANGE)
        out[slot + 3] = out[slot + 3] / np.float32(0.5)
        out[slot + 4] = out[slot + 4] / np.float32(2.0)
    return out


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
        self.body_radius = FRAME_COLLISION_RADIUS
        self.radar_range = 3.0
        self.radar_mount = np.array([0.22, 0.0, 0.035], dtype=np.float64)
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
        self._heading = np.array([1.0, 0.0, 0.0])

    def place(self, position, velocity=None, yaw=None):
        self.p = np.asarray(position, dtype=np.float64).copy()
        self.v = np.zeros(3) if velocity is None else np.asarray(velocity, dtype=np.float64).copy()
        if yaw is None:
            self.q = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            self.q = _quat_from_rotvec(np.array([0.0, 0.0, float(yaw)]))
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
        """Body-mounted beams. Each hit is distance in meters and a world direction."""
        specs = []
        for i in range(12):
            specs.append((i * np.pi / 6, 0.0))
        for i in range(5):
            specs.append(((i - 2) * np.pi / 6, 0.45))
        specs.append((0.0, -0.55))
        bearings = np.array([b for b, _ in specs], dtype=np.float64)
        elevs = np.array([e for _, e in specs], dtype=np.float64)
        body_directions = np.stack(
            [
                np.cos(elevs) * np.cos(bearings),
                np.cos(elevs) * np.sin(bearings),
                np.sin(elevs),
            ],
            axis=1,
        )
        rotation = _quat_to_R(self.q)
        origin = self.p + rotation @ self.radar_mount
        directions = body_directions @ rotation.T
        dists = self._ranges(directions, self.radar_range, origin=origin)
        beams = []
        for (bearing, elev), direction, dist in zip(specs, directions, dists):
            beams.append(
                {
                    "bearing": float(bearing),
                    "elev": float(elev),
                    "dist": float(dist),
                    "dir": direction.tolist(),
                }
            )
        return beams

    def _ray(self, direction):
        dirs = np.asarray(direction, dtype=np.float64).reshape(1, 3)
        return float(self._ranges(dirs, self.radar_range)[0])

    def goal_axes(self):
        """Horizontal basis whose x-axis points at the goal. Held when very close."""
        delta = self.goal[:2] - self.p[:2]
        norm = float(np.linalg.norm(delta))
        if norm >= 0.25:
            self._heading = np.array([delta[0] / norm, delta[1] / norm, 0.0])
        x_axis = self._heading
        y_axis = np.array([-x_axis[1], x_axis[0], 0.0])
        return x_axis, y_axis

    def goal_lidar(self):
        """Range-minus-distance on a goal-frame grid. Closer returns a larger value.

        Shape (horizontal beams, vertical beams). Azimuth 0 looks at the goal.
        Vertical angles are -30, -10, +10, +30 degrees so a roof is visible.
        """
        x_axis, y_axis = self.goal_axes()
        bearings = np.deg2rad(np.arange(NAV_H_BEAMS) * NAV_H_RES_DEG)
        elevs = np.deg2rad(np.asarray(NAV_V_DEG, dtype=np.float64))
        local_x = np.cos(elevs)[None, :] * np.cos(bearings)[:, None]
        local_y = np.cos(elevs)[None, :] * np.sin(bearings)[:, None]
        local_z = np.broadcast_to(np.sin(elevs)[None, :], local_x.shape)
        world = np.stack(
            [
                local_x * x_axis[0] + local_y * y_axis[0],
                local_x * x_axis[1] + local_y * y_axis[1],
                local_z,
            ],
            axis=-1,
        )
        dists = self._ranges(world.reshape(-1, 3), NAV_RANGE).reshape(NAV_H_BEAMS, len(NAV_V_DEG))
        return NAV_RANGE - dists

    def pillar_features(self):
        """Nearest pillars in the goal frame: center offset, radius, top height.

        Slots past the radar range, and unused slots, are zeros.
        """
        x_axis, y_axis = self.goal_axes()
        ranked = []
        for obs in self.obstacles:
            horizontal = float(np.linalg.norm(self.p[:2] - obs["c"]))
            ranked.append((horizontal - float(obs["r"]), obs))
        ranked.sort(key=lambda item: item[0])
        out = np.zeros(NAV_PILLARS * NAV_PILLAR_FEAT, dtype=np.float64)
        slot = 0
        for surface, obs in ranked:
            if slot >= NAV_PILLARS or surface > NAV_RANGE:
                break
            center_z = 0.5 * (float(obs["z0"]) + float(obs["z1"]))
            rel = to_goal(
                np.array(
                    [
                        float(obs["c"][0] - self.p[0]),
                        float(obs["c"][1] - self.p[1]),
                        center_z - float(self.p[2]),
                    ]
                ),
                x_axis,
                y_axis,
            )
            top = float(obs["z1"]) - float(self.p[2])
            base = slot * NAV_PILLAR_FEAT
            out[base : base + 5] = (rel[0], rel[1], rel[2], float(obs["r"]), top)
            slot += 1
        return out

    def nav_observation(self):
        """8-dim goal-frame state, goal-frame lidar, then nearest-pillar slots.

        State is the unit vector to the goal, horizontal distance, height
        difference, and velocity, all in the frame that points at the goal.
        """
        x_axis, y_axis = self.goal_axes()
        delta = self.goal - self.p
        dist = float(np.linalg.norm(delta))
        dist_xy = float(np.linalg.norm(delta[:2]))
        unit = delta / max(dist, 1e-6)
        unit_g = to_goal(unit, x_axis, y_axis)
        vel_g = to_goal(self.v, x_axis, y_axis)
        state = np.array(
            [
                unit_g[0],
                unit_g[1],
                unit_g[2],
                dist_xy,
                float(delta[2]),
                vel_g[0],
                vel_g[1],
                vel_g[2],
            ],
            dtype=np.float64,
        )
        obs = np.concatenate([state, self.goal_lidar().ravel(), self.pillar_features()])
        return np.clip(obs, -12.0, 12.0).astype(np.float32)

    def obstacle_clearance(self):
        """Meters to the nearest pillar surface. The ground is not an obstacle here."""
        best = NAV_RANGE
        z = float(self.p[2])
        for obs in self.obstacles:
            radial = float(np.linalg.norm(self.p[:2] - obs["c"])) - float(obs["r"])
            z0 = float(obs["z0"])
            z1 = float(obs["z1"])
            if z0 <= z <= z1:
                gap = radial
            else:
                vertical = (z0 - z) if z < z0 else (z - z1)
                gap = vertical if radial <= 0.0 else float(np.hypot(max(radial, 0.0), vertical))
            if gap < best:
                best = gap
        return float(best)

    def _ranges(self, directions, limit, origin=None):
        """Distance along each world ray. Hits include pillar walls, caps, and the ground."""
        dirs = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        n = len(dirs)
        best = np.full(n, float(limit))
        dx = dirs[:, 0]
        dy = dirs[:, 1]
        dz = dirs[:, 2]
        ray_origin = self.p if origin is None else np.asarray(origin, dtype=np.float64)
        ox, oy, oz = (float(v) for v in ray_origin)
        ground = dz < -1e-6
        t_ground = np.full(n, np.inf)
        t_ground[ground] = -oz / dz[ground]
        take = ground & (t_ground > 0.02) & (t_ground < best)
        best[take] = t_ground[take]
        for obs in self.obstacles:
            cx = float(obs["c"][0])
            cy = float(obs["c"][1])
            radius = float(obs["r"])
            z0 = float(obs["z0"])
            z1 = float(obs["z1"])
            a = dx * dx + dy * dy
            rx = ox - cx
            ry = oy - cy
            b = 2.0 * (rx * dx + ry * dy)
            c = rx * rx + ry * ry - radius * radius
            disc = b * b - 4.0 * a * c
            valid = (a > 1e-10) & (disc >= 0.0)
            root = np.sqrt(np.maximum(disc, 0.0))
            for sign in (-1.0, 1.0):
                t = np.full(n, np.inf)
                np.divide(-b + sign * root, 2.0 * a, out=t, where=valid)
                finite = valid & np.isfinite(t)
                z_hit = np.zeros(n)
                z_hit[finite] = oz + t[finite] * dz[finite]
                ok = finite & (t > 0.02) & (t < best) & (z_hit >= z0) & (z_hit <= z1)
                best[ok] = t[ok]
            steep = np.abs(dz) > 1e-8
            for z_plane in (z0, z1):
                t = np.full(n, np.inf)
                t[steep] = (z_plane - oz) / dz[steep]
                finite = steep & np.isfinite(t)
                hx = np.zeros(n)
                hy = np.zeros(n)
                hx[finite] = ox + t[finite] * dx[finite] - cx
                hy[finite] = oy + t[finite] * dy[finite] - cy
                ok = finite & (t > 0.02) & (t < best) & (hx * hx + hy * hy <= radius * radius)
                best[ok] = t[ok]
        return best

    def limit_velocity(self, velocity):
        """Teach-page push, applied as a speed limit outside the learned policy."""
        desired = np.asarray(velocity, dtype=np.float64).copy()
        for beam in self.radar():
            if beam["dist"] >= 1.15:
                continue
            strength = (1.15 - beam["dist"]) / 1.15
            desired = desired - np.asarray(beam["dir"], dtype=np.float64) * (1.6 * strength)
        speed = float(np.linalg.norm(desired))
        if speed > SPEED_LIMIT:
            desired = desired * (SPEED_LIMIT / speed)
        return desired

    def avoidance_velocity(self):
        """Fly toward the goal, including its own height, then limit off radar hits."""
        delta = self.goal - self.p
        dist = float(np.linalg.norm(delta))
        if dist < 1e-6:
            desired = np.zeros(3)
        else:
            desired = delta / dist * min(1.05, dist)
        desired = self.limit_velocity(desired)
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
        rotation = _quat_to_R(self.q)
        radar_origin = self.p + rotation @ self.radar_mount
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
            "radar_origin": [round(float(v), 4) for v in radar_origin],
            "radar": [
                {
                    "bearing": round(b["bearing"], 4),
                    "elev": round(b["elev"], 4),
                    "dist": round(b["dist"], 4),
                    "dir": [round(float(v), 5) for v in b["dir"]],
                }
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
