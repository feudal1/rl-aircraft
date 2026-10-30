"""Physics and API checks for the quadrotor hover environment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_aircraft import PillarNavEnv, QuadrotorHoverEnv
from rl_aircraft.airframe import FRAME_COLLISION_RADIUS, MOTOR_POSITIONS, PROP_DIAMETER
from rl_aircraft.quad_hover import _quat_from_rotvec
from rl_aircraft.radar_avoid import (
    NAV_LIDAR_DIM,
    NAV_OBS_DIM,
    NAV_PILLAR_FEAT,
    NAV_STATE_DIM,
    RadarAvoidEnv,
    to_goal,
    to_world,
)


def fail(message):
    print("FAIL:", message)
    sys.exit(1)


def main():
    diagonal = float(np.linalg.norm(MOTOR_POSITIONS[0] - MOTOR_POSITIONS[3]))
    if abs(PROP_DIAMETER - 0.127) > 1e-9 or abs(diagonal - 0.22) > 1e-3:
        fail(f"5-inch airframe geometry is inconsistent: prop={PROP_DIAMETER}, diagonal={diagonal}")
    if FRAME_COLLISION_RADIUS < np.linalg.norm(MOTOR_POSITIONS[0, :2]) + PROP_DIAMETER / 2:
        fail("collision radius does not cover the 5-inch propeller disk")

    env = QuadrotorHoverEnv()
    obs, info = env.reset(seed=0)
    if obs.shape != (12,):
        fail(f"obs shape {obs.shape}")
    if not env.observation_space.contains(obs):
        fail("reset obs outside space")
    if info != {}:
        fail(f"unexpected reset info {info}")

    env.teleport(
        position=[0.0, 0.0, 1.0],
        velocity=[0.0, 0.0, 0.0],
        quaternion=[1.0, 0.0, 0.0, 0.0],
        angular_velocity=[0.0, 0.0, 0.0],
    )
    for _ in range(100):
        obs, reward, terminated, truncated, info = env.step(np.zeros(4))
    if terminated or truncated:
        fail("hover action ended the episode")
    if info["distance"] > 0.05:
        fail(f"hover drifted, distance={info['distance']:.4f}")
    if abs(float(obs[2])) > 0.05:
        fail(f"altitude error {obs[2]:.4f}")

    env.teleport(
        position=[0.0, 0.0, 1.0],
        velocity=[0.0, 0.0, 0.0],
        quaternion=[1.0, 0.0, 0.0, 0.0],
        angular_velocity=[0.0, 0.0, 0.0],
    )
    _, _, terminated, _, info = env.step(np.array([-1.0, 0.0, 0.0, 0.0]))
    if terminated:
        fail("crash should keep the episode running until the time limit")
    if info["position"][2] >= 1.0:
        fail("zero thrust did not descend")
    for _ in range(40):
        if info["crashed"]:
            break
        _, _, _, _, info = env.step(np.array([-1.0, 0.0, 0.0, 0.0]))
    if not info["crashed"] or info["position"][2] > 0.2:
        fail(f"zero thrust did not crash, z={info['position'][2]:.3f}")

    pitch = 0.35
    env.teleport(
        position=[0.0, 0.0, 1.0],
        velocity=[0.0, 0.0, 0.0],
        quaternion=_pitch_quat(pitch),
        angular_velocity=[0.0, 0.0, 0.0],
    )
    for _ in range(25):
        env.step(np.zeros(4))
    if env.v[0] <= 0.05:
        fail(f"pitched hover did not accelerate forward, vx={env.v[0]:.4f}")

    obs, _ = env.reset(seed=1)
    total = 0.0
    for _ in range(30):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if not env.observation_space.contains(obs):
            fail("step obs outside space")
        if terminated or truncated:
            obs, _ = env.reset()
    print(f"ok  hover holds, free-fall crashes, pitch moves +x, random return {total:.2f}")
    check_nav()
    print("ok  nav frame, short/tall pillars, collision ends the episode")


def check_nav():
    sim = RadarAvoidEnv()
    sim.clear_obstacles()
    sim.obstacles.append({"c": np.array([2.0, 0.0]), "r": 0.25, "z0": 0.0, "z1": 2.0})
    sim.place([0.0, 0.0, 1.0])
    wall = sim._ranges(np.array([[1.0, 0.0, 0.0]]), 4.0)[0]
    if abs(wall - 1.75) > 1e-3:
        fail(f"wall range {wall:.3f}")
    sim.place([2.0, 0.0, 3.0])
    cap = sim._ranges(np.array([[0.0, 0.0, -1.0]]), 4.0)[0]
    if abs(cap - 1.0) > 1e-3:
        fail(f"cap range {cap:.3f}")

    sim.clear_obstacles()
    sim.obstacles.append({"c": np.array([1.0, 0.0]), "r": 0.25, "z0": 0.0, "z1": 2.0})
    sim.place([0.0, 0.0, 1.0])
    forward_beam = sim.radar()[0]
    if abs(forward_beam["dist"] - 0.53) > 1e-3:
        fail(f"nose radar range {forward_beam['dist']:.3f}")
    if not np.allclose(sim.snapshot()["radar_origin"], [0.22, 0.0, 1.035], atol=1e-4):
        fail("radar origin is not mounted on the nose")
    sim.q = _quat_from_rotvec(np.array([0.0, np.pi / 2.0, 0.0]))
    pitched = sim.radar()[0]
    if not np.allclose(pitched["dir"], [0.0, 0.0, -1.0], atol=1e-6):
        fail(f"radar beam did not follow aircraft pitch: {pitched['dir']}")

    nav = PillarNavEnv()
    obs, _ = nav.configure([0.0, 0.0, 1.0], [3.0, 2.0, 1.4], [])
    if obs.shape != (NAV_OBS_DIM,):
        fail(f"nav obs {obs.shape}")
    if abs(float(obs[1])) > 1e-4 or float(obs[0]) < 0.9:
        fail(f"goal unit vector {obs[:3]}")
    if abs(float(obs[3]) - np.hypot(3.0, 2.0)) > 1e-3:
        fail(f"horizontal distance {obs[3]}")
    x_axis, y_axis = nav.sim.goal_axes()
    forward = to_world(np.array([1.0, 0.0, 0.0]), x_axis, y_axis)
    back = to_goal(forward, x_axis, y_axis)
    if abs(back[0] - 1.0) > 1e-6 or abs(back[1]) > 1e-6:
        fail("goal frame does not round-trip")
    aim = nav.sim.goal[:2] - nav.sim.p[:2]
    if np.dot(forward[:2], aim) <= 0.99 * np.linalg.norm(forward[:2]) * np.linalg.norm(aim):
        fail("forward velocity is not toward the goal")

    nav.sim.v = np.array([0.4, -0.25, 0.1])
    nav.sim.obstacles.append({"c": np.array([1.5, 0.4]), "r": 0.28, "z0": 0.0, "z1": 2.0})
    held = nav.observation().copy()
    _rotate_scene(nav, 0.7, np.array([1.7, -0.8]))
    if not np.allclose(held, nav.observation(), atol=1e-4):
        fail("goal-frame observation changed after moving the whole scene")

    short = nav.configure(
        [0.0, 0.0, 1.7],
        [4.0, 0.0, 1.7],
        [{"c": [1.0, 0.0], "r": 0.35, "z0": 0.0, "z1": 1.05}],
    )[0]
    tall = nav.configure(
        [0.0, 0.0, 1.7],
        [4.0, 0.0, 1.7],
        [{"c": [1.0, 0.0], "r": 0.35, "z0": 0.0, "z1": 2.35}],
    )[0]
    down = NAV_STATE_DIM
    shallow = NAV_STATE_DIM + 1
    top = NAV_STATE_DIM + NAV_LIDAR_DIM + 4
    if short[down] < 0.5:
        fail(f"downward beam missed the short roof, value {short[down]:.2f}")
    if short[shallow] > 0.3 or tall[shallow] < 2.0:
        fail(f"elevation beams do not separate heights {short[shallow]:.2f} {tall[shallow]:.2f}")
    if short[top] >= 0.0 or tall[top] < 0.4:
        fail(f"top height feature {short[top]:.2f} {tall[top]:.2f}")

    far = nav.configure(
        [0.0, 0.0, 1.0],
        [2.0, 0.0, 1.0],
        [{"c": [15.0, 0.0], "r": 0.3, "z0": 0.0, "z1": 2.0}],
    )[0]
    pillar_obs = far[NAV_STATE_DIM + NAV_LIDAR_DIM :]
    if np.any(pillar_obs != 0.0):
        fail("out-of-range pillar was not zero")
    ordered = nav.configure(
        [0.0, 0.0, 1.0],
        [4.0, 0.0, 1.0],
        [
            {"c": [2.4, -0.2], "r": 0.2, "z0": 0.0, "z1": 2.0},
            {"c": [1.1, 0.1], "r": 0.2, "z0": 0.0, "z1": 1.0},
        ],
    )[0]
    base = NAV_STATE_DIM + NAV_LIDAR_DIM
    if ordered[base] >= ordered[base + NAV_PILLAR_FEAT]:
        fail("nearest pillar is not in the first slot")

    limited = RadarAvoidEnv()
    limited.clear_obstacles()
    limited.obstacles.append({"c": np.array([0.8, 0.0]), "r": 0.25, "z0": 0.0, "z1": 2.0})
    limited.place([0.0, 0.0, 1.0], yaw=0.0)
    pushed = limited.limit_velocity(np.array([1.0, 0.0, 0.0]))
    if pushed[0] >= 1.0 or np.linalg.norm(limited.limit_velocity(np.array([3.0, 0.0, 0.0]))) > 1.15 + 1e-6:
        fail(f"velocity limit did not hold, {pushed}")

    bare = PillarNavEnv()
    bare.configure(
        [0.0, 0.0, 1.0],
        [3.0, 0.0, 1.0],
        [{"c": [0.75, 0.0], "r": 0.2, "z0": 0.0, "z1": 2.0}],
    )
    for _ in range(30):
        bare.step(np.array([1.0, 0.0, 0.0]))
    if bare.sim.p[0] < 0.2:
        fail("training step applied the teach-page push")

    diagonal = PillarNavEnv()
    diagonal.configure([0.0, 0.0, 1.0], [2.4, 1.8, 1.15], [])
    done = False
    guard = 0
    info = {"success": False, "crashed": False}
    while not done and guard < 400:
        _, _, terminated, truncated, info = diagonal.step(np.array([1.0, 0.0, 0.0]))
        done = terminated or truncated
        guard += 1
    if not info["success"] or info["crashed"]:
        fail(f"goal-frame +x missed a diagonal goal in {guard} steps, dist {info['distance']:.2f}")

    flyover = PillarNavEnv()
    flyover.configure(
        [0.0, 0.0, 1.5],
        [3.2, 0.0, 1.5],
        [{"c": [1.5, 0.0], "r": 0.3, "z0": 0.0, "z1": 1.05}],
    )
    done = False
    guard = 0
    info = {"success": False, "crashed": False}
    while not done and guard < 400:
        _, _, terminated, truncated, info = flyover.step(np.array([1.0, 0.0, 0.0]))
        done = terminated or truncated
        guard += 1
    if info["crashed"] or not info["success"]:
        fail(f"level flight did not clear the short pillar, crashed={info['crashed']}")

    crash = PillarNavEnv()
    crash.configure(
        [0.0, 0.0, 1.0],
        [4.0, 0.0, 1.0],
        [{"c": [1.5, 0.0], "r": 0.35, "z0": 0.0, "z1": 2.5}],
    )
    rewards = []
    done = False
    info = {"crashed": False}
    terminated = False
    while not done and len(rewards) < crash.max_steps:
        _, reward, terminated, truncated, info = crash.step(np.array([1.0, 0.0, 0.0]))
        rewards.append(reward)
        done = terminated or truncated
    if not (terminated and info["crashed"]):
        fail("hitting a tall pillar did not end the episode")
    if len(rewards) >= crash.max_steps or sum(reward < -0.5 for reward in rewards) > 12:
        fail(f"collision kept paying out, steps={len(rewards)}")

    seen_open = False
    seen_mixed = False
    for seed in range(24):
        _, info = nav.reset(seed=seed)
        if nav.sim._hit():
            fail(f"reset {seed} starts inside an obstacle")
        if info["n_obstacles"] == 0:
            seen_open = True
            continue
        seen_mixed = True
        tops = [float(obs["z1"]) for obs in nav.sim.obstacles]
        if min(tops) > 1.2 or max(tops) < 1.6:
            fail(f"layout {seed} has tops {tops}")
        if info["distance"] < 3.0 or info["clearance"] < 0.6:
            fail(f"layout {seed} leaves no room, dist {info['distance']:.2f}")
    if not seen_open or not seen_mixed:
        fail("resampling did not produce both open and pillared episodes")
    again = PillarNavEnv()
    if not np.allclose(nav.reset(seed=4)[0], again.reset(seed=4)[0]):
        fail("same seed produced different observations")


def _rotate_scene(env, angle, translation):
    c, s = np.cos(angle), np.sin(angle)

    def rot_xy(xy):
        return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])

    def rot_p(point):
        xy = rot_xy(point[:2]) + translation
        return np.array([xy[0], xy[1], float(point[2])])

    sim = env.sim
    vel_xy = rot_xy(sim.v[:2])
    vz = float(sim.v[2])
    sim.p = rot_p(sim.p)
    sim.v = np.array([vel_xy[0], vel_xy[1], vz])
    sim.goal = rot_p(sim.goal)
    sim.start = rot_p(sim.start)
    for obs in sim.obstacles:
        obs["c"] = rot_xy(np.asarray(obs["c"], dtype=np.float64)) + translation
    delta = sim.goal[:2] - sim.p[:2]
    yaw = float(np.arctan2(delta[1], delta[0]))
    sim.q = _quat_from_rotvec(np.array([0.0, 0.0, yaw]))


def _pitch_quat(angle):
    half = angle * 0.5
    return [np.cos(half), 0.0, np.sin(half), 0.0]


if __name__ == "__main__":
    main()
