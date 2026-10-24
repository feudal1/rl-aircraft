"""Physics and API checks for the quadrotor hover environment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_aircraft import QuadrotorHoverEnv


def fail(message):
    print("FAIL:", message)
    sys.exit(1)


def main():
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


def _pitch_quat(angle):
    half = angle * 0.5
    return [np.cos(half), 0.0, np.sin(half), 0.0]


if __name__ == "__main__":
    main()
