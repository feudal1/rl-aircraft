"""Play the saved hover policy in a 3D window.

The quadrotor is drawn from the recorded pose. Orange markers are the two
front rotors (body +x), blue markers are the rear rotors, and the green
segment is the thrust axis. The dashed ring is the 0.5 m acceptance radius
around the goal.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_aircraft import QuadrotorHoverEnv
from rl_aircraft.airframe import MOTOR_POSITIONS, PROP_RADIUS
from rl_aircraft.quad_hover import _quat_to_R

GOAL = np.array([0.0, 0.0, 1.0])
ROTOR_COLORS = ("#e85d04", "#e85d04", "#457b9d", "#457b9d")


def _load_train_hover():
    path = ROOT / "scripts" / "train_hover.py"
    spec = importlib.util.spec_from_file_location("train_hover", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_actor(path: Path):
    train_hover = _load_train_hover()
    model = train_hover.Actor()
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["actor"])
    model.eval()
    return model


def rollout(model, seed: int):
    env = QuadrotorHoverEnv()
    obs, _ = env.reset(seed=seed)
    positions = [env.p.copy()]
    quaternions = [env.q.copy()]
    distances = [float(np.linalg.norm(env.p - env.goal))]
    crashed = [False]
    total = 0.0
    done = False
    while not done:
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action = torch.tanh(model.dist(obs_t).mean)
        obs, reward, terminated, truncated, info = env.step(action.squeeze(0).numpy())
        total += reward
        positions.append(env.p.copy())
        quaternions.append(env.q.copy())
        distances.append(float(info["distance"]))
        crashed.append(bool(info["crashed"]))
        done = terminated or truncated
    return {
        "position": np.stack(positions),
        "quaternion": np.stack(quaternions),
        "distance": np.asarray(distances),
        "crashed": np.asarray(crashed),
        "return": total,
        "dt": env.dt,
    }


def _play_length(crashed: np.ndarray) -> int:
    hit = np.flatnonzero(crashed)
    if hit.size == 0:
        return len(crashed)
    return int(min(len(crashed), hit[0] + 20))


def _style_axes(ax):
    span = np.linspace(-3.0, 3.0, 7)
    for value in span:
        ax.plot([value, value], [-3, 3], [0, 0], color="#e6e6e6", lw=0.6, zorder=0)
        ax.plot([-3, 3], [value, value], [0, 0], color="#e6e6e6", lw=0.6, zorder=0)
    theta = np.linspace(0, 2 * np.pi, 120)
    ax.plot(
        0.5 * np.cos(theta),
        0.5 * np.sin(theta),
        np.ones_like(theta),
        color="#c4a35a",
        ls="--",
        lw=1.0,
    )
    ax.scatter([0], [0], [1], color="#c4a35a", s=36, depthshade=False)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_zlim(0, 3)
    ax.set_box_aspect((2, 2, 1))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.view_init(elev=24, azim=-62)


def _set_line(line, points):
    points = np.asarray(points, dtype=float)
    line.set_data(points[:, 0], points[:, 1])
    line.set_3d_properties(points[:, 2])


def make_figure(trace, seed: int):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(8.2, 7.2))
    try:
        fig.canvas.manager.set_window_title("四旋翼悬停回放")
    except Exception:
        pass
    ax = fig.add_subplot(111, projection="3d")
    _style_axes(ax)
    trail, = ax.plot([], [], [], color="#f4a261", lw=1.6)
    shadow, = ax.plot([], [], [], color="#9aa0a6", lw=0.8)
    diag_a, = ax.plot([], [], [], color="#243040", lw=2.8, solid_capstyle="round")
    diag_b, = ax.plot([], [], [], color="#243040", lw=2.8, solid_capstyle="round")
    body_a, = ax.plot([], [], [], color="#59636e", lw=6.0, solid_capstyle="round")
    body_b, = ax.plot([], [], [], color="#59636e", lw=6.0, solid_capstyle="round")
    deck_a, = ax.plot([], [], [], color="#34434e", lw=3.0)
    deck_b, = ax.plot([], [], [], color="#34434e", lw=3.0)
    battery_a, = ax.plot([], [], [], color="#d1a44a", lw=5.0)
    battery_b, = ax.plot([], [], [], color="#d1a44a", lw=5.0)
    stereo, = ax.plot([], [], [], "o", color="#101820", ms=3)
    thrust, = ax.plot([], [], [], color="#2a9d8f", lw=2.0)
    rotors = [
        ax.plot([], [], [], "o", color=color, ms=7)[0] for color in ROTOR_COLORS
    ]
    propellers = [ax.plot([], [], [], color="#8c969f", lw=1.0)[0] for _ in range(4)]
    n = _play_length(trace["crashed"])
    positions = trace["position"]
    quaternions = trace["quaternion"]

    def update(frame):
        position = positions[frame]
        rotation = _quat_to_R(quaternions[frame])
        world = position + (rotation @ MOTOR_POSITIONS.T).T
        _set_line(diag_a, (world[0], world[3]))
        _set_line(diag_b, (world[1], world[2]))
        center = position + rotation @ np.array([0.0, 0.0, 0.025])
        _set_line(
            body_a,
            (center + rotation @ np.array([-0.045, 0, 0]), center + rotation @ np.array([0.045, 0, 0])),
        )
        _set_line(
            body_b,
            (center + rotation @ np.array([0, -0.045, 0]), center + rotation @ np.array([0, 0.045, 0])),
        )
        deck = position + rotation @ np.array([-0.025, 0.0, 0.065])
        _set_line(
            deck_a,
            (deck + rotation @ np.array([-0.025, -0.025, 0]), deck + rotation @ np.array([0.025, -0.025, 0])),
        )
        _set_line(
            deck_b,
            (deck + rotation @ np.array([-0.025, 0.025, 0]), deck + rotation @ np.array([0.025, 0.025, 0])),
        )
        battery = position + rotation @ np.array([-0.025, 0.0, 0.105])
        _set_line(
            battery_a,
            (battery + rotation @ np.array([-0.045, -0.025, 0]), battery + rotation @ np.array([0.045, -0.025, 0])),
        )
        _set_line(
            battery_b,
            (battery + rotation @ np.array([-0.045, 0.025, 0]), battery + rotation @ np.array([0.045, 0.025, 0])),
        )
        camera = position + rotation @ np.array([0.105, 0.0, 0.055])
        lenses = np.stack([camera + rotation @ np.array([0.0, y, 0.0]) for y in (-0.018, 0.018)])
        stereo.set_data(lenses[:, 0], lenses[:, 1])
        stereo.set_3d_properties(lenses[:, 2])
        _set_line(thrust, (position, position + rotation @ np.array([0.0, 0.0, 0.28])))
        _set_line(trail, positions[: frame + 1])
        _set_line(shadow, (np.array([position[0], position[1], 0.0]), position))
        for artist, point in zip(rotors, world):
            _set_line(artist, point.reshape(1, 3))
        circle = np.linspace(0, 2 * np.pi, 25)
        for artist, motor in zip(propellers, world):
            local_ring = np.vstack(
                (PROP_RADIUS * np.cos(circle), PROP_RADIUS * np.sin(circle), np.zeros_like(circle))
            )
            ring = motor + (rotation @ local_ring).T
            _set_line(artist, ring)
        crashed = bool(trace["crashed"][frame])
        color = "#d00000" if crashed else "#243040"
        diag_a.set_color(color)
        diag_b.set_color(color)
        state = "已坠毁，状态冻结" if crashed else "飞行中"
        ax.set_title(
            f"种子 {seed}   t = {frame * trace['dt']:.2f} s   "
            f"距离 {trace['distance'][frame]:.2f} m   {state}\n"
            f"回报 {trace['return']:.1f}    虚线圈为验收半径 0.5 m"
        )
        return (
            trail, shadow, diag_a, diag_b, body_a, body_b, deck_a, deck_b,
            battery_a, battery_b, stereo, thrust, *rotors, *propellers,
        )

    update(0)
    fig.tight_layout()
    anim = FuncAnimation(
        fig,
        update,
        frames=n,
        interval=40,
        blit=False,
        repeat=True,
    )
    return fig, anim


def main():
    parser = argparse.ArgumentParser(description="回放悬停策略")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "hover.pt")
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--frame", type=int, default=None)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        print(f"找不到权重 {args.checkpoint}，先跑 scripts/train_hover.py")
        sys.exit(1)
    model = load_actor(args.checkpoint)
    trace = rollout(model, args.seed)
    end = trace["distance"][-1]
    crashed = bool(trace["crashed"][-1])
    print(
        f"seed {args.seed}  return {trace['return']:.1f}  "
        f"final distance {end:.3f}  crashed {crashed}"
    )
    fig, anim = make_figure(trace, args.seed)
    if args.snapshot is not None:
        frame = args.frame
        if frame is None:
            frame = int(np.argmin(trace["distance"][: _play_length(trace["crashed"])]))
        anim._func(frame)
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.snapshot, dpi=120)
        print(f"saved {args.snapshot} frame {frame}")
        return
    plt.show()


if __name__ == "__main__":
    main()
