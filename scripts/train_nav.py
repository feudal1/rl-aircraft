"""Train a velocity policy around pillars. The rate loop stays outside it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_aircraft.pillar_nav import PillarNavEnv
from rl_aircraft.radar_avoid import NAV_OBS_DIM, SPEED_LIMIT, normalize_nav_obs


def mlp(in_dim, out_dim, out_gain=1.0):
    net = nn.Sequential(
        nn.Linear(in_dim, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, out_dim),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, gain=out_gain)
    nn.init.zeros_(net[-1].bias)
    return net


class Actor(nn.Module):
    def __init__(self, obs_dim=NAV_OBS_DIM, act_dim=3):
        super().__init__()
        self.mu = mlp(obs_dim, act_dim, out_gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, obs):
        mean = self.mu(obs)
        std = self.log_std.clamp(-2.0, 0.0).exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)


class Critic(nn.Module):
    def __init__(self, obs_dim=NAV_OBS_DIM):
        super().__init__()
        self.net = mlp(obs_dim, 1)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def squashed_logp(dist, raw):
    action = torch.tanh(raw)
    logp = dist.log_prob(raw).sum(-1)
    logp = logp - torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)
    return action, logp


def collect(env, model, critic, steps):
    obs, _ = env.reset()
    obs = normalize_nav_obs(obs)
    obs_buf, raw_buf, logp_buf = [], [], []
    rew_buf, val_buf, done_buf, boot_buf = [], [], [], []
    for _ in range(steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            dist = model.dist(obs_t)
            value = critic(obs_t)
            raw = dist.sample()
            action, logp = squashed_logp(dist, raw)
        nxt, reward, terminated, truncated, _ = env.step(action.squeeze(0).numpy())
        nxt = normalize_nav_obs(nxt)
        done = bool(terminated or truncated)
        if truncated and not terminated:
            nxt_t = torch.as_tensor(nxt, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                boot_v = critic(nxt_t)
            boot = float(boot_v.item())
        else:
            boot = 0.0
        obs_buf.append(obs)
        raw_buf.append(raw.squeeze(0).numpy())
        logp_buf.append(float(logp.item()))
        rew_buf.append(float(reward))
        val_buf.append(float(value.item()))
        done_buf.append(done)
        boot_buf.append(boot)
        obs = normalize_nav_obs(env.reset()[0]) if done else nxt
    last = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        last_v = critic(last)
    return {
        "obs": np.asarray(obs_buf, dtype=np.float32),
        "raw": np.asarray(raw_buf, dtype=np.float32),
        "logp": np.asarray(logp_buf, dtype=np.float32),
        "rew": np.asarray(rew_buf, dtype=np.float32),
        "val": np.asarray(val_buf, dtype=np.float32),
        "done": np.asarray(done_buf, dtype=np.bool_),
        "boot": np.asarray(boot_buf, dtype=np.float32),
        "last_v": float(last_v.item()),
    }


def advantages(batch, gamma, lam):
    values = batch["val"]
    rewards = batch["rew"]
    done = batch["done"]
    boot = batch["boot"]
    adv = np.zeros_like(rewards)
    gae = 0.0
    next_v = batch["last_v"]
    for t in range(len(rewards) - 1, -1, -1):
        if done[t]:
            nxt = boot[t]
            nonterminal = 0.0
            gae = 0.0
        else:
            nxt = next_v
            nonterminal = 1.0
        delta = rewards[t] + gamma * nxt - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
        next_v = values[t]
    returns = adv + values
    return adv.astype(np.float32), returns.astype(np.float32)


def rollout(env, model, episodes, seed, greedy):
    returns = []
    finals = []
    initials = []
    successes = []
    crashes = []
    talls = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        obs = normalize_nav_obs(obs)
        initial = info["distance"]
        tall = info["tall"]
        total = 0.0
        done = False
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                if greedy:
                    action = torch.tanh(model.dist(obs_t).mean)
                else:
                    action = torch.zeros(1, 3)
            obs, reward, terminated, truncated, info = env.step(action.squeeze(0).numpy())
            obs = normalize_nav_obs(obs)
            total += reward
            done = terminated or truncated
        returns.append(total)
        finals.append(info["distance"])
        initials.append(initial)
        successes.append(bool(info["success"]))
        crashes.append(bool(info["crashed"]))
        talls.append(bool(tall))
    return {
        "return": float(np.mean(returns)),
        "final": float(np.mean(finals)),
        "initial": float(np.mean(initials)),
        "success": float(np.mean(successes)),
        "crash": float(np.mean(crashes)),
        "tall_return": _masked(returns, talls),
        "tall_final": _masked(finals, talls),
        "tall_initial": _masked(initials, talls),
        "tall_success": _masked(successes, talls),
        "tall_n": int(np.sum(talls)),
    }


def _masked(values, mask):
    picked = [v for v, keep in zip(values, mask) if keep]
    if not picked:
        return None
    return float(np.mean(picked))


def train(updates, rollout_steps, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = PillarNavEnv()
    eval_env = PillarNavEnv()
    model = Actor()
    critic = Critic()
    optim = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": 3e-4},
            {"params": critic.parameters(), "lr": 1e-3},
        ]
    )
    gamma, lam, clip = 0.99, 0.95, 0.2
    baseline = rollout(PillarNavEnv(), model, 12, seed + 1000, greedy=False)
    print(f"zero-velocity baseline return {baseline['return']:.1f}")

    last = None
    for update in range(1, updates + 1):
        batch = collect(env, model, critic, rollout_steps)
        adv, rets = advantages(batch, gamma, lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        obs_t = torch.as_tensor(batch["obs"])
        raw_t = torch.as_tensor(batch["raw"])
        old_logp = torch.as_tensor(batch["logp"])
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(rets)
        idx = np.arange(rollout_steps)
        for _ in range(6):
            np.random.shuffle(idx)
            for start in range(0, rollout_steps, 256):
                mb = idx[start : start + 256]
                dist = model.dist(obs_t[mb])
                value = critic(obs_t[mb])
                _, logp = squashed_logp(dist, raw_t[mb])
                ratio = torch.exp(logp - old_logp[mb])
                gain = torch.min(
                    ratio * adv_t[mb], torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t[mb]
                )
                policy_loss = -gain.mean()
                value_loss = 0.5 * (value - ret_t[mb]).pow(2).mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = policy_loss + 0.5 * value_loss - 0.005 * entropy
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(model.parameters()) + list(critic.parameters()), 0.5)
                optim.step()
                with torch.no_grad():
                    model.log_std.clamp_(-2.0, 0.0)
        if update % 5 == 0 or update == updates:
            last = rollout(eval_env, model, 12, seed + 2000, greedy=True)
            tall = last["tall_success"]
            tall_text = "n/a" if tall is None else f"{tall:.2f}"
            print(
                f"update {update:3d}  return {last['return']:7.1f}  "
                f"distance {last['final']:.2f}/{last['initial']:.2f}  "
                f"success {last['success']:.2f}  tall-success {tall_text}"
            )
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    torch.save(
        {
            "actor": model.state_dict(),
            "critic": critic.state_dict(),
            "obs_dim": NAV_OBS_DIM,
            "max_speed": SPEED_LIMIT,
        },
        out / "nav.pt",
    )
    print(f"saved {out / 'nav.pt'}")
    return last, baseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    learned, baseline = train(args.updates, args.steps, args.seed)
    learned_return = None if learned is None else learned["return"]
    if learned_return is None or learned_return <= baseline["return"] + 20.0:
        print(
            f"FAIL: learned {learned_return} "
            f"did not beat zero-velocity {baseline['return']:.1f}"
        )
        sys.exit(1)
    if learned["success"] < 0.2 or learned["final"] > learned["initial"] * 0.7:
        print(
            f"FAIL: distance {learned['final']:.2f} vs start {learned['initial']:.2f}, "
            f"success {learned['success']:.2f}"
        )
        sys.exit(1)
    if learned["tall_n"] >= 4 and (learned["tall_success"] or 0.0) < 0.15:
        print(
            f"FAIL: tall-pillar success {learned['tall_success']} "
            f"over {learned['tall_n']} episodes"
        )
        sys.exit(1)
    print(
        f"ok  learned {learned['return']:.1f} > zero-velocity {baseline['return']:.1f}, "
        f"distance {learned['final']:.2f} from {learned['initial']:.2f}, "
        f"success {learned['success']:.2f}"
    )


if __name__ == "__main__":
    main()
