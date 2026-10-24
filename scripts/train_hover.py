"""Train a small Gaussian policy to hover the quadrotor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_aircraft import QuadrotorHoverEnv


def mlp(in_dim, out_dim, out_gain=1.0):
    net = nn.Sequential(
        nn.Linear(in_dim, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, out_dim),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, gain=out_gain)
    nn.init.zeros_(net[-1].bias)
    return net


class Actor(nn.Module):
    def __init__(self, obs_dim=12, act_dim=4):
        super().__init__()
        self.mu = mlp(obs_dim, act_dim, out_gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))

    def dist(self, obs):
        mean = self.mu(obs)
        std = self.log_std.clamp(-2.0, 0.0).exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)


class Critic(nn.Module):
    def __init__(self, obs_dim=12):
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
        obs = env.reset()[0] if done else nxt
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


def evaluate(env, model, episodes, seed):
    returns = []
    distances = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total = 0.0
        done = False
        info = {"distance": 0.0}
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action = torch.tanh(model.dist(obs_t).mean)
            obs, reward, terminated, truncated, info = env.step(action.squeeze(0).numpy())
            total += reward
            done = terminated or truncated
        returns.append(total)
        distances.append(info["distance"])
    return float(np.mean(returns)), float(np.mean(distances))


def zero_action_return(episodes, seed):
    env = QuadrotorHoverEnv()
    totals = []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        total = 0.0
        done = False
        while not done:
            _, reward, terminated, truncated, _ = env.step(np.zeros(4))
            total += reward
            done = terminated or truncated
        totals.append(total)
    return float(np.mean(totals))


def train(updates, rollout_steps, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = QuadrotorHoverEnv()
    eval_env = QuadrotorHoverEnv()
    model = Actor()
    critic = Critic()
    optim = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": 3e-4},
            {"params": critic.parameters(), "lr": 1e-3},
        ]
    )
    gamma, lam, clip = 0.99, 0.95, 0.2
    baseline = zero_action_return(8, seed + 1000)
    print(f"zero-action baseline return {baseline:.1f}")

    last_return = None
    last_distance = None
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
        for _ in range(8):
            np.random.shuffle(idx)
            for start in range(0, rollout_steps, 256):
                mb = idx[start : start + 256]
                dist = model.dist(obs_t[mb])
                value = critic(obs_t[mb])
                _, logp = squashed_logp(dist, raw_t[mb])
                ratio = torch.exp(logp - old_logp[mb])
                gain = torch.min(ratio * adv_t[mb], torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t[mb])
                policy_loss = -gain.mean()
                value_loss = 0.5 * (value - ret_t[mb]).pow(2).mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = policy_loss + 0.5 * value_loss - 0.003 * entropy
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(model.parameters()) + list(critic.parameters()), 0.5)
                optim.step()
                with torch.no_grad():
                    model.log_std.clamp_(-2.0, 0.0)
        if update % 5 == 0 or update == updates:
            last_return, last_distance = evaluate(eval_env, model, 8, seed + 2000)
            print(
                f"update {update:3d}  return {last_return:7.1f}  "
                f"final distance {last_distance:.3f}"
            )
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    torch.save(
        {"actor": model.state_dict(), "critic": critic.state_dict()},
        out / "hover.pt",
    )
    print(f"saved {out / 'hover.pt'}")
    return last_return, last_distance, baseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    learned, distance, baseline = train(args.updates, args.steps, args.seed)
    if learned is None or learned <= baseline:
        print(f"FAIL: learned {learned} did not beat zero-action {baseline:.1f}")
        sys.exit(1)
    if distance > 0.5:
        print(f"FAIL: final distance {distance:.3f} is still large")
        sys.exit(1)
    print(f"ok  learned {learned:.1f} > zero-action {baseline:.1f}, distance {distance:.3f}")


if __name__ == "__main__":
    main()
