"""Closed-loop Crafter evaluation for a trained Decision Transformer.

Reports breadth of living competence (Crafter Score), survival, and behavioural
diversity — not a single task success rate — matching the project's framing.
Deterministic given a fixed eval seed (Crafter derives per-episode worlds from
hash((seed, episode_idx)), so one base seed yields distinct, reproducible worlds).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .config import (ACHIEVEMENTS, CrafterConfig, NUM_ACHIEVEMENTS, NUM_ACTIONS,
                     TrainConfig)
from .env import CrafterEnv, died_from_info
from .utils import crafter_score, entropy, get_device, set_seed


def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = p / max(p.sum(), eps)
    q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)
    def kl(a, b):
        return float(np.sum(a * np.log((a + eps) / (b + eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@torch.no_grad()
def evaluate(
    model,
    crafter_cfg: Optional[CrafterConfig] = None,
    train_cfg: Optional[TrainConfig] = None,
    state_norm: Optional[Tuple] = None,
    num_episodes: int = 20,
) -> Dict:
    crafter_cfg = crafter_cfg or CrafterConfig()
    train_cfg = train_cfg or TrainConfig()
    set_seed(train_cfg.eval_seed)
    device = next(model.parameters()).device
    K = model.K
    sample = train_cfg.sample_actions

    if state_norm is not None:
        mean, std, perm, return_scale = state_norm
    else:
        mean = np.zeros(model.state_dim, np.float32)
        std = np.ones(model.state_dim, np.float32)
        perm = np.arange(model.state_dim)
        return_scale = 1.0
    target_raw = train_cfg.target_return if train_cfg.target_return is not None else 1.0
    target_scaled = float(target_raw) / float(return_scale)

    def norm(s: np.ndarray) -> np.ndarray:
        return ((s - mean) / std)[perm]

    env = CrafterEnv(crafter_cfg)
    unlocked = np.zeros(NUM_ACHIEVEMENTS, dtype=np.int64)
    lengths, returns, deaths = [], [], []
    per_ep_action_dist = []
    grid = np.zeros((8, 8), dtype=np.int64)  # player-position coverage (pos already in [0,1])

    for _ep in range(num_episodes):
        obs = env.reset()
        states = [norm(obs["symbolic"])]
        actions: list = []
        rtgs = [target_scaled]
        ep_return = 0.0
        ep_ach = np.zeros(NUM_ACHIEVEMENTS, dtype=np.int64)
        ep_act = np.zeros(NUM_ACTIONS, dtype=np.int64)
        died = False

        for t in range(crafter_cfg.length):
            s = np.asarray(states[-K:], dtype=np.float32)
            a_hist = np.asarray((actions + [0])[-K:], dtype=np.int64)  # current action placeholder
            r = np.asarray(rtgs[-K:], dtype=np.float32).reshape(-1, 1)
            n = len(s)
            ts = np.arange(t - n + 1, t + 1, dtype=np.int64)
            pad = K - n
            if pad > 0:
                s = np.concatenate([np.zeros((pad, model.state_dim), np.float32), s], 0)
                a_hist = np.concatenate([np.zeros(pad, np.int64), a_hist], 0)
                r = np.concatenate([np.zeros((pad, 1), np.float32), r], 0)
                ts = np.concatenate([np.zeros(pad, np.int64), ts], 0)
                msk = np.concatenate([np.zeros(pad, np.float32), np.ones(n, np.float32)], 0)
            else:
                msk = np.ones(K, np.float32)

            logits = model(
                torch.from_numpy(s).unsqueeze(0).to(device),
                torch.from_numpy(a_hist).unsqueeze(0).to(device),
                torch.from_numpy(r).unsqueeze(0).to(device),
                torch.from_numpy(ts).unsqueeze(0).to(device),
                torch.from_numpy(msk).unsqueeze(0).to(device),
            )[0, -1]

            if sample:
                a = int(torch.distributions.Categorical(logits=logits).sample().item())
            else:
                a = int(torch.argmax(logits).item())

            obs, rew, done, info = env.step(a)
            ep_return += rew
            ep_act[a] += 1
            ep_ach = np.maximum(ep_ach, (obs["achievements"] > 0).astype(np.int64))
            gx = min(7, max(0, int(obs["symbolic"][-2] * 8)))
            gy = min(7, max(0, int(obs["symbolic"][-1] * 8)))
            grid[gx, gy] += 1

            actions.append(a)
            states.append(norm(obs["symbolic"]))
            rtgs.append(rtgs[-1] - rew / float(return_scale))
            if done:
                died = died_from_info(info)
                break

        unlocked += ep_ach
        lengths.append(len(actions))
        returns.append(ep_return)
        deaths.append(int(died))
        per_ep_action_dist.append(ep_act / max(1, ep_act.sum()))

    success_pct = 100.0 * unlocked / max(1, num_episodes)
    score = crafter_score(success_pct)
    lengths_a = np.asarray(lengths, dtype=np.float64)

    # behavioural diversity = mean pairwise JS divergence between episode action dists
    div = 0.0
    if len(per_ep_action_dist) > 1:
        pairs = [(i, j) for i in range(len(per_ep_action_dist))
                 for j in range(i + 1, len(per_ep_action_dist))]
        div = float(np.mean([_js_divergence(per_ep_action_dist[i], per_ep_action_dist[j])
                             for i, j in pairs]))

    return dict(
        crafter_score=score,
        mean_return=float(np.mean(returns)),
        mean_length=float(np.mean(lengths_a)),
        length_p10=float(np.quantile(lengths_a, 0.10)),
        length_p50=float(np.quantile(lengths_a, 0.50)),
        length_p90=float(np.quantile(lengths_a, 0.90)),
        death_rate=float(np.mean(deaths)),
        mean_episode_action_entropy=float(np.mean([entropy(d) for d in per_ep_action_dist])),
        trajectory_diversity_js=div,
        state_coverage_entropy=entropy(grid.astype(np.float64).ravel()),
        num_episodes=num_episodes,
        target_return=float(target_raw),
        success_pct={ACHIEVEMENTS[i]: float(success_pct[i]) for i in range(NUM_ACHIEVEMENTS)},
        per_episode=dict(lengths=lengths, returns=[float(x) for x in returns], deaths=deaths),
    )


def load_and_evaluate(ckpt_path: str, crafter_cfg=None, train_cfg=None,
                      num_episodes=50, device="auto"):
    from .model import DecisionTransformer
    dev = get_device(device)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = DecisionTransformer(ckpt["cfg"]).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    train_cfg = train_cfg or TrainConfig()
    train_cfg.target_return = ckpt.get("target_return", train_cfg.target_return)
    norm = (ckpt["state_mean"], ckpt["state_std"], ckpt["perm"], ckpt.get("return_scale", 1.0))
    return evaluate(model, crafter_cfg, train_cfg, state_norm=norm, num_episodes=num_episodes)
