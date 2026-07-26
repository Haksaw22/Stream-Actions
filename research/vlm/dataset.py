"""Load .npz episode shards and serve Decision-Transformer training windows.

A sample is a length-K window (left-padded if it starts near t=0):
    states   [K, state_dim] float32 (normalized, scaled, optionally scrambled/faded)
    actions  [K]            int64
    rtg      [K, 1]         float32  (returns-to-go, divided by return_scale)
    timesteps[K]            int64
    mask     [K]            float32  (1 real, 0 pad)

Control hooks:
    scramble_state : fixed random permutation of state feature dims. NOTE: with a
        *trainable* state encoder this is permutation-equivariant (absorbed for
        free) and tests nothing — it is only a valid scrambled-input control when
        the encoder is FROZEN (DTConfig.freeze_state_embed) or for Architecture B
        with a frozen pretrained embedding. Treat as a placeholder otherwise.
    fade_fraction  : per-sample symbolic feature-dropout — the cheap, graded
        "scaffold -> fade" knob (0 = full scaffold, 1 = no symbolic state).
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import NUM_ACTIONS, SYMBOLIC_STATE_DIM


def _discount_cumsum(x: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float32)
    running = 0.0
    for t in range(len(x) - 1, -1, -1):
        running = x[t] + gamma * running
        out[t] = running
    return out


class TrajectoryDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        context_len: int = 20,
        gamma: float = 1.0,
        state_encoding: str = "symbolic",
        scramble_state: bool = False,
        scramble_seed: int = 0,
        fade_fraction: float = 0.0,
        max_episodes: Optional[int] = None,
        normalize: bool = True,
        return_scale: Optional[float] = None,
    ):
        assert state_encoding == "symbolic", "image-state dataset not implemented in Step 1"
        self.K = context_len
        self.state_dim = SYMBOLIC_STATE_DIM
        self.act_dim = NUM_ACTIONS
        self.fade_fraction = float(fade_fraction)

        files = sorted(glob.glob(os.path.join(data_dir, "ep_*.npz")))
        if max_episodes is not None:
            files = files[:max_episodes]
        if not files:
            raise FileNotFoundError(f"no ep_*.npz shards in {data_dir!r}; run collect first")

        self.episodes: List[Dict[str, np.ndarray]] = []
        self.ep_returns: List[float] = []
        all_states = []
        max_len = 0
        for fp in files:
            d = np.load(fp)
            actions = d["actions"].astype(np.int64)
            if len(actions) == 0:
                continue
            states = d["states"].astype(np.float32)
            rewards = d["rewards"].astype(np.float32)
            rtg = _discount_cumsum(rewards, gamma)
            self.episodes.append(dict(states=states, actions=actions, rtg=rtg))
            self.ep_returns.append(float(rtg[0]) if gamma == 1.0 else float(rewards.sum()))
            all_states.append(states)
            max_len = max(max_len, len(actions))

        if not self.episodes:
            raise ValueError(f"all shards in {data_dir!r} are empty")

        self.max_ep_len = max_len
        cat = np.concatenate(all_states, axis=0)
        if normalize:
            self.state_mean = cat.mean(axis=0)
            self.state_std = cat.std(axis=0) + 1e-6
        else:
            self.state_mean = np.zeros(self.state_dim, dtype=np.float32)
            self.state_std = np.ones(self.state_dim, dtype=np.float32)

        # return scaling: bring RTG into ~[0, 1] so the conditioning input is not OOD
        self.return_scale = float(return_scale) if return_scale else max(1.0, max(self.ep_returns))

        self.scramble_state = scramble_state
        if scramble_state:
            self.perm = np.random.default_rng(scramble_seed).permutation(self.state_dim)
        else:
            self.perm = np.arange(self.state_dim)

        self.ep_lens = np.array([len(e["actions"]) for e in self.episodes])
        self.sample_p = self.ep_lens / self.ep_lens.sum()

    def __len__(self) -> int:
        return int(self.ep_lens.sum())

    def _prep_states(self, s: np.ndarray) -> np.ndarray:
        s = (s - self.state_mean) / self.state_std
        s = s[:, self.perm]
        if self.fade_fraction > 0.0:
            keep = (np.random.random(s.shape) >= self.fade_fraction).astype(np.float32)
            s = s * keep
        return s

    def target_return_suggestion(self, quantile: float = 0.9) -> float:
        """In-distribution DT conditioning target (raw, before return_scale)."""
        return float(np.quantile(np.asarray(self.ep_returns), quantile))

    def __getitem__(self, idx: int):
        ei = int(np.random.choice(len(self.episodes), p=self.sample_p))
        ep = self.episodes[ei]
        T = len(ep["actions"])
        si = int(np.random.randint(0, T))
        end = min(si + self.K, T)

        s = self._prep_states(ep["states"][si:end]).astype(np.float32)
        a = ep["actions"][si:end].astype(np.int64)
        r = (ep["rtg"][si:end].astype(np.float32) / self.return_scale).reshape(-1, 1)
        ts = np.arange(si, end, dtype=np.int64)
        n = end - si

        pad = self.K - n
        if pad > 0:
            s = np.concatenate([np.zeros((pad, self.state_dim), np.float32), s], 0)
            a = np.concatenate([np.zeros(pad, np.int64), a], 0)
            r = np.concatenate([np.zeros((pad, 1), np.float32), r], 0)
            ts = np.concatenate([np.zeros(pad, np.int64), ts], 0)
            mask = np.concatenate([np.zeros(pad, np.float32), np.ones(n, np.float32)], 0)
        else:
            mask = np.ones(self.K, np.float32)

        return (
            torch.from_numpy(s),
            torch.from_numpy(a),
            torch.from_numpy(r),
            torch.from_numpy(ts),
            torch.from_numpy(mask),
        )

    def normalizer(self):
        """(mean, std, perm, return_scale) so closed-loop eval matches training."""
        return (self.state_mean.copy(), self.state_std.copy(),
                self.perm.copy(), self.return_scale)
