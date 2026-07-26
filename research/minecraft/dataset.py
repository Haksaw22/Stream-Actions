"""MC dataset — serve fixed-length windows from ingest shards for the recurrent substrate
(behaviour cloning of the VPT factored action).

Shard schema (minecraft/ingest.py): images uint8 [T,128,128,3], buttons_index int64 [T],
camera_index int64 [T], privileged float32 [T,P], rewards float32 [T].

Yields per item:
  images      [K,3,128,128] float (0..1, CHW)
  privileged  [K,P+1]       float (normalized [+ optional scramble perm]; LAST channel is an
                            AVAILABILITY flag: 1=scaffold present, 0=faded-out — so the model
                            distinguishes "faded" from "value==mean")
  buttons     [K]           int64  ([0,8641))
  camera      [K]           int64  ([0,121))

Sampling is DETERMINISTIC in idx (flat (episode,start) table) so DataLoader(shuffle=True)
epochs properly and the (arm,seed) data stream is reproducible / worker-safe (M2).
"""
from __future__ import annotations

import glob
import json
import os
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .env_spec import NUM_BUTTONS, NUM_CAMERA


class MCSequenceDataset(Dataset):
    def __init__(self, data_dir: str, context_len: int = 16, normalize: bool = True,
                 fade_fraction: float = 0.0, scramble: bool = False, scramble_seed: int = 0,
                 max_episodes: Optional[int] = None):
        self.K = context_len
        files = sorted(glob.glob(os.path.join(data_dir, "ep_*.npz")))
        if max_episodes is not None:
            files = files[:max_episodes]
        if not files:
            raise FileNotFoundError(f"no ep_*.npz in {data_dir!r}; run ingest first")
        self._check_meta(data_dir)

        self.episodes: List[dict] = []
        self.index: List[tuple] = []   # flat (episode_i, start) table -> deterministic idx
        priv_all = []
        for fp in files:
            d = np.load(fp)
            b = d["buttons_index"].astype(np.int64)
            if len(b) < context_len:
                continue
            assert b.max(initial=0) < NUM_BUTTONS, f"buttons_index >= {NUM_BUTTONS} in {fp}"
            c = d["camera_index"].astype(np.int64)
            assert c.max(initial=0) < NUM_CAMERA, f"camera_index >= {NUM_CAMERA} in {fp}"
            ei = len(self.episodes)
            self.episodes.append(dict(images=d["images"], buttons=b, camera=c,
                                      privileged=d["privileged"].astype(np.float32)))
            priv_all.append(self.episodes[-1]["privileged"])
            self.index += [(ei, s) for s in range(len(b) - context_len + 1)]
        if not self.episodes:
            raise ValueError(f"no episode in {data_dir!r} has >= {context_len} steps")

        P = self.episodes[0]["privileged"].shape[1]
        self.privileged_dim = P + 1   # + availability channel
        cat = np.concatenate(priv_all, axis=0)
        self.priv_mean = cat.mean(0) if normalize else np.zeros(P, np.float32)
        self.priv_std = (cat.std(0) + 1e-6) if normalize else np.ones(P, np.float32)
        self.perm = (np.random.default_rng(scramble_seed).permutation(P) if scramble
                     else np.arange(P))
        # deterministic per-window fade flags (whole-window scaffold->fade)
        self.fade_flags = (np.random.default_rng(scramble_seed + 1).random(len(self.index))
                           < fade_fraction)

    @staticmethod
    def _check_meta(data_dir: str) -> None:
        mp = os.path.join(data_dir, "dataset_meta.json")
        if not os.path.exists(mp):
            return
        meta = json.load(open(mp))
        if "num_buttons" in meta:
            assert meta["num_buttons"] == NUM_BUTTONS, f"meta num_buttons {meta['num_buttons']}"
        if "num_camera" in meta:
            assert meta["num_camera"] == NUM_CAMERA, f"meta num_camera {meta['num_camera']}"

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        ei, si = self.index[idx]
        ep = self.episodes[ei]
        sl = slice(si, si + self.K)
        img = ep["images"][sl].astype(np.float32) / 255.0
        img = np.transpose(img, (0, 3, 1, 2))                      # [K,3,128,128]
        priv = ((ep["privileged"][sl] - self.priv_mean) / self.priv_std)[:, self.perm]
        if self.fade_flags[idx]:
            priv = np.zeros_like(priv)
            avail = np.zeros((self.K, 1), np.float32)
        else:
            avail = np.ones((self.K, 1), np.float32)
        priv = np.concatenate([priv, avail], axis=1).astype(np.float32)  # [K,P+1]
        return (torch.from_numpy(img).float(), torch.from_numpy(priv).float(),
                torch.from_numpy(ep["buttons"][sl]), torch.from_numpy(ep["camera"][sl]))

    def normalizer(self):
        return self.priv_mean.copy(), self.priv_std.copy(), self.perm.copy()
