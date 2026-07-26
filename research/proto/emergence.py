"""Latent-action bridge for UseGrid + the context-separation probe.

Trains a VQ inverse+forward dynamics model on (o_t, o_{t+1}) transitions (same recipe as
minecraft/latent_actions.py, with a small grid encoder), then asks the emergence question:
do the latent codes assigned to `use` transitions SEPARATE by the use EFFECT (eat/open/attack/
loot)? High mutual-information between code and effect = the thin primitive's context-dependent
meaning emerged as distinct latent structure (the project's core claim), de-risked on a toy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .usegrid import EFFECTS, N_OBJ, USE


@dataclass
class BridgeConfig:
    d_embed: int = 8
    feat_dim: int = 64
    code_dim: int = 16
    codebook_size: int = 12     # room beyond the 4 use-effects + move/turn transition types
    commit_beta: float = 0.25
    ema_decay: float = 0.99
    var_weight: float = 1.0
    cov_weight: float = 0.04


class GridEncoder(nn.Module):
    def __init__(self, cfg: BridgeConfig, grid_cells: int, state_dim: int):
        super().__init__()
        self.emb = nn.Embedding(N_OBJ, cfg.d_embed)
        self.grid_proj = nn.Linear(grid_cells * cfg.d_embed, cfg.feat_dim)
        self.state_proj = nn.Linear(state_dim, cfg.feat_dim)

    def forward(self, grid: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        e = self.emb(grid).flatten(1)
        return self.grid_proj(e) + self.state_proj(state)


class LatentBridge(nn.Module):
    def __init__(self, cfg: BridgeConfig, grid_cells: int, state_dim: int):
        super().__init__()
        self.cfg = cfg
        self.encoder = GridEncoder(cfg, grid_cells, state_dim)
        self.inverse = nn.Sequential(nn.Linear(2 * cfg.feat_dim, cfg.feat_dim), nn.GELU(),
                                     nn.Linear(cfg.feat_dim, cfg.code_dim))
        self.forward_dyn = nn.Sequential(nn.Linear(cfg.feat_dim + cfg.code_dim, cfg.feat_dim),
                                         nn.GELU(), nn.Linear(cfg.feat_dim, cfg.feat_dim))
        self.register_buffer("codebook", torch.randn(cfg.codebook_size, cfg.code_dim) * 0.1)
        self.register_buffer("ema_size", torch.zeros(cfg.codebook_size))
        self.register_buffer("ema_w", self.codebook.clone())

    @torch.no_grad()
    def _ema(self, z_e, idx):
        K, d = self.cfg.codebook_size, self.cfg.ema_decay
        oh = F.one_hot(idx, K).type_as(z_e)
        self.ema_size.mul_(d).add_(oh.sum(0), alpha=1 - d)
        self.ema_w.mul_(d).add_(oh.T @ z_e, alpha=1 - d)
        n = self.ema_size.sum()
        smoothed = (self.ema_size + 1e-5) / (n + K * 1e-5) * n
        self.codebook.copy_(self.ema_w / smoothed.unsqueeze(1))
        dead = self.ema_size < 1.0
        if dead.any():
            r = torch.randint(0, z_e.shape[0], (int(dead.sum()),))
            self.codebook[dead] = z_e[r]; self.ema_w[dead] = z_e[r]; self.ema_size[dead] = 1.0

    def quantize(self, z_e):
        dist = (z_e.unsqueeze(1) - self.codebook.unsqueeze(0)).pow(2).sum(-1)
        idx = dist.argmin(1)
        commit = (self.codebook[idx].detach() - z_e).pow(2).sum(-1).mean()
        if self.training:
            self._ema(z_e.detach(), idx)
        z_q = z_e + (self.codebook[idx] - z_e).detach()
        return z_q, idx, commit

    @staticmethod
    def _vicreg(f):
        std = torch.sqrt(f.var(0) + 1e-4)
        var = F.relu(1 - std).mean()
        fc = f - f.mean(0, keepdim=True)
        cov = (fc.T @ fc) / max(1, f.shape[0] - 1)
        return var, (cov - torch.diag(torch.diag(cov))).pow(2).sum() / f.shape[1]

    def forward(self, gt, st, gtp, stp):
        f_t, f_tp = self.encoder(gt, st), self.encoder(gtp, stp)
        z_e = self.inverse(torch.cat([f_t, f_tp], -1))
        z_q, idx, commit = self.quantize(z_e)
        pred = self.forward_dyn(torch.cat([f_t, z_q], -1))
        recon = (pred - f_tp.detach()).pow(2).mean()
        var, cov = self._vicreg(torch.cat([f_t, f_tp], 0))
        loss = recon + self.cfg.commit_beta * commit + self.cfg.var_weight * var + self.cfg.cov_weight * cov
        return dict(code_idx=idx, loss=loss, recon=recon, var=var)


def _to_tensors(trans: List[Dict]):
    g = lambda k: torch.from_numpy(np.stack([t[k] for t in trans]))
    return (g("grid_t").long(), torch.from_numpy(np.stack([t["state_t"] for t in trans])),
            g("grid_tp1").long(), torch.from_numpy(np.stack([t["state_tp1"] for t in trans])))


def train_bridge(trans: List[Dict], cfg: BridgeConfig = None, steps: int = 2500,
                 batch: int = 256, lr: float = 1e-3, seed: int = 0) -> LatentBridge:
    torch.manual_seed(seed)
    cfg = cfg or BridgeConfig()
    gt, st, gtp, stp = _to_tensors(trans)
    grid_cells = gt.shape[1] * gt.shape[2]
    m = LatentBridge(cfg, grid_cells, st.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = len(trans)
    rng = np.random.default_rng(seed)
    m.train()
    for it in range(steps):
        b = rng.integers(0, n, size=batch)
        out = m(gt[b], st[b], gtp[b], stp[b])
        opt.zero_grad(); out["loss"].backward(); opt.step()
        if (it + 1) % 500 == 0:
            print(f"  bridge it {it+1}/{steps} loss {float(out['loss']):.3f} "
                  f"recon {float(out['recon']):.3f} codes_used "
                  f"{int((m.ema_size>1).sum())}/{cfg.codebook_size}")
    return m


@torch.no_grad()
def codes_for(m: LatentBridge, trans: List[Dict]) -> np.ndarray:
    m.eval()
    gt, st, gtp, stp = _to_tensors(trans)
    return m(gt, st, gtp, stp)["code_idx"].numpy()


def _mutual_info(codes: np.ndarray, labels: np.ndarray) -> float:
    n = len(codes)
    mi = 0.0
    for c in np.unique(codes):
        for e in np.unique(labels):
            p_ce = np.mean((codes == c) & (labels == e))
            if p_ce > 0:
                mi += p_ce * np.log(p_ce / (np.mean(codes == c) * np.mean(labels == e)))
    return mi


def context_separation_probe(m: LatentBridge, trans: List[Dict], n_null: int = 200,
                             seed: int = 0) -> Dict:
    """Among `use` transitions: do codes separate by EFFECT? MI vs shuffle null + a confusion table."""
    use = [t for t in trans if t["action"] == USE]
    codes = codes_for(m, use)
    effs = np.array([t["effect"] for t in use])
    eff_ids = sorted(np.unique(effs))
    mi = _mutual_info(codes, effs)
    h_eff = -sum((np.mean(effs == e)) * np.log(np.mean(effs == e)) for e in eff_ids)
    rng = np.random.default_rng(seed)
    null = np.array([_mutual_info(codes, rng.permutation(effs)) for _ in range(n_null)])
    p = float((1 + (null >= mi).sum()) / (n_null + 1))

    # per-effect dominant code + purity (how cleanly each effect maps to one code)
    table = {}
    for e in eff_ids:
        ec = codes[effs == e]
        vals, cnts = np.unique(ec, return_counts=True)
        dom = int(vals[cnts.argmax()])
        table[EFFECTS[e]] = dict(n=int((effs == e).sum()), dominant_code=dom,
                                 purity=round(float(cnts.max() / cnts.sum()), 3))
    distinct = len({v["dominant_code"] for v in table.values()})
    nmi = mi / h_eff if h_eff > 0 else 0.0
    verdict = _verdict(p, nmi, distinct, len(eff_ids))
    return dict(n_use=len(use), mi=round(mi, 4), normalized_mi=round(nmi, 3),
                mi_null_mean=round(float(null.mean()), 4), p_value=round(p, 4),
                effects=table, distinct_dominant_codes=distinct, n_effects=len(eff_ids),
                verdict=verdict)


def _verdict(p: float, nmi: float, distinct: int, n_eff: int) -> str:
    if p < 0.05 and nmi >= 0.5 and distinct >= max(2, n_eff - 1):
        return (f"EMERGENCE: the thin `use` primitive's context-dependent meanings separated into "
                f"distinct latent codes (normalized MI {nmi:.2f}, {distinct}/{n_eff} effects -> own "
                f"code, p={p:.3f}). The core claim holds on the toy -> worth scaling to Minecraft.")
    if p < 0.05 and nmi > 0.15:
        return (f"PARTIAL: codes carry significant but incomplete effect structure (nMI {nmi:.2f}, "
                f"p={p:.3f}). The mechanism shows signal but doesn't cleanly disentangle use-meanings.")
    return (f"NO emergence: latent codes do not separate `use` by context above the shuffle null "
            f"(nMI {nmi:.2f}, p={p:.3f}). The bottleneck isn't discovering context-dependent meaning here.")
