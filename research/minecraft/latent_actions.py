"""Latent-action bridge (Genie / LAPO / LAPA style) — the emergence substrate.

Learn a small vocabulary of latent action codes from unlabeled transitions via an
inverse+forward dynamics pair under a VQ bottleneck:

    inverse:  (o_t, o_{t+1})  -> z_e -> [VQ] -> code z_q
    forward:  (o_t, z_q[, privileged_scaffold]) -> ô_{t+1}   (next-frame FEATURES)

The bottleneck forces z to capture the *agent-controllable* part of the transition; its
MEANING emerges from reconstruction. A tiny grounding head maps codes -> VPT factored
actions (privileged/IDM-labeled during the scaffold, faded out).

Review-hardened:
- C2 (collapse): the shared encoder cannot collapse to a constant — a VICReg variance+
  covariance term keeps features informative; report EXPLAINED VARIANCE, not raw MSE.
- H5 (codebook collapse): EMA codebook updates + dead-code revival (not a plain Parameter
  trained only on argmin-selected codes).
- H6 (identifiability, arXiv:2510.01337): a per-code controllability score (spread of the
  forward prediction across codes) to FILTER codes that encode exogenous (non-agent) motion;
  privileged state is fed to the FORWARD predictor (not the inverse encoder) during scaffold
  so z need not encode contextual/exogenous variance.
- L7: VQ/commit/recon reduced by SUM over feature/code dim so weights are dimension-invariant.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env_spec import NUM_BUTTONS, NUM_CAMERA


@dataclass
class LatentActionConfig:
    feat_dim: int = 256
    code_dim: int = 32
    codebook_size: int = 32
    commit_beta: float = 0.25
    ema_decay: float = 0.99
    dead_code_threshold: float = 1.0    # ema cluster size below this -> revive
    var_weight: float = 1.0             # VICReg variance hinge
    cov_weight: float = 0.04            # VICReg covariance
    privileged_dim: int = 0             # >0 routes privileged into the FORWARD predictor (scaffold)
    ground: bool = True


class FrameEncoder(nn.Module):
    def __init__(self, feat_dim: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GELU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(256, feat_dim)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.proj(self.cnn(image).flatten(1))


class LatentActionModel(nn.Module):
    def __init__(self, cfg: LatentActionConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = FrameEncoder(cfg.feat_dim)
        self.inverse = nn.Sequential(
            nn.Linear(2 * cfg.feat_dim, cfg.feat_dim), nn.GELU(),
            nn.Linear(cfg.feat_dim, cfg.code_dim))
        self.forward_dyn = nn.Sequential(
            nn.Linear(cfg.feat_dim + cfg.code_dim, cfg.feat_dim), nn.GELU(),
            nn.Linear(cfg.feat_dim, cfg.feat_dim))
        if cfg.privileged_dim:
            self.priv_proj = nn.Linear(cfg.privileged_dim, cfg.feat_dim)
        if cfg.ground:
            self.ground_buttons = nn.Linear(cfg.code_dim, NUM_BUTTONS)
            self.ground_camera = nn.Linear(cfg.code_dim, NUM_CAMERA)
        # EMA codebook (buffers, not Parameters)
        self.register_buffer("codebook", torch.randn(cfg.codebook_size, cfg.code_dim) * 0.1)
        self.register_buffer("ema_cluster_size", torch.zeros(cfg.codebook_size))
        self.register_buffer("ema_w", self.codebook.clone())

    @torch.no_grad()
    def _ema_update(self, z_e: torch.Tensor, idx: torch.Tensor) -> None:
        K, d = self.cfg.codebook_size, self.cfg.ema_decay
        onehot = F.one_hot(idx, K).type_as(z_e)            # [B,K]
        counts = onehot.sum(0)                             # [K]
        dw = onehot.T @ z_e                                # [K,code_dim]
        self.ema_cluster_size.mul_(d).add_(counts, alpha=1 - d)
        self.ema_w.mul_(d).add_(dw, alpha=1 - d)
        n = self.ema_cluster_size.sum()
        eps = 1e-5
        smoothed = (self.ema_cluster_size + eps) / (n + K * eps) * n
        self.codebook.copy_(self.ema_w / smoothed.unsqueeze(1))
        dead = self.ema_cluster_size < self.cfg.dead_code_threshold  # revive dead codes
        if dead.any() and z_e.shape[0] > 0:
            r = torch.randint(0, z_e.shape[0], (int(dead.sum()),), device=z_e.device)
            self.codebook[dead] = z_e[r]
            self.ema_w[dead] = z_e[r]
            self.ema_cluster_size[dead] = 1.0

    def quantize(self, z_e: torch.Tensor):
        dist = (z_e.unsqueeze(1) - self.codebook.unsqueeze(0)).pow(2).sum(-1)  # [B,K]
        idx = dist.argmin(dim=1)
        z_q = self.codebook[idx]
        commit_loss = (z_q.detach() - z_e).pow(2).sum(-1).mean()  # sum over code_dim (L7)
        if self.training:
            self._ema_update(z_e.detach(), idx)
        z_q_st = z_e + (z_q - z_e).detach()                # straight-through
        return z_q_st, idx, commit_loss

    @staticmethod
    def _vicreg(f: torch.Tensor):
        std = torch.sqrt(f.var(dim=0) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        fc = f - f.mean(dim=0, keepdim=True)
        cov = (fc.T @ fc) / max(1, f.shape[0] - 1)
        off = cov - torch.diag(torch.diag(cov))
        cov_loss = off.pow(2).sum() / f.shape[1]
        return var_loss, cov_loss

    def forward(self, o_t, o_tp1, privileged=None) -> dict:
        f_t, f_tp1 = self.encoder(o_t), self.encoder(o_tp1)
        z_e = self.inverse(torch.cat([f_t, f_tp1], dim=-1))
        z_q, idx, commit_loss = self.quantize(z_e)
        pred = self.forward_dyn(torch.cat([f_t, z_q], dim=-1))
        if privileged is not None and hasattr(self, "priv_proj"):
            pred = pred + self.priv_proj(privileged)       # scaffold: priv explains exogenous var
        tgt = f_tp1.detach()
        recon_loss = (pred - tgt).pow(2).mean()            # mean (stable; commit is summed, L7)
        var_loss, cov_loss = self._vicreg(torch.cat([f_t, f_tp1], dim=0))
        loss = (recon_loss + self.cfg.commit_beta * commit_loss
                + self.cfg.var_weight * var_loss + self.cfg.cov_weight * cov_loss)
        tv = (tgt - tgt.mean(0, keepdim=True)).pow(2).mean().item()
        ev = (1.0 - recon_loss.item() / tv) if tv > 1e-3 else float("nan")  # nan until feats spread
        out = dict(pred_feat=pred, code_idx=idx, z_q=z_q, recon_loss=recon_loss,
                   commit_loss=commit_loss, var_loss=var_loss, cov_loss=cov_loss, loss=loss,
                   explained_var=ev)
        if self.cfg.ground:
            out["ground_buttons"] = self.ground_buttons(z_q)
            out["ground_camera"] = self.ground_camera(z_q)
        return out

    def ground_loss(self, out, buttons_target, camera_target) -> torch.Tensor:
        return (F.cross_entropy(out["ground_buttons"], buttons_target)
                + F.cross_entropy(out["ground_camera"], camera_target))

    @torch.no_grad()
    def controllability_scores(self, o_t) -> torch.Tensor:
        """Per-code spread of the forward prediction (fixed o_t). Low score => the code barely
        changes the predicted future => likely encodes exogenous (non-agent) dynamics -> filter
        it out before treating codes as primitives or feeding the discovery probe (H6)."""
        f_t = self.encoder(o_t)                            # [B,feat]
        preds = torch.stack([self.forward_dyn(torch.cat(
            [f_t, self.codebook[k].unsqueeze(0).expand(f_t.shape[0], -1)], dim=-1))
            for k in range(self.cfg.codebook_size)], dim=1)  # [B,K,feat]
        return (preds - preds.mean(1, keepdim=True)).pow(2).sum(-1).mean(0)  # [K]

    @torch.no_grad()
    def code_usage(self, o_t, o_tp1) -> torch.Tensor:
        was = self.training
        self.eval()
        idx = self.forward(o_t, o_tp1)["code_idx"]
        if was:
            self.train()
        return torch.bincount(idx, minlength=self.cfg.codebook_size)


def _smoke():
    torch.manual_seed(0)
    B = 8
    cfg = LatentActionConfig(codebook_size=16, privileged_dim=10)
    m = LatentActionModel(cfg)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    o_t = torch.rand(B, 3, 128, 128)
    o_tp1 = torch.rand(B, 3, 128, 128)
    priv = torch.randn(B, 10)
    for _ in range(20):  # a few steps so EMA/revival can act
        out = m(o_t, o_tp1, privileged=priv)
        gl = m.ground_loss(out, torch.randint(0, 8641, (B,)), torch.randint(0, 121, (B,)))
        opt.zero_grad(); (out["loss"] + gl).backward(); opt.step()
    used = int((m.code_usage(o_t, o_tp1) > 0).sum())
    ctrl = m.controllability_scores(o_t)
    print(f"latent-action: recon={float(out['recon_loss']):.3f} commit={float(out['commit_loss']):.3f} "
          f"var={float(out['var_loss']):.3f} EV={out['explained_var']:.3f} codes_used={used}/{cfg.codebook_size} "
          f"ctrl[min,max]=[{float(ctrl.min()):.2e},{float(ctrl.max()):.2e}]")
    print("latent-action bridge smoke OK")


if __name__ == "__main__":
    _smoke()
