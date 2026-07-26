"""The two action-token arms. Both decode the VPT factored action (8641 buttons + 121
camera) from a backbone hidden state, but represent/route actions differently.

Arm A (word + reserved action-axis): the action read-out is confined to a RESERVED slice
(the last d_a dims) of the hidden state, and env/word tokens have that slice zeroed on input
(see zero_action_slice), so the action subspace is a reserved channel rather than an
unconstrained dense projection. NOTE: the full "migrating primitive word-parts" analysis
(build-plan 2.3) additionally needs past-action INPUT tokens, which single-step / per-frame
BC does not feed — that migration probe is DISABLED until action feedback is added.

Arm B (in-space trigger tokens): primitives are tokens IN the shared space; firing is a
WHITENED-cosine Modern-Hopfield retrieval whose temperature beta is the sharpness knob.
Whitening (Park et al. causal inner product) is applied to BOTH the query and the triggers,
and the blended pattern + decode also live in whitened space (consistent metric). The
think/fire gate is intentionally OMITTED here: per-frame BC has no representable no-op
"think" outcome to supervise, so a gate would be a dead parameter — it is reintroduced at
the chunked/recurrent emission step where a no-env-effect continuation exists.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env_spec import NUM_BUTTONS, NUM_CAMERA


def zero_action_slice(tokens: torch.Tensor, d_a: int) -> torch.Tensor:
    """Zero the reserved action subspace (last d_a dims) of env/word tokens (differentiable)."""
    return torch.cat([tokens[..., :-d_a], torch.zeros_like(tokens[..., -d_a:])], dim=-1)


@torch.no_grad()
def fit_whitening(hidden: torch.Tensor, eps: float = 1e-3):
    """BERT-/causal-whitening (Park et al.) from a sample of hidden states [..., d]: returns
    (mean, W) such that (h - mean) @ W.T is decorrelated and isotropic (W = Σ^{-1/2}). This is what
    Arm B's cosine retrieval needs — raw transformer hidden states are anisotropic, so un-whitened
    cosine is dominated by a few rogue directions and any A-vs-B comparison is unreliable."""
    h = hidden.reshape(-1, hidden.shape[-1]).float()
    mean = h.mean(0)
    hc = h - mean
    cov = (hc.T @ hc) / max(1, hc.shape[0] - 1) + eps * torch.eye(h.shape[-1], device=h.device)
    evals, evecs = torch.linalg.eigh(cov)
    W = evecs @ torch.diag(evals.clamp_min(1e-8).rsqrt()) @ evecs.T
    return mean, W


class ArmAActionHead(nn.Module):
    def __init__(self, n_embd: int, d_a: int = 64):
        super().__init__()
        assert 0 < d_a < n_embd, "d_a must be a strict sub-slice of n_embd"
        self.d_a = d_a
        self.buttons = nn.Linear(d_a, NUM_BUTTONS)
        self.camera = nn.Linear(d_a, NUM_CAMERA)

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        a = h[..., -self.d_a:]                          # reserved action subspace
        return dict(buttons=self.buttons(a), camera=self.camera(a), action_axis=a)


class ArmBTriggerHead(nn.Module):
    """In-space trigger tokens + whitened-cosine Hopfield firing.

    whiten / whiten_mean: [n_embd,n_embd] + [n_embd] buffers (identity / zero until fit to the
    causal inner product / BERT-whitening of the hidden-state covariance, via set_whitening +
    fit_whitening). `whitened` flags whether it has been fit. Must be fit before any A-vs-B
    conclusion — raw anisotropic cosine is unreliable.
    """

    def __init__(self, n_embd: int, n_triggers: int = 32, beta_init: float = 5.0):
        super().__init__()
        self.n_embd = n_embd
        self.triggers = nn.Parameter(torch.randn(n_triggers, n_embd) * 0.02)
        self.log_beta = nn.Parameter(torch.tensor(float(math.log(beta_init))))  # >0 via exp
        self.dec_buttons = nn.Linear(n_embd, NUM_BUTTONS)
        self.dec_camera = nn.Linear(n_embd, NUM_CAMERA)
        self.register_buffer("whiten", torch.eye(n_embd))
        self.register_buffer("whiten_mean", torch.zeros(n_embd))
        self.register_buffer("whitened", torch.zeros(()))   # 0 until fit (a guard for eval code)

    def set_whitening(self, mean: torch.Tensor, W: torch.Tensor) -> None:
        assert W.shape == self.whiten.shape and mean.shape == self.whiten_mean.shape
        self.whiten.copy_(W)
        self.whiten_mean.copy_(mean)
        self.whitened.fill_(1.0)

    def _w(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize((x - self.whiten_mean) @ self.whiten.T, dim=-1)

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        hw = self._w(h)                                    # unit-norm whitened query
        tw = self._w(self.triggers)                        # unit-norm whitened triggers (same metric)
        sim = hw @ tw.T                                    # cosine in the whitened metric
        beta = torch.exp(self.log_beta)                    # sole inverse-temperature (sharpness)
        p_trig = F.softmax(beta * sim, dim=-1)             # Hopfield retrieval weights
        blended = p_trig @ tw                              # settle in the SAME (whitened) space
        return dict(buttons=self.dec_buttons(blended), camera=self.dec_camera(blended),
                    p_trig=p_trig, beta=beta)
