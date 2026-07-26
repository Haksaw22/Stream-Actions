"""Perception projector — the LLM's real job: project the ENVIRONMENT (image + privileged
state) into the LLM word-embedding space, as a few tokens. Primitives stay thin (the heads);
the rich semantics live here.

LLaVA-style: a small CNN over the 128x128 POV -> spatial tokens -> linear to n_embd, plus a
PaLM-E-style continuous state token from the privileged vector. Start cheap; the Q-Former /
Perceiver-Resampler upgrade (fixed learned queries) is a drop-in later.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PerceptionProjector(nn.Module):
    def __init__(self, n_embd: int, privileged_dim: int, n_visual_tokens: int = 16):
        super().__init__()
        side = int(round(n_visual_tokens ** 0.5))
        assert side * side == n_visual_tokens, "n_visual_tokens must be a perfect square"
        self.n_visual_tokens = n_visual_tokens

        # 128 -> 64 -> 32 -> 16 -> 8, channels 32/64/128/256
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GELU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((side, side))      # -> [B,256,side,side]
        self.visual_proj = nn.Linear(256, n_embd)
        self.state_proj = nn.Sequential(
            nn.Linear(privileged_dim, n_embd), nn.GELU(), nn.Linear(n_embd, n_embd))
        self.ln = nn.LayerNorm(n_embd)

    def forward(self, image: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        """image [B,3,128,128] float (0..1); privileged [B,P] float -> tokens [B, n_visual+1, n_embd]."""
        B = image.shape[0]
        feat = self.pool(self.cnn(image))                   # [B,256,s,s]
        feat = feat.flatten(2).transpose(1, 2)              # [B, s*s, 256]
        vis = self.visual_proj(feat)                        # [B, n_visual, n_embd]
        state = self.state_proj(privileged).unsqueeze(1)    # [B, 1, n_embd]
        tokens = torch.cat([vis, state], dim=1)
        return self.ln(tokens)
