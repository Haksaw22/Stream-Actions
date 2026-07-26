"""MC-1 substrate (first cut): perception projector + transformer backbone + a swappable
action arm (A or B). Single-step decision for now — the recurrent/compressed Design-2
backbone (recurrent.py), chunked emission + RTC, and the latent-action bridge are the
subsequent MC-1 steps.

Backbone stays at n_embd=768 / 12 layers / 12 heads so the GPT-2 init + matched_stats
transfer controls (reused from vlm.model) apply unchanged. Token sequence per decision:
    [ perception tokens (visual + privileged) , action_query ]
causal attention, read the action_query (last) position -> action head. For Arm A, the
reserved action-slice of perception tokens is zeroed so the action subspace is a reserved
channel (not env content).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from vlm.model import (Block, _assert_gpt2_compatible, _copy_gpt2_blocks,  # reuse the controls
                       _load_gpt2, _matched_statistics_from_gpt2)
from .heads import ArmAActionHead, ArmBTriggerHead, zero_action_slice
from .projector import PerceptionProjector


@dataclass
class MCConfig:
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    dropout: float = 0.1
    privileged_dim: int = 32
    n_visual_tokens: int = 16
    arm: str = "A"               # "A" | "B"
    d_a: int = 64                # Arm A reserved action-subspace width (< n_embd)
    n_triggers: int = 32         # Arm B trigger count
    init: str = "scratch"        # "scratch" | "gpt2" | "matched_stats"  (controls reused from Step 1)
    gpt2_name: str = "gpt2"      # distilgpt2 also needs n_layer=6 (asserted in from_config)
    freeze_backbone: bool = False  # freeze transformer blocks (word geometry)
    freeze_state_proj: bool = False  # freeze the projector.state_proj — the reference frame the
                                     # scramble control + migration probe need to be meaningful
    scramble: bool = False       # privileged-input permutation control (valid only when the
    scramble_seed: int = 0       #   projection it lands on is frozen — see freeze_state_proj)
    n_slots: int = 4             # SlottedMCRecurrentSubstrate: # of modular recurrent slots
                                 #   (toy result: a single recurrent state can't compose;
                                 #   separate per-factor slots can — see proto/disentangle.py)

    def __post_init__(self):
        # The scramble falsification control is only valid if the projection the permuted input
        # lands on is FROZEN; otherwise a trainable state_proj just re-learns the permutation and
        # the control is a silent no-op. Enforce the contract at construction.
        if self.scramble and not self.freeze_state_proj:
            raise ValueError("scramble=True requires freeze_state_proj=True — a trainable "
                             "state_proj would absorb the input permutation and void the control.")


def init_weights_(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
    elif isinstance(m, nn.LayerNorm):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)


def freeze_(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


class MCSubstrate(nn.Module):
    def __init__(self, cfg: MCConfig):
        super().__init__()
        self.cfg = cfg
        self.n_embd = cfg.n_embd
        self.perception = PerceptionProjector(cfg.n_embd, cfg.privileged_dim, cfg.n_visual_tokens)
        self.action_query = nn.Parameter(torch.randn(1, 1, cfg.n_embd) * 0.02)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg.n_embd, cfg.n_head, cfg.dropout)
                                     for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = (ArmAActionHead(cfg.n_embd, cfg.d_a) if cfg.arm == "A"
                     else ArmBTriggerHead(cfg.n_embd, cfg.n_triggers))

        self.apply(init_weights_)            # C1: defined 'scratch' init (gpt2/matched_stats copy after)
        if cfg.freeze_backbone:
            freeze_(self.blocks)             # ln_f intentionally left trainable (see review L4)
        if cfg.freeze_state_proj:
            freeze_(self.perception.state_proj)

    def _encode(self, image, privileged):
        tok = self.perception(image, privileged)        # [B, Kv+1, h]
        if self.cfg.arm == "A":
            tok = zero_action_slice(tok, self.head.d_a)  # reserve the action subspace
        q = self.action_query.expand(tok.shape[0], -1, -1)
        x = self.drop(torch.cat([tok, q], dim=1))
        for blk in self.blocks:
            x = blk(x, None)
        return self.ln_f(x)[:, -1, :]                    # action_query position

    def forward(self, image, privileged) -> dict:
        return self.head(self._encode(image, privileged))

    @torch.no_grad()
    def hidden_states(self, image, privileged) -> torch.Tensor:
        """[B, n_embd] action-query hiddens — the space Arm B's whitening must be fit on."""
        return self._encode(image, privileged)

    @torch.no_grad()
    def fit_whitening_(self, image, privileged):
        """Fit + install Arm B whitening from a sample of hiddens (after training, before A-vs-B)."""
        assert self.cfg.arm == "B", "whitening only applies to Arm B"
        from .heads import fit_whitening
        mean, W = fit_whitening(self.hidden_states(image, privileged))
        self.head.set_whitening(mean, W)
        return mean, W

    def loss(self, image, privileged, buttons_target, camera_target) -> torch.Tensor:
        out = self.forward(image, privileged)
        return (F.cross_entropy(out["buttons"], buttons_target)
                + F.cross_entropy(out["camera"], camera_target))

    @classmethod
    def from_config(cls, cfg: MCConfig):
        model = cls(cfg)
        if cfg.init == "scratch":
            return model
        if cfg.init in ("gpt2", "matched_stats"):
            gpt2 = _load_gpt2(cfg.gpt2_name)
            _assert_gpt2_compatible(model, gpt2)
            (_copy_gpt2_blocks if cfg.init == "gpt2" else _matched_statistics_from_gpt2)(model, gpt2)
            return model
        raise ValueError(f"unknown init: {cfg.init!r}")


def _smoke():
    torch.manual_seed(0)
    B = 4
    for arm in ("A", "B"):
        cfg = MCConfig(n_embd=128, n_layer=2, n_head=4, n_triggers=16, arm=arm,
                       freeze_backbone=True, freeze_state_proj=True)
        m = MCSubstrate.from_config(cfg)
        img, priv = torch.rand(B, 3, 128, 128), torch.randn(B, cfg.privileged_dim)
        bt, ct = torch.randint(0, 8641, (B,)), torch.randint(0, 121, (B,))
        out = m(img, priv)
        assert out["buttons"].shape == (B, 8641) and out["camera"].shape == (B, 121)
        loss = m.loss(img, priv, bt, ct)
        loss.backward()
        g = sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None)
        if arm == "B":                          # P0 regression guard: whitening must actually fit
            assert float(m.head.whitened) == 0.0  # identity until fit
            m.fit_whitening_(img, priv)
            assert float(m.head.whitened) == 1.0 and not torch.allclose(
                m.head.whiten, torch.eye(cfg.n_embd)), "Arm-B whitening did not fit"
        extra = (f"axis={tuple(out['action_axis'].shape)}" if arm == "A"
                 else f"p_trig={tuple(out['p_trig'].shape)} beta={float(out['beta']):.2f} whitened=1")
        print(f"arm {arm}: loss={float(loss):.3f} grad={g:.2f} finite={bool(torch.isfinite(loss))} | {extra}")
    # P0 regression guard: the scramble control must refuse a trainable state_proj
    try:
        MCConfig(scramble=True, freeze_state_proj=False); raise AssertionError("no guard!")
    except ValueError:
        pass
    print("MC-1 substrate smoke OK (Arm-B whitening fits; scramble guard fires)")


if __name__ == "__main__":
    _smoke()
