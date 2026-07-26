"""Recurrent Design-2 substrate — a COMPRESSED carried state so horizons aren't bounded
by a token-stream context window.

Per step: perception(image, privileged) -> tokens; the carried state is injected as one
token alongside perception + an action query; the transformer attends within the step; the
action arm reads the query position; the GRU state is then updated FROM the post-attention
hidden (so memory accumulates the backbone's abstractions, not a raw pixel mean-pool).

COST NOTE (review H7): the O(1)/step claim is INFERENCE-ONLY. During training the whole
T-step rollout is one autograd graph -> activation memory is O(T) (full CNN + blocks per
step). Today there is no cross-window state threading (each window starts from zeroed state
via forward(state=None)), so BPTT depth == context_len exactly; raising context_len, or
adding cross-window carry, is what would OOM. Add truncated BPTT (state.detach() at chunk
boundaries) + activation checkpointing before going long-horizon.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vlm.model import Block
from .heads import ArmAActionHead, ArmBTriggerHead, zero_action_slice
from .projector import PerceptionProjector
from .substrate import MCConfig, freeze_, init_weights_


class MCRecurrentSubstrate(nn.Module):
    def __init__(self, cfg: MCConfig, state_dim: int = 512):
        super().__init__()
        self.cfg = cfg
        self.n_embd = cfg.n_embd
        self.state_dim = state_dim
        self.perception = PerceptionProjector(cfg.n_embd, cfg.privileged_dim, cfg.n_visual_tokens)
        self.gru = nn.GRUCell(cfg.n_embd, state_dim)
        self.state_proj = nn.Linear(state_dim, cfg.n_embd)
        self.action_query = nn.Parameter(torch.randn(1, 1, cfg.n_embd) * 0.02)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg.n_embd, cfg.n_head, cfg.dropout)
                                     for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = (ArmAActionHead(cfg.n_embd, cfg.d_a) if cfg.arm == "A"
                     else ArmBTriggerHead(cfg.n_embd, cfg.n_triggers))

        self.apply(init_weights_)                # C1 (GRUCell keeps its own default init)
        if cfg.freeze_backbone:
            freeze_(self.blocks)
        if cfg.freeze_state_proj:
            freeze_(self.perception.state_proj)

    def init_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.state_dim, device=device)

    def step(self, image_t, privileged_t, state):
        tok = self.perception(image_t, privileged_t)        # [B, Kv+1, h]
        state_tok = self.state_proj(state).unsqueeze(1)     # [B, 1, h]
        ctx = torch.cat([tok, state_tok], dim=1)
        if self.cfg.arm == "A":
            ctx = zero_action_slice(ctx, self.head.d_a)     # reserve action subspace
        q = self.action_query.expand(tok.shape[0], -1, -1)
        x = self.drop(torch.cat([ctx, q], dim=1))
        for blk in self.blocks:
            x = blk(x, None)
        h_act = self.ln_f(x)[:, -1, :]                      # action-query hidden
        new_state = self.gru(h_act, state)                  # M4: update from post-attention hidden
        return self.head(h_act), new_state, h_act

    def forward(self, images, privileged, state=None) -> dict:
        """images [B,T,3,128,128], privileged [B,T,P] -> per-step buttons/camera logits."""
        B, T = images.shape[:2]
        if state is None:
            state = self.init_state(B, images.device)
        buttons, camera = [], []
        for t in range(T):
            out, state, _h = self.step(images[:, t], privileged[:, t], state)
            buttons.append(out["buttons"])
            camera.append(out["camera"])
        return dict(buttons=torch.stack(buttons, 1), camera=torch.stack(camera, 1), state=state)

    @torch.no_grad()
    def hidden_states(self, images, privileged, state=None) -> torch.Tensor:
        """[B,T,n_embd] action-query hiddens — the space Arm B's whitening must be fit on."""
        B, T = images.shape[:2]
        state = self.init_state(B, images.device) if state is None else state
        hs = []
        for t in range(T):
            _out, state, h_act = self.step(images[:, t], privileged[:, t], state)
            hs.append(h_act)
        return torch.stack(hs, 1)

    @torch.no_grad()
    def fit_whitening_(self, images, privileged):
        """Fit + install Arm B's whitening from a sample of action-query hiddens (call after
        training, before any A-vs-B comparison). No-op guard for Arm A."""
        assert self.cfg.arm == "B", "whitening only applies to Arm B"
        from .heads import fit_whitening
        mean, W = fit_whitening(self.hidden_states(images, privileged))
        self.head.set_whitening(mean, W)
        return mean, W

    def loss(self, images, privileged, buttons_target, camera_target) -> torch.Tensor:
        out = self.forward(images, privileged)
        b = out["buttons"].reshape(-1, out["buttons"].shape[-1])
        c = out["camera"].reshape(-1, out["camera"].shape[-1])
        return (F.cross_entropy(b, buttons_target.reshape(-1))
                + F.cross_entropy(c, camera_target.reshape(-1)))


class SlottedMCRecurrentSubstrate(nn.Module):
    """Design-2 substrate with a MODULAR (slotted) carried state instead of one monolithic GRU.

    The toy science (proto/disentangle.py, REVIEW §6c/§6d) established — across BOTH GRU and
    transformer substrates — that a single recurrent/attention state ENTANGLES factors and cannot
    compose to adversarially-novel combinations, while SEPARATE per-factor recurrent slots + a
    per-factor readout can. `MCRecurrentSubstrate` is exactly the single-GRU case the toy says will
    NOT compose. This is the convergent port: K modular slots, each a GRUCell updated from the
    post-attention hidden through a learned soft router (soft_slots style), injected as K tokens so
    the backbone attends over modular memory.

    READOUT NOTE (load-bearing per the toy): composition needs a PER-FACTOR readout that assigns
    each factor to its own slot. Minecraft has no predefined factors, so this class ships the
    necessary slotted STATE (a drop-in replacement for the single GRU) with a joint readout
    (action head on the post-attention hidden, which has attended to all slots). The per-factor
    readout is instantiated per composition-experiment (e.g. assign VPT button-groups, or
    tool/biome factors, to slots) when the held-out factor structure is defined — that experiment
    needs the live env / real held-out splits and is the next step after this port.
    """

    def __init__(self, cfg: MCConfig, state_dim: int = 512):
        super().__init__()
        self.cfg = cfg
        self.n_embd = cfg.n_embd
        self.n_slots = cfg.n_slots
        self.slot_dim = state_dim // cfg.n_slots          # split capacity across slots (matched)
        self.perception = PerceptionProjector(cfg.n_embd, cfg.privileged_dim, cfg.n_visual_tokens)
        self.slots = nn.ModuleList([nn.GRUCell(cfg.n_embd, self.slot_dim)
                                    for _ in range(cfg.n_slots)])
        self.slot_proj = nn.ModuleList([nn.Linear(self.slot_dim, cfg.n_embd)
                                        for _ in range(cfg.n_slots)])   # each slot -> a token
        self.router = nn.Linear(cfg.n_embd, cfg.n_slots)  # soft gate: route the hidden to slots
        self.action_query = nn.Parameter(torch.randn(1, 1, cfg.n_embd) * 0.02)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg.n_embd, cfg.n_head, cfg.dropout)
                                     for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = (ArmAActionHead(cfg.n_embd, cfg.d_a) if cfg.arm == "A"
                     else ArmBTriggerHead(cfg.n_embd, cfg.n_triggers))
        self.apply(init_weights_)
        if cfg.freeze_backbone:
            freeze_(self.blocks)
        if cfg.freeze_state_proj:
            freeze_(self.perception.state_proj)

    def init_state(self, batch, device):
        return torch.zeros(batch, self.n_slots, self.slot_dim, device=device)

    def step(self, image_t, privileged_t, slots):
        tok = self.perception(image_t, privileged_t)                  # [B, Kv+1, h]
        slot_toks = torch.stack([self.slot_proj[k](slots[:, k]) for k in range(self.n_slots)], 1)
        ctx = torch.cat([tok, slot_toks], dim=1)                       # perception + K slot tokens
        if self.cfg.arm == "A":
            ctx = zero_action_slice(ctx, self.head.d_a)
        q = self.action_query.expand(tok.shape[0], -1, -1)
        x = self.drop(torch.cat([ctx, q], dim=1))
        for blk in self.blocks:
            x = blk(x, None)
        h_act = self.ln_f(x)[:, -1, :]                                 # post-attention hidden
        g = torch.sigmoid(self.router(h_act))                          # [B, n_slots] per-slot gate
        new = torch.stack([self.slots[k](g[:, k:k + 1] * h_act, slots[:, k])
                           for k in range(self.n_slots)], 1)           # routed per-slot update
        return self.head(h_act), new, h_act

    def forward(self, images, privileged, state=None) -> dict:
        B, T = images.shape[:2]
        slots = self.init_state(B, images.device) if state is None else state
        buttons, camera = [], []
        for t in range(T):
            out, slots, _h = self.step(images[:, t], privileged[:, t], slots)
            buttons.append(out["buttons"]); camera.append(out["camera"])
        return dict(buttons=torch.stack(buttons, 1), camera=torch.stack(camera, 1), state=slots)

    def loss(self, images, privileged, buttons_target, camera_target) -> torch.Tensor:
        out = self.forward(images, privileged)
        b = out["buttons"].reshape(-1, out["buttons"].shape[-1])
        c = out["camera"].reshape(-1, out["camera"].shape[-1])
        return (F.cross_entropy(b, buttons_target.reshape(-1))
                + F.cross_entropy(c, camera_target.reshape(-1)))

    @torch.no_grad()
    def hidden_states(self, images, privileged, state=None) -> torch.Tensor:
        B, T = images.shape[:2]
        slots = self.init_state(B, images.device) if state is None else state
        hs = []
        for t in range(T):
            _o, slots, h_act = self.step(images[:, t], privileged[:, t], slots)
            hs.append(h_act)
        return torch.stack(hs, 1)

    @torch.no_grad()
    def fit_whitening_(self, images, privileged):
        assert self.cfg.arm == "B", "whitening only applies to Arm B"
        from .heads import fit_whitening
        mean, W = fit_whitening(self.hidden_states(images, privileged))
        self.head.set_whitening(mean, W)
        return mean, W


def _smoke():
    torch.manual_seed(0)
    B, T = 2, 4
    for arm in ("A", "B"):
        cfg = MCConfig(n_embd=128, n_layer=2, n_head=4, n_triggers=16, arm=arm)
        m = MCRecurrentSubstrate(cfg, state_dim=256)
        imgs = torch.rand(B, T, 3, 128, 128)
        priv = torch.randn(B, T, cfg.privileged_dim)
        bt, ct = torch.randint(0, 8641, (B, T)), torch.randint(0, 121, (B, T))
        out = m(imgs, priv)
        assert out["buttons"].shape == (B, T, 8641) and out["state"].shape == (B, 256)
        loss = m.loss(imgs, priv, bt, ct)
        loss.backward()
        g = sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None)
        whit = ""
        if arm == "B":                          # P0 regression guard: whitening must actually fit
            assert float(m.head.whitened) == 0.0
            m.fit_whitening_(imgs, priv)
            assert float(m.head.whitened) == 1.0 and not torch.allclose(
                m.head.whiten, torch.eye(cfg.n_embd)), "Arm-B whitening did not fit"
            whit = " whitened=1"
        print(f"arm {arm}: recurrent loss={float(loss):.3f} grad={g:.1f} "
              f"finite={bool(torch.isfinite(loss))}{whit}")
    # slotted substrate: modular K-slot carried state (NOTE: joint readout — NOT composition-
    # capable until a per-factor readout is added; see REVIEW-2026-06-10.md §6c)
    for arm in ("A", "B"):
        cfg = MCConfig(n_embd=128, n_layer=2, n_head=4, n_triggers=16, arm=arm, n_slots=4)
        m = SlottedMCRecurrentSubstrate(cfg, state_dim=256)
        imgs = torch.rand(B, T, 3, 128, 128); priv = torch.randn(B, T, cfg.privileged_dim)
        bt, ct = torch.randint(0, 8641, (B, T)), torch.randint(0, 121, (B, T))
        out = m(imgs, priv)
        assert out["buttons"].shape == (B, T, 8641)
        assert out["state"].shape == (B, cfg.n_slots, 256 // cfg.n_slots), out["state"].shape
        loss = m.loss(imgs, priv, bt, ct); loss.backward()
        g = sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None)
        # every slot must receive gradient (no dead slot)
        slot_g = [sum(float(p.grad.norm()) for p in m.slots[k].parameters() if p.grad is not None)
                  for k in range(cfg.n_slots)]
        assert all(sg > 0 for sg in slot_g), slot_g
        print(f"slotted arm {arm}: loss={float(loss):.3f} grad={g:.1f} slots={cfg.n_slots} "
              f"per-slot-grad>0={all(sg>0 for sg in slot_g)}")
    print("MC-1 recurrent (Design-2) + slotted smoke OK")


if __name__ == "__main__":
    _smoke()
