"""Disentangled-inference probe: can the substrate be MADE to compose behaviorally?

run_comp_bias (item 9) found no cheap output/loss bias recovers held-out compositional behavior on
CompGrid — the bottleneck is the recurrent inference ENTANGLING the two factors (cross-decode ~0.7,
not ceiling). This tests whether a structural change to the INFERENCE fixes it, via a ladder that
isolates where the inductive bias must live (the first rung that composes is the answer):

  single        1 GRU, joint MLP head            (entangled inference + entangled readout = baseline)
  split_readout 1 GRU, f1/f2 read from separate   (factor the READOUT only; shared inference)
                halves of the hidden state
  soft_slots    2 recurrent slots, a LEARNED gate (factor inference, routing DISCOVERED; f1<-slot0,
                routes evidence; f1<-slot0/f2<-slot1   f2<-slot1)
  hard_slots    2 slots, evidence hard-split by    (disentangled upper bound)
                factor channel; f1<-slot0/f2<-slot1

Reuses comp_probe.probe (cross-decode + leak-free behavioral joint, seen vs held-out combos).
NOTE: the slot modes carry ~2x recurrent capacity; the baseline already fits SEEN at ~0.94, so its
failure is entanglement, not capacity — a held-out gain from the slots is about structure.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compgrid import F1_SLICE, F2_SLICE, N_ACTIONS, N_F1, N_F2, N_OBJ, OUT_DIM
from .comp_probe import _stack


class FactoredRecurrentModel(nn.Module):
    def __init__(self, grid_cells: int, state_dim: int, d_embed: int = 8, hidden: int = 96,
                 mode: str = "single", slot_dim: int = 96):
        super().__init__()
        self.mode = mode
        self.hidden = hidden
        self.slot_dim = slot_dim
        self.cell_emb = nn.Embedding(N_OBJ, d_embed)
        self.obs_proj = nn.Linear(grid_cells * d_embed + state_dim, hidden)
        self.prev_act_emb = nn.Embedding(N_ACTIONS + 1, hidden)
        self.prev_out_proj = nn.Linear(OUT_DIM, hidden)
        self.act_emb = nn.Embedding(N_ACTIONS, hidden)
        self.grid_cells = grid_cells

        if mode in ("single", "split_readout"):
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
            if mode == "single":
                self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                          nn.Linear(hidden, OUT_DIM))
            else:                                   # read f1/f2 from separate halves of h
                hh = hidden // 2
                self.head_f1 = nn.Linear(hh + hidden, N_F1)
                self.head_f2 = nn.Linear(hidden - hh + hidden, N_F2)
        elif mode in ("soft_slots", "hard_slots", "slots_joint", "slots_compete"):
            self.n_slots = 4 if mode == "slots_compete" else 2
            self.cells = nn.ModuleList([nn.GRUCell(hidden, slot_dim) for _ in range(self.n_slots)])
            # readout: factored (f1<-slot0, f2<-slot1) tells the model the slot<->factor assignment;
            # joint (over ALL slots) tells it NOTHING -> it must discover the structure itself.
            self.factored_readout = mode in ("soft_slots", "hard_slots")
            if self.factored_readout:
                self.head_f1 = nn.Linear(slot_dim + hidden, N_F1)
                self.head_f2 = nn.Linear(slot_dim + hidden, N_F2)
            else:
                self.head = nn.Sequential(nn.Linear(self.n_slots * slot_dim + hidden, hidden),
                                          nn.GELU(), nn.Linear(hidden, OUT_DIM))
            if mode == "hard_slots":                # evidence hard-split by factor channel
                self.ev0 = nn.Linear(N_F1, hidden)
                self.ev1 = nn.Linear(N_F2, hidden)
            elif mode == "soft_slots":              # per-slot sigmoid gate (no competition)
                self.router = nn.Linear(OUT_DIM, 2)
            elif mode == "slots_compete":           # softmax COMPETITION over slots (RIMs-style)
                self.router = nn.Linear(hidden, self.n_slots)
            # slots_joint: no router (same evidence to all slots; joint readout)
        else:
            raise ValueError(mode)

    def obs_feat(self, grid, state):
        B, T, gh, gw = grid.shape
        e = self.cell_emb(grid.reshape(B, T, gh * gw)).reshape(B, T, -1)
        return self.obs_proj(torch.cat([e, state], -1))

    def forward(self, grid, state, action, prev_action, prev_outcome):
        of = self.obs_feat(grid, state)
        pae = self.prev_act_emb(prev_action)
        ae = self.act_emb(action)
        B, T, H = of.shape

        if self.mode == "single":
            h, _ = self.gru(of + pae + self.prev_out_proj(prev_outcome))
            return self.head(torch.cat([h, ae], -1)), h, of

        if self.mode == "split_readout":
            h, _ = self.gru(of + pae + self.prev_out_proj(prev_outcome))
            hh = H // 2
            f1 = self.head_f1(torch.cat([h[..., :hh], ae], -1))
            f2 = self.head_f2(torch.cat([h[..., hh:], ae], -1))
            return torch.cat([f1, f2], -1), h, of

        # slot modes: per-step recurrence so each slot integrates its own evidence
        n = self.n_slots
        ev_full = self.prev_out_proj(prev_outcome)              # [B,T,hidden]
        slots = [of.new_zeros(B, self.slot_dim) for _ in range(n)]
        seqs = [[] for _ in range(n)]
        for t in range(T):
            base = of[:, t] + pae[:, t]
            ev = ev_full[:, t]
            if self.mode == "hard_slots":
                ins = [base + self.ev0(prev_outcome[:, t, F1_SLICE]),
                       base + self.ev1(prev_outcome[:, t, F2_SLICE])]
            elif self.mode == "soft_slots":
                g = torch.sigmoid(self.router(prev_outcome[:, t]))             # [B,2] independent gates
                ins = [base + g[:, k:k + 1] * ev for k in range(n)]
            elif self.mode == "slots_compete":
                g = torch.softmax(self.router(base + ev), dim=-1)             # [B,n] competition
                ins = [base + g[:, k:k + 1] * ev for k in range(n)]
            else:                                                             # slots_joint: no gate
                ins = [base + ev for _ in range(n)]
            for k in range(n):
                slots[k] = self.cells[k](ins[k], slots[k]); seqs[k].append(slots[k])
        slot_seq = [torch.stack(s, 1) for s in seqs]
        h = torch.cat(slot_seq, -1)
        if self.factored_readout:
            f1 = self.head_f1(torch.cat([slot_seq[0], ae], -1))
            f2 = self.head_f2(torch.cat([slot_seq[1], ae], -1))
            return torch.cat([f1, f2], -1), h, of
        return self.head(torch.cat(slot_seq + [ae], -1)), h, of


def train_factored(train_eps, mode="single", steps=4000, batch=64, lr=1e-3, seed=0, hidden=96):
    torch.manual_seed(seed)
    d = _stack(train_eps)
    gh, gw = d["grid"].shape[-2:]
    m = FactoredRecurrentModel(gh * gw, d["state"].shape[-1], mode=mode, hidden=hidden)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    import numpy as np
    rng = np.random.default_rng(seed)
    n = d["grid"].shape[0]
    m.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        pred, _h, _of = m(d["grid"][b], d["state"][b], d["action"][b],
                          d["prev_action"][b], d["prev_outcome"][b])
        loss = F.mse_loss(pred, d["outcome"][b])
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 1000 == 0:
            print(f"  disent[{mode}] it {it+1}/{steps} mse {float(loss.detach()):.4f}")
    return m
