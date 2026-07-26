"""Extension rungs for the disentangled-inference ladder (review follow-up, 2026-06-10).

Two cells the item-11/12 ladder never ran, which decide WHERE the compositional inductive
bias lives (the review's single highest-value missing experiment):

  single_factored  1 monolithic GRU; per-factor LINEAR readouts that each read the FULL
                   hidden state (not halves, unlike split_readout). Isolates "factored
                   readout alone, no state partition".
                   - If this composes: the readout, not the slot partition, carries the
                     bias (item 11's slot emphasis would be overturned).
                   - If it fails: the conjunction (slots + factored readout) is genuinely
                     necessary (sharpens items 11/12).
  slots_norouter   2 separate GRUCell slots, NO router (both slots get the full evidence
                   un-gated), factored readout. soft_slots' learned router was shown to be
                   nearly flat (_diag_disentangle), so this tests whether the router
                   contributes anything beyond the slot/readout structure. Expectation if
                   the router is a no-op: ~= soft_slots (0.557).

Protocol is IDENTICAL to proto/run_disentangle.py / logs/_resumable_disent.py:
episodes 800 / steps 4000 / seeds 0..2; data seeds train=seed, seen=1000+seed,
held=2000+seed; epsilon 0.2; probe = comp_probe.probe. Results land in
logs/disent_results/<mode>_s<seed>_h96.json alongside the reproduction.

  python proto/disentangle_ext.py single_factored:0 single_factored:1 ... slots_norouter:2
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import (ALL_COMBOS, DEFAULT_HELDOUT, F1_SLICE, F2_SLICE, N_ACTIONS,  # noqa
                            N_F1, N_F2, N_OBJ, OUT_DIM, collect_episodes)
from proto.comp_probe import _stack, probe  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "disent_results")
EPISODES, STEPS = 800, 4000


class ExtFactoredModel(nn.Module):
    """Mirrors proto/disentangle.FactoredRecurrentModel hyperparameters exactly."""

    def __init__(self, grid_cells: int, state_dim: int, d_embed: int = 8, hidden: int = 96,
                 mode: str = "single_factored", slot_dim: int = 96):
        super().__init__()
        assert mode in ("single_factored", "slots_norouter")
        self.mode = mode
        self.hidden = hidden
        self.slot_dim = slot_dim
        self.cell_emb = nn.Embedding(N_OBJ, d_embed)
        self.obs_proj = nn.Linear(grid_cells * d_embed + state_dim, hidden)
        self.prev_act_emb = nn.Embedding(N_ACTIONS + 1, hidden)
        self.prev_out_proj = nn.Linear(OUT_DIM, hidden)
        self.act_emb = nn.Embedding(N_ACTIONS, hidden)
        self.grid_cells = grid_cells

        if mode == "single_factored":
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
            # per-factor LINEAR readouts over the FULL hidden state (the missing 2x2 cell;
            # contrast split_readout which reads disjoint HALVES of h)
            self.head_f1 = nn.Linear(hidden + hidden, N_F1)
            self.head_f2 = nn.Linear(hidden + hidden, N_F2)
        else:                                    # slots_norouter
            self.cells = nn.ModuleList([nn.GRUCell(hidden, slot_dim) for _ in range(2)])
            self.head_f1 = nn.Linear(slot_dim + hidden, N_F1)
            self.head_f2 = nn.Linear(slot_dim + hidden, N_F2)

    def obs_feat(self, grid, state):
        B, T, gh, gw = grid.shape
        e = self.cell_emb(grid.reshape(B, T, gh * gw)).reshape(B, T, -1)
        return self.obs_proj(torch.cat([e, state], -1))

    def forward(self, grid, state, action, prev_action, prev_outcome):
        of = self.obs_feat(grid, state)
        pae = self.prev_act_emb(prev_action)
        ae = self.act_emb(action)
        B, T, H = of.shape

        if self.mode == "single_factored":
            h, _ = self.gru(of + pae + self.prev_out_proj(prev_outcome))
            f1 = self.head_f1(torch.cat([h, ae], -1))
            f2 = self.head_f2(torch.cat([h, ae], -1))
            return torch.cat([f1, f2], -1), h, of

        # slots_norouter: per-step recurrence, full un-gated evidence to BOTH slots
        ev_full = self.prev_out_proj(prev_outcome)
        slots = [of.new_zeros(B, self.slot_dim) for _ in range(2)]
        seqs = [[], []]
        for t in range(T):
            base = of[:, t] + pae[:, t]
            ins = base + ev_full[:, t]
            for k in range(2):
                slots[k] = self.cells[k](ins, slots[k])
                seqs[k].append(slots[k])
        slot_seq = [torch.stack(s, 1) for s in seqs]
        h = torch.cat(slot_seq, -1)
        f1 = self.head_f1(torch.cat([slot_seq[0], ae], -1))
        f2 = self.head_f2(torch.cat([slot_seq[1], ae], -1))
        return torch.cat([f1, f2], -1), h, of


def train_ext(train_eps, mode, steps=STEPS, batch=64, lr=1e-3, seed=0, hidden=96):
    torch.manual_seed(seed)
    d = _stack(train_eps)
    gh, gw = d["grid"].shape[-2:]
    m = ExtFactoredModel(gh * gw, d["state"].shape[-1], mode=mode, hidden=hidden)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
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
            print(f"  ext[{mode}] it {it+1}/{steps} mse {float(loss.detach()):.4f}", flush=True)
    return m


def run_combo(mode: str, seed: int, hidden: int) -> dict:
    heldout = DEFAULT_HELDOUT
    seen = [c for c in ALL_COMBOS if c not in heldout]
    t0 = time.time()
    print(f"[ext] {mode} seed {seed} hidden {hidden}: collecting data ...", flush=True)
    train_eps = collect_episodes(seen, n_episodes=EPISODES, seed=seed, epsilon=0.2)
    test_seen = collect_episodes(seen, n_episodes=EPISODES // 3, seed=1000 + seed, epsilon=0.2)
    test_held = collect_episodes(heldout, n_episodes=EPISODES // 3, seed=2000 + seed, epsilon=0.2)
    m = train_ext(train_eps, mode=mode, seed=seed, hidden=hidden)
    r = probe(m, test_seen, test_held, seed=seed)
    res = dict(
        mode=mode, seed=seed, hidden=hidden,
        seen_joint=r["seen_first"]["joint"], held_joint=r["heldout_first"]["joint"],
        cross1=r["f1_cross_heldout"], cross2=r["f2_cross_heldout"],
        wall_s=round(time.time() - t0, 1),
    )
    print(f"[ext] DONE {mode} seed {seed} h{hidden}: cross {res['cross1']}/{res['cross2']}"
          f" JOINT seen {res['seen_joint']} HELD-OUT {res['held_joint']} ({res['wall_s']}s)",
          flush=True)
    return res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for spec in sys.argv[1:]:
        parts = spec.split(":")
        mode, seed = parts[0], int(parts[1])
        hidden = int(parts[2]) if len(parts) > 2 else 96
        path = os.path.join(OUT_DIR, f"{mode}_s{seed}_h{hidden}.json")
        if os.path.exists(path):
            print(f"[ext] SKIP (done): {path}", flush=True)
            continue
        res = run_combo(mode, seed, hidden)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, path)
    print("[ext] ALL COMBOS IN ARGLIST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
