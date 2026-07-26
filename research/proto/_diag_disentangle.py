#!/usr/bin/env python
"""Diagnostic: does soft_slots GENUINELY discover the factor routing, or pass via some shortcut?
Train a soft_slots model, then read the learned router gates conditioned on which factor the
previous step revealed. If the gate routes f1-evidence to one slot and f2-evidence to the other
(consistently), the model discovered the disentanglement; the per-slot factor decode confirms each
slot specializes to one factor."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import ALL_COMBOS, CUE1, CUE2, DEFAULT_HELDOUT, F1_SLICE, F2_SLICE, collect_episodes
from proto.comp_probe import _stack
from proto.disentangle import train_factored

seen = [c for c in ALL_COMBOS if c not in DEFAULT_HELDOUT]
train_eps = collect_episodes(seen, n_episodes=600, seed=0, epsilon=0.2)
test = collect_episodes(seen, n_episodes=150, seed=1000, epsilon=0.2)
m = train_factored(train_eps, mode="soft_slots", steps=4000, seed=0)
m.eval()

d = _stack(test)
with torch.no_grad():
    po = d["prev_outcome"]                                   # [B,T,6]
    gates = torch.sigmoid(m.router(po)).reshape(-1, 2).numpy()  # [N,2] per-slot gate
po_flat = po.reshape(-1, po.shape[-1]).numpy()
f1_evid = po_flat[:, F1_SLICE].sum(1) > 0                    # prev step revealed f1 (cue1 outcome)
f2_evid = po_flat[:, F2_SLICE].sum(1) > 0
print("=== learned router gate (mean) by evidence type ===")
print(f"  when PREV revealed f1: slot0={gates[f1_evid,0].mean():.3f} slot1={gates[f1_evid,1].mean():.3f}  (n={f1_evid.sum()})")
print(f"  when PREV revealed f2: slot0={gates[f2_evid,0].mean():.3f} slot1={gates[f2_evid,1].mean():.3f}  (n={f2_evid.sum()})")
print(f"  no evidence:           slot0={gates[~(f1_evid|f2_evid),0].mean():.3f} slot1={gates[~(f1_evid|f2_evid),1].mean():.3f}")
print("Disentangled routing => f1-evidence and f2-evidence drive DIFFERENT slots.")
