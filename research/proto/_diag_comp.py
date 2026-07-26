#!/usr/bin/env python
"""Diagnostic behind the inductive-bias finding (run_comp_bias): WHY no cheap bias recovers
compositional behavior. Prints per-FACTOR held-out behavior (not just joint), the predicted-combo
distribution, and -- decisively -- HEAD output vs reading the factors straight from the AUX
DECODERS. Findings (seed 0, 4000 steps):
  - LINEAR head: underfits even seen (0.80) and reads held-out factors at CHANCE (0.34/0.34),
    collapsing novel combos onto SEEN combos -> below-chance joint (a linear map can't gate output
    slices by action-type without a nonlinearity).
  - mlp+aux: entangled HEAD joint 0.11 (~chance) but AUX-DECODER joint 0.29 -> the factors ARE
    partially composably readable, yet the belief only PARTIALLY factorizes for novel combos
    (cross-decode ~0.7, not 1.0), capping joint ~0.29. The bottleneck is the recurrent inference's
    partial entanglement, not just the head -> composition needs disentangled inference, not a
    cheap output/loss bias."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import ALL_COMBOS, DEFAULT_HELDOUT, collect_episodes
from proto.comp_probe import _reps, probe, train_comp

heldout = DEFAULT_HELDOUT
seen = [c for c in ALL_COMBOS if c not in heldout]
SEED = 0
train_eps = collect_episodes(seen, n_episodes=800, seed=SEED, epsilon=0.2)
test_seen = collect_episodes(seen, n_episodes=260, seed=1000 + SEED, epsilon=0.2)
test_held = collect_episodes(heldout, n_episodes=260, seed=2000 + SEED, epsilon=0.2)


def first_tgt(r):
    return (r["used"] == 4) & (r["n_tg"] == 0) & (r["n_c1"] >= 1) & (r["n_c2"] >= 1)


import torch


def behav(m, eps, use_aux=False):
    r = _reps(m, eps)
    mask = first_tgt(r)
    if use_aux:                                  # read factors via the aux decoders, not the head
        h = torch.tensor(r["h"][mask]).float()
        l1, l2 = m.aux_logits(h)
        p1, p2 = l1.argmax(1).numpy(), l2.argmax(1).numpy()
    else:
        p1 = r["pred"][mask][:, 0:3].argmax(1); p2 = r["pred"][mask][:, 3:6].argmax(1)
    f1, f2 = r["f1"][mask], r["f2"][mask]
    c1, c2 = (p1 == f1), (p2 == f2)
    return int(mask.sum()), c1.mean(), c2.mean(), (c1 & c2).mean()


# The decisive test: mlp+aux trains factor decoders (aux_f1/aux_f2). Compare the entangled HEAD
# output vs reading factors straight from those DECODERS, on held-out combos.
for cond, kw in [("baseline_mlp", dict(head_type="mlp")),
                 ("linear", dict(head_type="linear")),
                 ("mlp+aux", dict(head_type="mlp", aux_factor=True))]:
    m = train_comp(train_eps, steps=4000, seed=SEED, **kw)
    rep = probe(m, test_seen, test_held, seed=SEED)
    print(f"\n=== {cond} ===  cross-decode f1/f2 {rep['f1_cross_heldout']}/{rep['f2_cross_heldout']}")
    for label, eps in [("seen", test_seen), ("held", test_held)]:
        n, a1, a2, j = behav(m, eps, use_aux=False)
        line = f"  [{label}] n={n} HEAD f1={a1:.3f} f2={a2:.3f} joint={j:.3f}"
        if kw.get("aux_factor"):
            _, b1, b2, bj = behav(m, eps, use_aux=True)
            line += f"   |  AUX-DECODER f1={b1:.3f} f2={b2:.3f} joint={bj:.3f}"
        print(line)
