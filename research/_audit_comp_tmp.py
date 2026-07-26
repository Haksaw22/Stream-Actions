#!/usr/bin/env python
"""TEMPORARY audit script (delete after use): reproduces run_comp.py seed-0 exactly and adds the
diagnostics the HANDOVER claims but never computed in code:
  (a) held-out first-target predicted-combo distribution + fraction landing in the SEEN combo set
  (b) correlation of f1/f2 correctness (the 'anti-correlated errors' claim)
  (c) sample sizes n for the first-target masks
  (d) a RAW-GRID obs control (decode f1/f2 from raw one-hot grid, not the learned encoder)
  (e) reference baselines for the held-out joint (uniform=1/9; seen-prior=0; perfect-f1+uniform-f2=1/3)
"""
import collections
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from proto.compgrid import ALL_COMBOS, DEFAULT_HELDOUT, TARGET, collect_episodes  # noqa: E402
from proto.comp_probe import _reps, probe, train_comp  # noqa: E402
from proto.recurrent_probe import grouped_probe  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
heldout = DEFAULT_HELDOUT
seen = [c for c in ALL_COMBOS if c not in heldout]
print(f"[audit] seed {SEED} seen {seen} heldout {heldout}")

# identical to run_comp.py main() for this seed
train_eps = collect_episodes(seen, n_episodes=800, seed=SEED, epsilon=0.2)
test_seen = collect_episodes(seen, n_episodes=800 // 3, seed=1000 + SEED, epsilon=0.2)
test_held = collect_episodes(heldout, n_episodes=800 // 3, seed=2000 + SEED, epsilon=0.2)
m = train_comp(train_eps, steps=4000, seed=SEED)
rep = probe(m, test_seen, test_held, seed=SEED)
for k, v in rep.items():
    if k != "verdict":
        print(f"  rep[{k}] = {v}")

rh = _reps(m, test_held)
rs = _reps(m, test_seen)


def first_tgt(r):
    return (r["used"] == TARGET) & (r["n_tg"] == 0) & (r["n_c1"] >= 1) & (r["n_c2"] >= 1)


for label, r in [("HELD-OUT", rh), ("SEEN", rs)]:
    mask = first_tgt(r)
    p1 = r["pred"][mask][:, 0:3].argmax(1)
    p2 = r["pred"][mask][:, 3:6].argmax(1)
    f1, f2 = r["f1"][mask], r["f2"][mask]
    c1, c2 = (p1 == f1), (p2 == f2)
    n = int(mask.sum())
    in_seen = float(np.mean([(a, b) in set(seen) for a, b in zip(p1.tolist(), p2.tolist())]))
    in_held = float(np.mean([(a, b) in set(heldout) for a, b in zip(p1.tolist(), p2.tolist())]))
    phi = float(np.corrcoef(c1.astype(float), c2.astype(float))[0, 1]) if n > 2 else float("nan")
    print(f"\n[{label} first-target] n={n}  f1={c1.mean():.3f} f2={c2.mean():.3f} "
          f"joint={(c1 & c2).mean():.3f}  indep-expectation={c1.mean() * c2.mean():.3f}")
    print(f"  corr(c1,c2) phi = {phi:.3f}   exactly-one-correct = {float((c1 ^ c2).mean()):.3f}")
    print(f"  predicted combo lands in SEEN set: {in_seen:.3f}   in HELDOUT set: {in_held:.3f}")
    print(f"  predicted-combo dist: {collections.Counter(zip(p1.tolist(), p2.tolist()))}")
    print(f"  true-combo dist:      {collections.Counter(zip(f1.tolist(), f2.tolist()))}")

# (d) raw-grid obs control: decode factors from the RAW one-hot grid + state (episode split),
# bypassing the learned obs encoder -- the strongest form of the obs-leak check.
def raw_feats(eps):
    G = np.stack([[s["grid"] for s in e] for e in eps])      # [E,T,3,3]
    S = np.stack([[s["state"] for s in e] for e in eps])     # [E,T,1]
    E, T = G.shape[:2]
    oh = np.eye(5, dtype=np.float32)[G.reshape(E * T, -1)]   # [ET,9,5]
    return np.concatenate([oh.reshape(E * T, -1), S.reshape(E * T, -1)], 1)


X = raw_feats(test_seen)
for fac, ncue in [("f1", rs["n_c1"]), ("f2", rs["n_c2"])]:
    msk = ncue >= 1
    acc = grouped_probe(X[msk], rs[fac][msk], rs["ep"][msk], seed=SEED)
    print(f"\n[raw-grid obs control, seen, post-cue] decode {fac}: {acc:.3f} (chance 0.333)")

print("\n[reference baselines for held-out joint] uniform-guess=0.111  "
      "always-predict-a-seen-combo=0.000  perfect-f1+uniform-f2=0.333")
