#!/usr/bin/env python
"""Norm-matched controls for the word-anchoring result (review follow-up, 2026-06-10).

The 2026-06-10 audit found the item-4/5 'structured prior helps generalization' positive is
SCALE-confounded: every structured condition also has small init norms (gpt2-PCA ~1.9,
glove ~5.6) vs the default nn.Embedding ~10, the pos_emb (norm ~10) is never normalized, the
encoder is post-norm, and the measured analogy score is monotone in init norm
(random@10 -> 0.70, glove@5.6 -> 0.82-0.84, gpt2@1.9 -> 0.88-0.96). No condition isolates
structure from scale. This runs the missing 2x2:

  random            default init               (large norm, no structure)   [reference]
  random_matched    Gaussian rescaled to the    (small norm, no structure)  <- THE control
                    gpt2-anchor mean row norm
  gpt2              PCA-100 anchors             (small norm, structured)     [reference]
  gpt2_upscaled     same anchors rescaled to    (large norm, structured)
                    the default-init mean norm

Read: random_matched ~= gpt2  => the whole effect is SCALE (item 4's positive dies).
      random_matched ~= random AND gpt2_upscaled ~= gpt2 => structure is real.
      Both move => structure and scale each contribute.

  python proto/run_anchor_matched.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.run_anchor import train  # noqa: E402
from proto.run_discriminate import D, build, gpt2_vectors  # noqa: E402
from proto.substrate_probe import analogy_completion  # noqa: E402
from proto.usegrid import N_ACTIONS, N_OBJ, collect_transitions  # noqa: E402


def _rescale_rows(M: np.ndarray, target_mean_norm: float) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return (M / (norms + 1e-9) * target_mean_norm).astype(np.float32)


def main():
    trans = collect_transitions(n_episodes=300, seed=0, epsilon=0.35)
    g0 = np.stack([t["grid_t"] for t in trans])
    grid_cells, state_dim = g0.shape[1] * g0.shape[2], len(trans[0]["state_t"])

    objG, actG, _vecG = gpt2_vectors()
    anchor_norm_obj = float(np.linalg.norm(objG, axis=1).mean())
    anchor_norm_act = float(np.linalg.norm(actG, axis=1).mean())
    # default nn.Embedding rows are N(0,1) -> mean norm ~ sqrt(D); measure it exactly
    torch.manual_seed(0)
    default_norm = float(torch.nn.Embedding(N_OBJ + N_ACTIONS, D).weight
                         .norm(dim=1).mean())
    print(f"[matched] anchor norms obj {anchor_norm_obj:.2f} act {anchor_norm_act:.2f}; "
          f"default-init mean norm {default_norm:.2f}")

    def random_matched(seed):
        r = np.random.default_rng(5000 + seed)
        obj = _rescale_rows(r.standard_normal((N_OBJ, D)), anchor_norm_obj)
        act = _rescale_rows(r.standard_normal((N_ACTIONS, D)), anchor_norm_act)
        return obj, act

    gpt2_up = (_rescale_rows(objG, default_norm), _rescale_rows(actG, default_norm))

    conds = [("random", lambda s: None),
             ("random_matched", random_matched),
             ("gpt2", lambda s: (objG, actG)),
             ("gpt2_upscaled", lambda s: gpt2_up)]

    print(f"\n{'condition':<18}{'analogy(mean)':>14}{'fwd_loss':>10}  (3 seeds)")
    results = {}
    for name, vfn in conds:
        anas, losses = [], []
        for seed in (0, 1, 2):
            m = build(grid_cells, state_dim, vfn(seed), seed)
            losses.append(train(m, trans, steps=3000, seed=seed))
            anas.append(analogy_completion(m, trans, seed=seed)["analogy_acc"])
        results[name] = anas
        print(f"{name:<18}{np.mean(anas):>14.3f}{np.mean(losses):>10.4f}"
              f"   (analogy {[round(x, 2) for x in anas]})", flush=True)

    rm, g, r, gu = (np.mean(results[k]) for k in
                    ("random_matched", "gpt2", "random", "gpt2_upscaled"))
    print()
    if rm >= g - 0.05:
        print(f"VERDICT: SCALE explains it — norm-matched random ({rm:.2f}) ~= gpt2 ({g:.2f}); "
              "the 'structured prior' positive of items 4-5 is an init-scale effect.")
    elif rm <= r + 0.05 and gu >= g - 0.05:
        print(f"VERDICT: STRUCTURE is real — matching norms does not help random ({rm:.2f} vs "
              f"{r:.2f}) and upscaling does not hurt gpt2 ({gu:.2f} vs {g:.2f}).")
    else:
        print(f"VERDICT: MIXED — structure and scale both contribute "
              f"(random {r:.2f} -> matched {rm:.2f} vs gpt2 {g:.2f}; upscaled gpt2 {gu:.2f}).")


if __name__ == "__main__":
    main()
