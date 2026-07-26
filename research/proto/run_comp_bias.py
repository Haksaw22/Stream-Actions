#!/usr/bin/env python
"""Can a COMPOSITIONAL INDUCTIVE BIAS recover behavioral composition?

run_comp.py found: CompGrid's inferred belief partially factorizes for novel (f1,f2) combinations
(cross-decode ~0.73 >> chance) but the BC-trained MLP head does NOT recombine (held-out joint
~0.23 vs seen ~0.94). This sweep asks whether a bias closes the behavioral gap, on shared data:

  baseline_mlp   nonlinear MLP head, no aux           (the negative baseline)
  linear         LINEAR readout head (output bias)    -- a linear map can only systematically
                                                          recombine factor-subspaces, not memorize
  mlp+aux        MLP head + auxiliary factor-decode    (representation bias) -- pressures h to
                 loss on h                                encode f1,f2 cleanly/linearly
  linear+aux     both biases together

Headline = HELD-OUT first-target JOINT accuracy (zero-shot composition) per condition vs the seen
0.94 and chance 0.11. If linear/aux lifts it toward seen, composition can be made free-ish; if not,
the substrate needs a deeper change before Minecraft.

  python proto/run_comp_bias.py --episodes 800 --steps 4000 --seeds 3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import ALL_COMBOS, DEFAULT_HELDOUT, collect_episodes  # noqa: E402
from proto.comp_probe import probe, train_comp  # noqa: E402

CONDS = [
    ("baseline_mlp", dict(head_type="mlp", aux_factor=False)),
    ("linear", dict(head_type="linear", aux_factor=False)),
    ("mlp+aux", dict(head_type="mlp", aux_factor=True)),
    ("linear+aux", dict(head_type="linear", aux_factor=True)),
]


def main():
    p = argparse.ArgumentParser(description="compositional inductive-bias sweep on CompGrid")
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seeds", type=int, default=3)
    a = p.parse_args()

    heldout = DEFAULT_HELDOUT
    seen = [c for c in ALL_COMBOS if c not in heldout]
    print(f"[bias] seen {seen}  HELD-OUT {heldout}")

    rec = {name: dict(seen_j=[], held_j=[], cross1=[], cross2=[]) for name, _ in CONDS}
    for seed in range(a.seeds):
        print(f"\n[bias] seed {seed}: collecting shared data ...")
        train_eps = collect_episodes(seen, n_episodes=a.episodes, seed=seed, epsilon=0.2)
        test_seen = collect_episodes(seen, n_episodes=a.episodes // 3, seed=1000 + seed, epsilon=0.2)
        test_held = collect_episodes(heldout, n_episodes=a.episodes // 3, seed=2000 + seed, epsilon=0.2)
        for name, kw in CONDS:
            m = train_comp(train_eps, steps=a.steps, seed=seed, **kw)
            r = probe(m, test_seen, test_held, seed=seed)
            rec[name]["seen_j"].append(r["seen_first"]["joint"])
            rec[name]["held_j"].append(r["heldout_first"]["joint"])
            rec[name]["cross1"].append(r["f1_cross_heldout"])
            rec[name]["cross2"].append(r["f2_cross_heldout"])
            print(f"  seed {seed} [{name:<13}] cross {r['f1_cross_heldout']}/{r['f2_cross_heldout']}"
                  f"  JOINT seen {r['seen_first']['joint']} HELD-OUT {r['heldout_first']['joint']}")

    ms = lambda v: f"{np.nanmean(v):.3f}+-{np.nanstd(v):.3f}"
    print(f"\n=== inductive-bias sweep over {a.seeds} seeds (chance: joint 0.11, factor 0.33) ===")
    print(f"{'condition':<14}{'cross f1/f2 (heldout belief)':>30}{'seen JOINT':>13}{'HELD-OUT JOINT':>16}")
    for name, _ in CONDS:
        r = rec[name]
        cross = f"{np.nanmean(r['cross1']):.2f}/{np.nanmean(r['cross2']):.2f}"
        print(f"{name:<14}{cross:>30}{ms(r['seen_j']):>13}{ms(r['held_j']):>16}")
    print("\nRead: does any bias lift HELD-OUT JOINT from the baseline toward the seen ~0.94? "
          "linear=output bias, aux=representation bias.")


if __name__ == "__main__":
    main()
