#!/usr/bin/env python
"""Does DISENTANGLED INFERENCE recover compositional behavior on CompGrid?

Ladder of inference architectures (proto/disentangle.py) vs the entangled baseline, shared data:
  single | split_readout | soft_slots | hard_slots
Headline = held-out first-target JOINT accuracy (zero-shot composition; chance 0.11, seen ~0.94).
The first rung that lifts held-out joint toward seen is the minimal inductive bias composition needs.

  python proto/run_disentangle.py --episodes 800 --steps 4000 --seeds 3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import ALL_COMBOS, DEFAULT_HELDOUT, collect_episodes  # noqa: E402
from proto.comp_probe import probe  # noqa: E402
from proto.disentangle import train_factored  # noqa: E402

MODES = ["single", "split_readout", "soft_slots", "hard_slots"]


def main():
    p = argparse.ArgumentParser(description="disentangled-inference sweep on CompGrid")
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--modes", type=str, default=",".join(MODES),
                   help="comma-separated subset of: single,split_readout,soft_slots,hard_slots,"
                        "slots_joint,slots_compete")
    a = p.parse_args()
    modes = [m for m in a.modes.split(",") if m]

    heldout = DEFAULT_HELDOUT
    seen = [c for c in ALL_COMBOS if c not in heldout]
    print(f"[disent] seen {seen}  HELD-OUT {heldout}")

    rec = {m: dict(seen=[], held=[], cross1=[], cross2=[]) for m in modes}
    for seed in range(a.seeds):
        print(f"\n[disent] seed {seed}: collecting shared data ...")
        train_eps = collect_episodes(seen, n_episodes=a.episodes, seed=seed, epsilon=0.2)
        test_seen = collect_episodes(seen, n_episodes=a.episodes // 3, seed=1000 + seed, epsilon=0.2)
        test_held = collect_episodes(heldout, n_episodes=a.episodes // 3, seed=2000 + seed, epsilon=0.2)
        for mode in modes:
            m = train_factored(train_eps, mode=mode, steps=a.steps, seed=seed)
            r = probe(m, test_seen, test_held, seed=seed)
            rec[mode]["seen"].append(r["seen_first"]["joint"])
            rec[mode]["held"].append(r["heldout_first"]["joint"])
            rec[mode]["cross1"].append(r["f1_cross_heldout"])
            rec[mode]["cross2"].append(r["f2_cross_heldout"])
            print(f"  seed {seed} [{mode:<13}] cross {r['f1_cross_heldout']}/{r['f2_cross_heldout']}"
                  f"  JOINT seen {r['seen_first']['joint']} HELD-OUT {r['heldout_first']['joint']}")

    ms = lambda v: f"{np.nanmean(v):.3f}+-{np.nanstd(v):.3f}"
    print(f"\n=== disentangled-inference sweep over {a.seeds} seeds (chance: joint 0.11) ===")
    print(f"{'mode':<15}{'cross f1/f2 (heldout)':>24}{'seen JOINT':>13}{'HELD-OUT JOINT':>16}")
    for mode in modes:
        r = rec[mode]
        cross = f"{np.nanmean(r['cross1']):.2f}/{np.nanmean(r['cross2']):.2f}"
        print(f"{mode:<15}{cross:>24}{ms(r['seen']):>13}{ms(r['held']):>16}")
    base = np.nanmean(rec["single"]["held"]) if "single" in rec else float("nan")
    best = max(modes, key=lambda m: np.nanmean(rec[m]["held"]))
    print(f"\nbaseline held-out {base:.3f}; best = {best} ({np.nanmean(rec[best]['held']):.3f}). "
          "The first rung above baseline is the minimal inductive bias composition needs.")


if __name__ == "__main__":
    main()
