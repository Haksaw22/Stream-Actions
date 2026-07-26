#!/usr/bin/env python
"""Throwaway runner: matched-capacity entangled control for HANDOVER item 11.

single GRU with hidden=192 (~2x recurrent capacity, matching the 2-slot modes) on the same
CompGrid data/protocol as proto/run_disentangle.py. Expected (HANDOVER item 11): held-out
JOINT ~0.280 (vs hard_slots 0.873) -> the slot gain is STRUCTURE, not capacity.

Does NOT modify repo source; imports proto.disentangle / proto.compgrid / proto.comp_probe.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import ALL_COMBOS, DEFAULT_HELDOUT, collect_episodes  # noqa: E402
from proto.comp_probe import probe  # noqa: E402
from proto.disentangle import train_factored  # noqa: E402


def main():
    episodes, steps, seeds, hidden = 800, 4000, 3, 192
    heldout = DEFAULT_HELDOUT
    seen = [c for c in ALL_COMBOS if c not in heldout]
    print(f"[matched192] seen {seen}  HELD-OUT {heldout}")

    rec = dict(seen=[], held=[], cross1=[], cross2=[])
    for seed in range(seeds):
        print(f"\n[matched192] seed {seed}: collecting shared data ...")
        train_eps = collect_episodes(seen, n_episodes=episodes, seed=seed, epsilon=0.2)
        test_seen = collect_episodes(seen, n_episodes=episodes // 3, seed=1000 + seed, epsilon=0.2)
        test_held = collect_episodes(heldout, n_episodes=episodes // 3, seed=2000 + seed, epsilon=0.2)
        m = train_factored(train_eps, mode="single", steps=steps, seed=seed, hidden=hidden)
        r = probe(m, test_seen, test_held, seed=seed)
        rec["seen"].append(r["seen_first"]["joint"])
        rec["held"].append(r["heldout_first"]["joint"])
        rec["cross1"].append(r["f1_cross_heldout"])
        rec["cross2"].append(r["f2_cross_heldout"])
        print(f"  seed {seed} [single h={hidden}] cross {r['f1_cross_heldout']}/{r['f2_cross_heldout']}"
              f"  JOINT seen {r['seen_first']['joint']} HELD-OUT {r['heldout_first']['joint']}")

    ms = lambda v: f"{np.nanmean(v):.3f}+-{np.nanstd(v):.3f}"
    print(f"\n=== matched-capacity control (single GRU h={hidden}) over {seeds} seeds "
          f"(chance: joint 0.11) ===")
    cross = f"{np.nanmean(rec['cross1']):.2f}/{np.nanmean(rec['cross2']):.2f}"
    print(f"{'single_h192':<15}{cross:>24}{ms(rec['seen']):>13}{ms(rec['held']):>16}")


if __name__ == "__main__":
    main()
