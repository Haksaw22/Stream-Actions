#!/usr/bin/env python
"""Compositional-generalization test (local, CPU): does the INFERRED context COMPOSE?

CompGrid has two hidden factors (f1,f2); the thin `use` primitive reveals each on its cue and
produces BOTH on a target. We hold out a set of (f1,f2) COMBINATIONS from training and ask whether
the recurrent substrate, at the first target-use of a held-out combo (zero-shot, no target evidence
yet, both cues inferred), jointly produces the right (f1,f2) -- systematic composition -- the
confound-free version of the "king-man+woman=queen" analogy claim.

  python proto/run_comp.py --episodes 800 --steps 4000 --seeds 3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import ALL_COMBOS, DEFAULT_HELDOUT, collect_episodes  # noqa: E402
from proto.comp_probe import probe, train_comp  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="CompGrid compositional-generalization test")
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seeds", type=int, default=3)
    a = p.parse_args()

    heldout = DEFAULT_HELDOUT
    seen = [c for c in ALL_COMBOS if c not in heldout]
    print(f"[comp] seen combos {seen}\n[comp] HELD-OUT combos {heldout}")

    agg = {k: [] for k in ["f1_decode_h", "f2_decode_h", "f1_cross_heldout", "f2_cross_heldout",
                           "f1_obs_only", "f2_obs_only"]}
    seen_j, held_j, seen_f, held_f = [], [], [], []   # first-target-use joint accuracies
    last = None
    for seed in range(a.seeds):
        print(f"\n[comp] seed {seed}: collecting ...")
        train_eps = collect_episodes(seen, n_episodes=a.episodes, seed=seed, epsilon=0.2)
        test_seen = collect_episodes(seen, n_episodes=a.episodes // 3, seed=1000 + seed, epsilon=0.2)
        test_held = collect_episodes(heldout, n_episodes=a.episodes // 3, seed=2000 + seed, epsilon=0.2)
        print(f"[comp] train {len(train_eps)} / test-seen {len(test_seen)} / test-heldout "
              f"{len(test_held)} eps; training ...")
        m = train_comp(train_eps, steps=a.steps, seed=seed)
        rep = probe(m, test_seen, test_held, seed=seed)
        last = rep
        for k in agg:
            agg[k].append(rep[k])
        seen_j.append(rep["seen_first"]["joint"]); held_j.append(rep["heldout_first"]["joint"])
        seen_f.append(rep["seen_first"]["f1"]); held_f.append(rep["heldout_first"]["f1"])
        print(f"  seed {seed}: decode f1/f2 {rep['f1_decode_h']}/{rep['f2_decode_h']} "
              f"(obs {rep['f1_obs_only']}/{rep['f2_obs_only']}); CROSS heldout "
              f"{rep['f1_cross_heldout']}/{rep['f2_cross_heldout']}; FIRST-target JOINT "
              f"seen={rep['seen_first']['joint']} heldout={rep['heldout_first']['joint']} "
              f"(n_held={rep['heldout_first']['n']})")

    ms = lambda v: f"{np.nanmean(v):.3f}+-{np.nanstd(v):.3f}"
    print(f"\n=== summary over {a.seeds} seeds (mean +- sd) ===")
    print(f"  chance: factor {last['chance_factor']}, joint {last['chance_joint']}")
    print(f"  belief factorizes:  f1 {ms(agg['f1_decode_h'])}   f2 {ms(agg['f2_decode_h'])}  (in-dist)")
    print(f"  CROSS seen->heldout:f1 {ms(agg['f1_cross_heldout'])}   f2 {ms(agg['f2_cross_heldout'])}"
          f"  (does the belief factorize for NOVEL combos?)")
    print(f"  obs-only control:   f1 {ms(agg['f1_obs_only'])}   f2 {ms(agg['f2_obs_only'])}")
    print(f"  FIRST-target JOINT  seen {ms(seen_j)}   HELD-OUT {ms(held_j)}   (chance {last['chance_joint']})")
    print(f"  FIRST-target f1     seen {ms(seen_f)}   HELD-OUT {ms(held_f)}   (chance {last['chance_factor']})")
    print(f"\nVERDICT (last seed): {last['verdict']}\n")


if __name__ == "__main__":
    main()
