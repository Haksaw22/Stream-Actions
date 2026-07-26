#!/usr/bin/env python
"""Generalization / compositionality test for the emergence prototype (local, CPU).

Collects with exploration (epsilon) so every (action x context) combo is covered, trains the
action-token forward model, then runs:
  - the contextual-representation probe (specialization + compositionality), and
  - the ANALOGY-COMPLETION test (is the context offset a reusable, composable direction?).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.substrate_probe import analogy_completion, run_probe, train_model  # noqa: E402
from proto.usegrid import collect_transitions  # noqa: E402


def main():
    print("[gen] collecting with exploration (epsilon=0.35) ...")
    trans = collect_transitions(n_episodes=400, seed=0, epsilon=0.35)
    print(f"[gen] {len(trans)} transitions; training ...")
    m = train_model(trans, steps=5000, seed=0)

    rep = run_probe(m, trans, seed=0)
    print("\n=== contextual-representation probe ===")
    for k, v in rep.items():
        if k != "verdict":
            print(f"  {k}: {v}")
    print(f"  -> {rep['verdict']}")

    an = analogy_completion(m, trans, seed=0)
    print("\n=== analogy-completion (compositional generalization) ===")
    for k, v in an.items():
        if k != "verdict":
            print(f"  {k}: {v}")
    print(f"\nVERDICT: {an['verdict']}\n")


if __name__ == "__main__":
    main()
