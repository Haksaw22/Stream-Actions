#!/usr/bin/env python
"""Run the thin-primitive emergence prototype end-to-end (local, CPU, ~minutes):
collect UseGrid transitions -> train the latent-action bridge -> context-separation probe.

  python proto/run_proto.py --episodes 300 --steps 2500
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.emergence import BridgeConfig, context_separation_probe, train_bridge  # noqa: E402
from proto.usegrid import EFFECTS, USE, collect_transitions  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="UseGrid emergence prototype")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--codebook", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="logs/proto_emergence.json")
    a = p.parse_args()

    print(f"[proto] collecting {a.episodes} episodes ...")
    trans = collect_transitions(n_episodes=a.episodes, seed=a.seed)
    use = [t for t in trans if t["action"] == USE]
    import collections
    eff = collections.Counter(EFFECTS[t["effect"]] for t in use)
    print(f"[proto] {len(trans)} transitions, {len(use)} use ({dict(eff)})")

    print("[proto] training latent-action bridge ...")
    m = train_bridge(trans, BridgeConfig(codebook_size=a.codebook), steps=a.steps, seed=a.seed)

    print("[proto] context-separation probe ...")
    rep = context_separation_probe(m, trans, seed=a.seed)
    print("\n=== use-effect x latent-code ===")
    for e, v in rep["effects"].items():
        print(f"  {e:<8} n={v['n']:<4} dominant_code={v['dominant_code']:<3} purity={v['purity']}")
    print(f"\nMI={rep['mi']} (null {rep['mi_null_mean']}), normalized_MI={rep['normalized_mi']}, "
          f"p={rep['p_value']}, distinct_codes={rep['distinct_dominant_codes']}/{rep['n_effects']}")
    print(f"\nVERDICT: {rep['verdict']}\n")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)
    return rep


if __name__ == "__main__":
    main()
