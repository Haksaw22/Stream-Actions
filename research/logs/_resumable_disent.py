#!/usr/bin/env python
"""Resumable disentangle-ladder reproduction (HANDOVER items 11+12).

Identical protocol to proto/run_disentangle.py (episodes 800, steps 4000, seeds 0..2; same
data seeds: train=seed, test_seen=1000+seed, test_held=2000+seed; epsilon=0.2), but each
(mode, seed, hidden) combo writes its own JSON result file so a killed run resumes cheaply.

Usage: python -u logs/_resumable_disent.py mode:seed[:hidden] [mode:seed[:hidden] ...]
Results: logs/disent_results/<mode>_s<seed>_h<hidden>.json
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import ALL_COMBOS, DEFAULT_HELDOUT, collect_episodes  # noqa: E402
from proto.comp_probe import probe  # noqa: E402
from proto.disentangle import train_factored  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disent_results")
EPISODES, STEPS = 800, 4000


def run_combo(mode: str, seed: int, hidden: int) -> dict:
    heldout = DEFAULT_HELDOUT
    seen = [c for c in ALL_COMBOS if c not in heldout]
    t0 = time.time()
    print(f"[resume] {mode} seed {seed} hidden {hidden}: collecting data ...", flush=True)
    train_eps = collect_episodes(seen, n_episodes=EPISODES, seed=seed, epsilon=0.2)
    test_seen = collect_episodes(seen, n_episodes=EPISODES // 3, seed=1000 + seed, epsilon=0.2)
    test_held = collect_episodes(heldout, n_episodes=EPISODES // 3, seed=2000 + seed, epsilon=0.2)
    m = train_factored(train_eps, mode=mode, steps=STEPS, seed=seed, hidden=hidden)
    r = probe(m, test_seen, test_held, seed=seed)
    res = dict(
        mode=mode, seed=seed, hidden=hidden,
        seen_joint=r["seen_first"]["joint"], held_joint=r["heldout_first"]["joint"],
        cross1=r["f1_cross_heldout"], cross2=r["f2_cross_heldout"],
        wall_s=round(time.time() - t0, 1),
    )
    print(f"[resume] DONE {mode} seed {seed} h{hidden}: cross {res['cross1']}/{res['cross2']}"
          f" JOINT seen {res['seen_joint']} HELD-OUT {res['held_joint']}"
          f" ({res['wall_s']}s)", flush=True)
    return res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for spec in sys.argv[1:]:
        parts = spec.split(":")
        mode, seed = parts[0], int(parts[1])
        hidden = int(parts[2]) if len(parts) > 2 else 96
        path = os.path.join(OUT_DIR, f"{mode}_s{seed}_h{hidden}.json")
        if os.path.exists(path):
            print(f"[resume] SKIP (done): {path}", flush=True)
            continue
        res = run_combo(mode, seed, hidden)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, path)
    print("[resume] ALL COMBOS IN ARGLIST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
