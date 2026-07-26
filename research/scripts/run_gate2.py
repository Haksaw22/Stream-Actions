#!/usr/bin/env python
"""One-command sample-efficiency transfer gate (v2).

Measures what transfer actually changes: low-data sample-efficiency + generalization to
held-out worlds, across {scratch, gpt2, matched_stats, scramble} at several data budgets.

  python scripts/run_gate2.py --budgets 10 25 50 100 200 --seeds 0 1 --iters 3000
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm.config import CrafterConfig, DataConfig  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Crafter sample-efficiency gate (v2)")
    p.add_argument("--data-dir", default="data/crafter_strong", help="final (filtered) data the gate trains on")
    p.add_argument("--pool-dir", default="data/crafter_pool", help="where the raw pool is collected")
    p.add_argument("--pool-episodes", type=int, default=800, help="raw pool size to collect if empty")
    p.add_argument("--filter-top", type=float, default=0.3, help="keep top-frac episodes by return (1.0=off)")
    p.add_argument("--policy", choices=["random", "heuristic", "scripted"], default="scripted")
    p.add_argument("--capacity", choices=["dev", "distilgpt2", "gpt2"], default="distilgpt2")
    p.add_argument("--budgets", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--out", default="logs/gate2_results.csv")
    a = p.parse_args()

    if not glob.glob(os.path.join(a.data_dir, "ep_*.npz")):
        from vlm.collect import collect, filter_top
        if a.filter_top < 1.0:
            if not glob.glob(os.path.join(a.pool_dir, "ep_*.npz")):
                print(f"[gate2] collecting pool of {a.pool_episodes} ({a.policy}, no images) -> {a.pool_dir}")
                collect(DataConfig(data_dir=a.pool_dir, num_episodes=a.pool_episodes,
                                   policy=a.policy, save_images=False), CrafterConfig(seed=0))
            print(f"[gate2] filtering top {a.filter_top:.0%} by return -> {a.data_dir}")
            filter_top(a.pool_dir, a.data_dir, a.filter_top)
        else:
            collect(DataConfig(data_dir=a.data_dir, num_episodes=a.pool_episodes,
                               policy=a.policy, save_images=False), CrafterConfig(seed=0))

    from vlm.gate2 import run_efficiency_gate
    run_efficiency_gate(capacity=a.capacity, seeds=a.seeds, budgets=a.budgets, iters=a.iters,
                        lr=a.lr, data_dir=a.data_dir, eval_episodes=a.eval_episodes, out_csv=a.out)

    from vlm.summarize import summarize_efficiency
    summarize_efficiency(a.out)


if __name__ == "__main__":
    main()
