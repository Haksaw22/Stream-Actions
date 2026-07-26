#!/usr/bin/env python
"""One-command Crafter TRANSFER GATE — the cheap go/no-go before any Minecraft spend.

Runs the full falsifying comparison on the Step-1 harness and prints a verdict:
  collect (scripted) -> geometry probe -> 4-arm matched-capacity sweep
  {scratch, gpt2, matched_stats, scramble} x N seeds -> IQM/CI summary.

Requires (on a single GPU cloud box): `pip install -e ".[env,gpt2]"`  (crafter + transformers).
This does NOT need an A100 — it is the tier-0 gate.

  python scripts/run_gate.py --seeds 0 1 2 --iters 20000 --episodes 500
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm.config import CrafterConfig, DataConfig, ProbeConfig  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Crafter transfer gate (tier-0 go/no-go)")
    p.add_argument("--data-dir", default="data/crafter")
    p.add_argument("--episodes", type=int, default=500, help="episodes to collect if data dir empty")
    p.add_argument("--policy", choices=["random", "heuristic", "scripted"], default="scripted")
    p.add_argument("--capacity", choices=["dev", "distilgpt2", "gpt2"], default="gpt2",
                   help="matched capacity for ALL arms (gpt2 => 124M; dev for a quick dry run)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--out", default="logs/gate_results.csv")
    p.add_argument("--metric", default="crafter_score")
    p.add_argument("--skip-collect", action="store_true")
    p.add_argument("--skip-probe", action="store_true")
    a = p.parse_args()

    # 1. collect (state-conditioned) if needed
    have = glob.glob(os.path.join(a.data_dir, "ep_*.npz"))
    if not have and not a.skip_collect:
        from vlm.collect import collect
        print(f"[gate] collecting {a.episodes} episodes ({a.policy}) -> {a.data_dir}")
        collect(DataConfig(data_dir=a.data_dir, num_episodes=a.episodes, policy=a.policy),
                CrafterConfig())
    else:
        print(f"[gate] using existing {len(have)} shards in {a.data_dir}")

    # 2. geometry probe (Architecture-B precondition; informational here)
    if not a.skip_probe:
        from vlm.probe import run_probe
        run_probe(ProbeConfig(data_dir=a.data_dir, out_path="logs/gate_probe.json"))

    # 3. the 4-arm matched-capacity sweep
    from vlm.experiment import run_sweep
    run_sweep(capacity=a.capacity, seeds=a.seeds, iters=a.iters, data_dir=a.data_dir,
              eval_episodes=a.eval_episodes, out_csv=a.out)

    # 4. verdict
    from vlm.summarize import summarize
    summarize(a.out, a.metric)


if __name__ == "__main__":
    main()
