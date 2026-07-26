"""Multi-seed, multi-arm sweep driver for the falsifying experiment.

Trains each arm over N seeds with a SHARED frozen eval protocol (same eval seed,
episodes, target-return resolution) and writes one CSV row per (arm, seed) with
the final metrics — raw rows suitable for rliable IQM + bootstrap CIs.

The arms are exactly the comparison the experiment needs:
  scratch        from-scratch baseline (matched capacity)
  gpt2           GPT-2 transformer-block init (the transfer bet)
  matched_stats  FPT control: GPT-2 per-tensor mean/std, no structure
  scramble       gpt2 init + frozen state-embed + scrambled inputs (semantics control)

Usage:
  python -m vlm.experiment --capacity gpt2 --seeds 0 1 2 --iters 20000 \
      --data-dir data/crafter --eval-episodes 100
"""
from __future__ import annotations

import argparse
import dataclasses
import os
from typing import Dict, List

from .config import CrafterConfig, DataConfig, DTConfig, TrainConfig, apply_capacity
from .utils import CSVLogger, ensure_dir

ARMS = [
    dict(name="scratch", init="scratch", scramble=False, freeze=False),
    dict(name="gpt2", init="gpt2", scramble=False, freeze=False),
    dict(name="matched_stats", init="matched_stats", scramble=False, freeze=False),
    dict(name="scramble", init="gpt2", scramble=True, freeze=True),
]


def run_sweep(
    capacity: str = "gpt2",
    seeds: List[int] = (0, 1, 2),
    iters: int = 20000,
    data_dir: str = "data/crafter",
    eval_seed: int = 123,
    eval_episodes: int = 100,
    out_csv: str = "logs/sweep_results.csv",
    arms: List[Dict] = None,
) -> str:
    from .train import train
    from .evaluate import load_and_evaluate

    arms = arms or ARMS
    ensure_dir(os.path.dirname(out_csv))
    logger = CSVLogger(out_csv)

    for arm in arms:
        for seed in seeds:
            tag = f"{arm['name']}_s{seed}"
            ckpt_dir = os.path.join("checkpoints", tag)
            mcfg = DTConfig(init=arm["init"], freeze_state_embed=arm["freeze"])
            apply_capacity(mcfg, capacity)
            dcfg = DataConfig(data_dir=data_dir, scramble_state=arm["scramble"],
                              scramble_seed=seed)
            tcfg = TrainConfig(max_iters=iters, seed=seed, eval_seed=eval_seed,
                               ckpt_dir=ckpt_dir, log_path=os.path.join("logs", f"{tag}.csv"))
            print(f"\n=== arm={arm['name']} seed={seed} (capacity={capacity}) ===")
            train(dcfg, mcfg, tcfg, CrafterConfig())

            # shared frozen final eval on the best checkpoint
            best = os.path.join(ckpt_dir, "best.pt")
            ckpt = best if os.path.exists(best) else os.path.join(ckpt_dir, "last.pt")
            m = load_and_evaluate(ckpt, CrafterConfig(seed=eval_seed),
                                  TrainConfig(eval_seed=eval_seed), num_episodes=eval_episodes)
            logger.log(dict(arm=arm["name"], seed=seed, capacity=capacity, iters=iters,
                            **{k: v for k, v in m.items() if not isinstance(v, dict)}))
            print(f"  -> crafter_score={m['crafter_score']:.3f} len={m['mean_length']:.0f}")

    print(f"\n[sweep] results -> {out_csv}")
    return out_csv


def main():
    p = argparse.ArgumentParser(description="VLM falsifying-experiment sweep")
    p.add_argument("--capacity", choices=["dev", "distilgpt2", "gpt2"], default="gpt2")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--data-dir", default="data/crafter")
    p.add_argument("--eval-seed", type=int, default=123)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--out", default="logs/sweep_results.csv")
    p.add_argument("--arms", nargs="+", default=None,
                   help="subset of arm names: scratch gpt2 matched_stats scramble")
    a = p.parse_args()
    arms = ARMS if not a.arms else [x for x in ARMS if x["name"] in set(a.arms)]
    run_sweep(a.capacity, a.seeds, a.iters, a.data_dir, a.eval_seed,
              a.eval_episodes, a.out, arms)


if __name__ == "__main__":
    main()
