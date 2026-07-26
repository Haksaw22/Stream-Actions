"""Gate v2 — sample-efficiency transfer gate.

The v1 gate measured FINAL Crafter Score after BC of a weak scripted policy, where all
inits trivially tie. Transfer (Reid et al.) shows up as better performance at LOW DATA and
faster convergence, evaluated on UNSEEN worlds. v2 therefore sweeps a data budget and
compares arms at each budget; the discriminating signal is the LOW-budget end.

For each (arm, seed, budget): train on the first `budget` episodes of the pool, eval on
held-out worlds (a disjoint Crafter seed). One row per (arm, seed, budget).
"""
from __future__ import annotations

import os
from typing import List

from .config import CrafterConfig, DataConfig, DTConfig, TrainConfig, apply_capacity
from .experiment import ARMS
from .utils import CSVLogger, ensure_dir


def run_efficiency_gate(
    capacity: str = "distilgpt2",
    seeds: List[int] = (0, 1),
    budgets: List[int] = (10, 25, 50, 100, 200),
    iters: int = 3000,
    lr: float = 3e-4,                 # gentler than v1's 6e-4 (kinder to LLM-init)
    data_dir: str = "data/crafter",
    eval_seed: int = 123,            # held-out worlds (disjoint from collection seed 0)
    eval_episodes: int = 30,
    out_csv: str = "logs/gate2_results.csv",
    arms: List[dict] = None,
) -> str:
    from .train import train
    from .evaluate import load_and_evaluate

    arms = arms or ARMS
    ensure_dir(os.path.dirname(out_csv))
    logger = CSVLogger(out_csv)

    for budget in budgets:
        for arm in arms:
            for seed in seeds:
                tag = f"{arm['name']}_b{budget}_s{seed}"
                ckpt_dir = os.path.join("checkpoints/gate2", tag)
                mcfg = DTConfig(init=arm["init"], freeze_state_embed=arm["freeze"])
                apply_capacity(mcfg, capacity)
                dcfg = DataConfig(data_dir=data_dir, max_episodes=budget,
                                  scramble_state=arm["scramble"], scramble_seed=seed)
                tcfg = TrainConfig(max_iters=iters, lr=lr, seed=seed, eval_seed=eval_seed,
                                   eval_episodes=eval_episodes, skip_eval=True,  # one final eval only
                                   ckpt_dir=ckpt_dir, log_path=os.path.join("logs/gate2", f"{tag}.csv"))
                print(f"\n=== {tag} (capacity={capacity}, lr={lr}) ===")
                train(dcfg, mcfg, tcfg, CrafterConfig())
                m = load_and_evaluate(os.path.join(ckpt_dir, "last.pt"),
                                      CrafterConfig(seed=eval_seed),
                                      TrainConfig(eval_seed=eval_seed), num_episodes=eval_episodes)
                logger.log(dict(arm=arm["name"], seed=seed, budget=budget, capacity=capacity,
                                iters=iters, lr=lr,
                                **{k: v for k, v in m.items() if not isinstance(v, dict)}))
                print(f"  -> budget={budget} crafter_score={m['crafter_score']:.3f} len={m['mean_length']:.0f}")

    print(f"\n[gate2] results -> {out_csv}")
    return out_csv
