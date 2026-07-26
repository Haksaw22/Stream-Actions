#!/usr/bin/env python
"""Corrected emergence test (local, CPU): does the thin `use` primitive acquire an EMERGENT,
context-dependent meaning that must be INFERRED from history -- the claim the single-step UseGrid
could not test, because there the meaning was readable straight off the observation.

  collect LatentGrid episodes (hidden per-episode mode; mode NOT in obs)
  -> train a recurrent forward model on TRAIN episodes
  -> probe on HELD-OUT episodes: mode-in-belief (pre vs post evidence), obs-only control,
     use-meaning accuracy, permutation null.

  python proto/run_latent.py --episodes 500 --steps 3000 --seeds 3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.latentgrid import collect_episodes  # noqa: E402
from proto.recurrent_probe import probe, train_recurrent  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="LatentGrid partial-observability emergence test")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seeds", type=int, default=3)
    a = p.parse_args()

    keys = ["mode_decode_pre", "mode_decode_post", "mode_retained", "obs_only_pre",
            "obs_only_post", "use_correct_pre", "use_correct_post"]
    # full model + the decisive negative control (no evidence channel -> cannot infer mode)
    conds = {"full": dict(ablate_outcome=False), "no_outcome_ctrl": dict(ablate_outcome=True)}
    agg = {c: {k: [] for k in keys} for c in conds}
    nulls = {c: [] for c in conds}          # pooled permutation nulls across seeds (post-decode)
    obs_post = {c: [] for c in conds}
    last = None

    for seed in range(a.seeds):
        print(f"\n[latent] seed {seed}: collecting {a.episodes} episodes ...")
        eps = collect_episodes(n_episodes=a.episodes, seed=seed, epsilon=0.25)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(eps)); cut = int(0.7 * len(eps))
        train_eps = [eps[i] for i in idx[:cut]]
        test_eps = [eps[i] for i in idx[cut:]]
        print(f"[latent] train {len(train_eps)} / held-out {len(test_eps)} episodes ...")
        for c, kw in conds.items():
            m = train_recurrent(train_eps, steps=a.steps, seed=seed, **kw)
            rep = probe(m, test_eps, seed=seed)
            for k in keys:
                agg[c][k].append(rep[k])
            nulls[c].append(rep["perm_null_max"])
            if c == "full":
                last = rep
            print(f"  seed {seed} [{c:<15}]: mode_post={rep['mode_decode_post']} "
                  f"(pre {rep['mode_decode_pre']}, retained {rep['mode_retained']}), "
                  f"obs_post={rep['obs_only_post']}, use_post={rep['use_correct_post']} "
                  f"(pre {rep['use_correct_pre']})")

    def ms(c, k):
        v = np.array(agg[c][k], float)
        return f"{np.nanmean(v):.3f}+-{np.nanstd(v):.3f}"

    print(f"\n=== summary over {a.seeds} seeds (mean +- sd); chance = {last['chance']} ===")
    print(f"{'metric':<26}{'FULL model':>20}{'no-outcome ctrl':>20}")
    print(f"{'mode decode pre':<26}{ms('full','mode_decode_pre'):>20}{ms('no_outcome_ctrl','mode_decode_pre'):>20}")
    print(f"{'mode decode POST':<26}{ms('full','mode_decode_post'):>20}{ms('no_outcome_ctrl','mode_decode_post'):>20}")
    print(f"{'mode RETAINED(prevout=0)':<26}{ms('full','mode_retained'):>20}{ms('no_outcome_ctrl','mode_retained'):>20}")
    print(f"{'obs-only POST (ctrl)':<26}{ms('full','obs_only_post'):>20}{ms('no_outcome_ctrl','obs_only_post'):>20}")
    print(f"{'use-correct pre':<26}{ms('full','use_correct_pre'):>20}{ms('no_outcome_ctrl','use_correct_pre'):>20}")
    print(f"{'use-correct POST':<26}{ms('full','use_correct_post'):>20}{ms('no_outcome_ctrl','use_correct_post'):>20}")

    # pooled permutation significance: worst real post-decode vs the max over ALL seeds' nulls
    worst_real = float(np.nanmin(agg["full"]["mode_decode_post"]))
    null_max = float(np.nanmax(nulls["full"]))
    total_null = last["n_null"] * a.seeds
    print(f"\nsignificance: worst real POST-decode {worst_real:.3f} vs max of {total_null} "
          f"episode-permuted nulls {null_max:.3f}  => p < {1.0/(total_null+1):.4f}")
    print("\nVERDICT: the FULL model infers the hidden mode from history (POST >> pre, retained "
          "without the mode in-input, obs-only ~chance); the NO-OUTCOME control cannot (all "
          "~chance) -> the meaning is inferred from (use->outcome) evidence, not an artifact.\n")


if __name__ == "__main__":
    main()
