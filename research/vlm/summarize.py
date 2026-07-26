"""Summarize a sweep CSV (from vlm.experiment) into a go/no-go verdict.

Computes, per arm, the IQM (interquartile mean) of a metric across seeds with a
bootstrap 95% CI, and the key pairwise probabilities-of-improvement that decide
the falsifying question:

    transfer?              gpt2          vs scratch
    semantics or scale?    gpt2          vs matched_stats   (FPT control)
    semantics or seq-prior? gpt2         vs scramble        (LID-style control)

Dependency-light (numpy + csv). For publication use rliable; this is the gate.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from typing import Dict, List

import numpy as np


def _iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    if len(x) == 0:
        return float("nan")
    if len(x) < 4:
        return float(np.mean(x))  # too few seeds to trim; report mean
    lo, hi = int(np.floor(0.25 * len(x))), int(np.ceil(0.75 * len(x)))
    return float(np.mean(x[lo:hi]))


def _bootstrap_iqm(x: np.ndarray, B: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return float("nan"), (float("nan"), float("nan")), np.array([])
    idx = rng.integers(0, len(x), size=(B, len(x)))
    boot = np.array([_iqm(x[i]) for i in idx])
    return _iqm(x), (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))), boot


def _prob_improvement(boot_x: np.ndarray, boot_y: np.ndarray) -> float:
    if len(boot_x) == 0 or len(boot_y) == 0:
        return float("nan")
    n = min(len(boot_x), len(boot_y))
    return float(np.mean(boot_x[:n] > boot_y[:n]))


def load(csv_path: str, metric: str) -> Dict[str, List[float]]:
    by_arm = defaultdict(list)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get(metric, "") not in ("", None):
                try:
                    by_arm[row["arm"]].append(float(row[metric]))
                except (ValueError, KeyError):
                    pass
    return dict(by_arm)


def summarize(csv_path: str, metric: str = "crafter_score", seed: int = 0) -> dict:
    by_arm = load(csv_path, metric)
    if not by_arm:
        raise ValueError(f"no rows with metric {metric!r} in {csv_path!r}")

    stats, boots = {}, {}
    print(f"\n=== sweep summary: {metric} ===")
    print(f"{'arm':<16}{'n':>3}{'IQM':>10}{'95% CI':>22}")
    for arm in sorted(by_arm):
        vals = np.asarray(by_arm[arm])
        iqm, ci, boot = _bootstrap_iqm(vals, seed=seed)
        stats[arm] = dict(n=len(vals), iqm=iqm, ci=ci, mean=float(np.mean(vals)))
        boots[arm] = boot
        print(f"{arm:<16}{len(vals):>3}{iqm:>10.3f}   [{ci[0]:>7.3f}, {ci[1]:>7.3f}]")

    contrasts = [("transfer (vs scratch)", "gpt2", "scratch"),
                 ("semantics vs weight-scale (vs matched_stats)", "gpt2", "matched_stats"),
                 ("semantics vs sequence-prior (vs scramble)", "gpt2", "scramble")]
    print("\n--- contrasts: P(gpt2 > control) ---")
    probs = {}
    for label, x, y in contrasts:
        if x in boots and y in boots:
            p = _prob_improvement(boots[x], boots[y])
            probs[label] = p
            sep = "CI-separated" if stats[x]["ci"][0] > stats[y]["ci"][1] else "CI-overlap"
            print(f"  {label:<46} P={p:.2f}  ({sep})")
        else:
            print(f"  {label:<46} [missing arm]")

    verdict = _verdict(stats, probs)
    print(f"\nVERDICT: {verdict}\n")
    return dict(metric=metric, stats=stats, probs=probs, verdict=verdict)


def _verdict(stats: dict, probs: dict) -> str:
    t = probs.get("transfer (vs scratch)", float("nan"))
    s = probs.get("semantics vs weight-scale (vs matched_stats)", float("nan"))
    if "gpt2" not in stats or "scratch" not in stats:
        return "Incomplete: need at least the gpt2 and scratch arms."
    if not (t == t):  # nan
        return "Incomplete sweep."
    if t >= 0.75 and s >= 0.75:
        return ("LLM-init shows transfer AND beats the matched-statistics control -> the prior is "
                "doing more than weight-scale. PROCEED to the Minecraft path; the bet has legs.")
    if t >= 0.75:
        return ("LLM-init beats from-scratch but NOT clearly the matched-stats control -> benefit may "
                "be initialization scale, not learned structure. Re-check matched_stats before MC spend.")
    return ("No clear transfer over from-scratch even on Crafter's word-like actions -> weak signal "
            "for the core bet. Rethink before committing Minecraft compute (smaller LR sweep / more "
            "seeds first, then reconsider).")


def summarize_efficiency(csv_path: str, metric: str = "crafter_score", seed: int = 0) -> dict:
    """Gate v2: score-vs-budget per arm; transfer shows as gpt2 dominating at LOW budget."""
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((r["arm"], int(r["budget"]), float(r[metric])))
            except (ValueError, KeyError):
                pass
    if not rows:
        raise ValueError(f"no rows with arm/budget/{metric} in {csv_path!r}")
    arms = sorted({a for a, _, _ in rows})
    budgets = sorted({b for _, b, _ in rows})
    cell = {(a, b): _iqm(np.array([v for aa, bb, v in rows if aa == a and bb == b]))
            for a in arms for b in budgets}

    print(f"\n=== efficiency gate: {metric} IQM by (arm x budget) ===")
    print("budget".ljust(10) + "".join(f"{a:>15}" for a in arms))
    for b in budgets:
        print(str(b).ljust(10) + "".join(f"{cell.get((a, b), float('nan')):>15.3f}" for a in arms))

    boots = {(a, b): _bootstrap_iqm(np.array([v for aa, bb, v in rows if aa == a and bb == b]),
                                    seed=seed)[2] for a in arms for b in budgets}
    low = budgets[0]
    print(f"\n--- low-budget (={low}) contrasts: P(gpt2 > control) ---")
    probs = {}
    for ctrl in ("scratch", "matched_stats", "scramble"):
        if ("gpt2", low) in boots and (ctrl, low) in boots:
            p = _prob_improvement(boots[("gpt2", low)], boots[(ctrl, low)])
            probs[ctrl] = p
            print(f"  vs {ctrl:<16} P={p:.2f}")
    # does gpt2 dominate scratch across budgets?
    dom = [b for b in budgets if cell.get(("gpt2", b), -1) > cell.get(("scratch", b), 1e9)]
    verdict = (f"LLM-init beats from-scratch at {len(dom)}/{len(budgets)} budgets"
               + (f" (incl. low budget {low}: P={probs.get('scratch', float('nan')):.2f}). "
                  "Sample-efficiency transfer signal PRESENT — worth the Minecraft path."
                  if probs.get("scratch", 0) >= 0.6 else
                  ". No low-data sample-efficiency advantage for LLM-init even with the right metric "
                  "-> the transfer bet is weak on this proxy; pivot to the emergence/geometry angle "
                  "or try a stronger demonstrator before more compute."))
    print(f"\nVERDICT: {verdict}\n")
    return dict(cell={f"{a}@{b}": cell[(a, b)] for a in arms for b in budgets},
                low_budget_probs=probs, verdict=verdict)


def main():
    p = argparse.ArgumentParser(description="summarize a sweep CSV into a verdict")
    p.add_argument("--csv", default="logs/sweep_results.csv")
    p.add_argument("--metric", default="crafter_score")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--efficiency", action="store_true", help="gate v2 (score-vs-budget)")
    a = p.parse_args()
    (summarize_efficiency if a.efficiency else summarize)(a.csv, a.metric, a.seed)


if __name__ == "__main__":
    main()
