"""Near-zero-cost action-geometry probe (no model required).

Tests the *precondition* for Architecture B / the analogy-algebra bet: do actions
carry additive ("king - man + woman") structure in raw co-occurrence statistics,
ABOVE a permutation null?

Pipeline:
  1. action x action co-occurrence within a window over collected action sequences.
  2. PPMI -> SVD -> action vectors -> optional covariance WHITENING (a practical
     stand-in for Park et al.'s causal inner product; research-findings §7 warns
     un-whitened cosine analogy is an artifact).
  3. Hand-built action analogies via 3CosAdd, scored against Linzen (2016) baselines:
        only-c   : nearest neighbour of c (offset ignored) — must FAIL for a real hit.
        no-excl  : 3CosAdd without excluding {a,b,c} — top must not collapse to a/b/c.
     A pass requires exclusion-3CosAdd rank(d)==1 AND only-c rank(d)>1 AND no-excl
     top not in {a,b,c}.
  4. SIGNIFICANCE: a permutation null shuffles each episode's action order (killing
     action dependence) and recomputes everything `n_null` times. We report mean
     reciprocal rank (MRR) as a continuous effect size and a permutation p-value.
     If the observed effect is inside the null, the verdict is INCONCLUSIVE.

CAVEAT: Crafter exposes only 17 discrete actions, so power is low and the analogy
set is tiny. This is a smoke-test of whether structure exists at all; the real
test is VPT's factored / learned latent actions at the MC stage.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Tuple

import numpy as np

from .config import ACTIONS, NUM_ACTIONS
from .utils import ensure_dir

DEFAULT_ANALOGIES: List[Tuple[str, str, str, str]] = [
    ("make_wood_pickaxe", "make_stone_pickaxe", "make_wood_sword", "make_stone_sword"),
    ("make_stone_pickaxe", "make_iron_pickaxe", "make_stone_sword", "make_iron_sword"),
    ("place_table", "make_wood_pickaxe", "place_furnace", "make_iron_pickaxe"),
    ("move_left", "move_right", "move_up", "move_down"),
]


def _load_action_seqs(data_dir: str) -> List[np.ndarray]:
    files = sorted(glob.glob(os.path.join(data_dir, "ep_*.npz")))
    if not files:
        raise FileNotFoundError(f"no ep_*.npz in {data_dir!r}; run collect first")
    return [np.load(f)["actions"].astype(np.int64) for f in files]


def cooccurrence(seqs: List[np.ndarray], window: int) -> np.ndarray:
    C = np.zeros((NUM_ACTIONS, NUM_ACTIONS), dtype=np.float64)
    for seq in seqs:
        n = len(seq)
        for i in range(n):
            lo, hi = max(0, i - window), min(n, i + window + 1)
            ai = seq[i]
            for j in range(lo, hi):
                if j != i:
                    C[ai, seq[j]] += 1.0
    return C


def ppmi(C: np.ndarray) -> np.ndarray:
    total = C.sum()
    if total <= 0:
        return np.zeros_like(C)
    Pij = C / total
    Pi = Pij.sum(axis=1, keepdims=True)
    Pj = Pij.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(Pij / (Pi * Pj))
    pmi[~np.isfinite(pmi)] = 0.0
    return np.maximum(pmi, 0.0)


def _rownorm(V: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(V, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    return V / nrm


def factorize(M: np.ndarray, dim: int, whiten: bool) -> np.ndarray:
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    d = min(dim, len(S))
    V = U[:, :d] * np.sqrt(S[:d])
    if whiten:
        Vc = V - V.mean(axis=0, keepdims=True)
        cov = np.cov(Vc, rowvar=False) + 1e-6 * np.eye(Vc.shape[1])
        w, Q = np.linalg.eigh(cov)
        W = Q @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-8))) @ Q.T
        V = Vc @ W
    return _rownorm(V)


def vectors_from_seqs(seqs, window, dim, whiten) -> np.ndarray:
    return factorize(ppmi(cooccurrence(seqs, window)), dim, whiten)


def _cos(v: np.ndarray, V: np.ndarray) -> np.ndarray:
    return V @ (v / (np.linalg.norm(v) + 1e-12))


def _rank_of(target: int, scores: np.ndarray, exclude: set) -> int:
    order = [i for i in np.argsort(-scores) if i not in exclude]
    return order.index(target) + 1


def evaluate_analogies(V: np.ndarray, analogies) -> Tuple[int, float, List[Dict]]:
    idx = {a: i for i, a in enumerate(ACTIONS)}
    recips, passes, details = [], 0, []
    for (a, b, c, d) in analogies:
        if any(x not in idx for x in (a, b, c, d)):
            continue
        ia, ib, ic, idd = idx[a], idx[b], idx[c], idx[d]
        sc = _cos(V[ib] - V[ia] + V[ic], V)
        rank_excl = _rank_of(idd, sc, {ia, ib, ic})
        top_noexcl = int(np.argmax(sc))
        rank_only_c = _rank_of(idd, _cos(V[ic], V), {ic})
        ok = (rank_excl == 1) and (rank_only_c > 1) and (top_noexcl not in {ia, ib, ic})
        passes += int(ok)
        recips.append(1.0 / rank_excl)
        details.append(dict(analogy=f"{a}:{b}::{c}:{d}",
                            pred=ACTIONS[[i for i in np.argsort(-sc) if i not in {ia, ib, ic}][0]],
                            rank_d_excl=rank_excl, rank_d_only_c=rank_only_c,
                            noexcl_top=ACTIONS[top_noexcl], passes=bool(ok)))
    mrr = float(np.mean(recips)) if recips else 0.0
    return passes, mrr, details


def run_probe(cfg) -> Dict:
    rng = np.random.default_rng(cfg.seed)
    seqs = _load_action_seqs(cfg.data_dir)

    V = vectors_from_seqs(seqs, cfg.window, cfg.embed_dim, cfg.whiten)
    passes_obs, mrr_obs, details = evaluate_analogies(V, DEFAULT_ANALOGIES)

    # nearest neighbours (sanity)
    neighbours = {}
    for a in ACTIONS:
        i = ACTIONS.index(a)
        order = np.argsort(-_cos(V[i], V))
        neighbours[a] = [ACTIONS[j] for j in order if j != i][:3]

    # permutation null: shuffle each episode's action ORDER (kills dependence)
    null_pass, null_mrr = [], []
    for _ in range(cfg.n_null):
        shuf = [s.copy() for s in seqs]
        for s in shuf:
            rng.shuffle(s)
        Vn = vectors_from_seqs(shuf, cfg.window, cfg.embed_dim, cfg.whiten)
        p, m, _ = evaluate_analogies(Vn, DEFAULT_ANALOGIES)
        null_pass.append(p)
        null_mrr.append(m)
    null_mrr = np.asarray(null_mrr)
    p_value = float((1 + np.sum(null_mrr >= mrr_obs)) / (cfg.n_null + 1))
    significant = p_value < cfg.alpha
    has_dependence = mrr_obs > float(np.median(null_mrr))

    report = dict(
        data_dir=cfg.data_dir, window=cfg.window, embed_dim=cfg.embed_dim,
        whiten=cfg.whiten, num_episodes=len(seqs),
        total_actions=int(sum(len(s) for s in seqs)),
        nearest_neighbours=neighbours, analogies=details,
        analogies_passing=passes_obs, analogies_total=len(details),
        mrr_observed=round(mrr_obs, 4),
        mrr_null_mean=round(float(null_mrr.mean()), 4),
        mrr_null_p95=round(float(np.quantile(null_mrr, 0.95)), 4),
        p_value=round(p_value, 4), significant=significant,
        verdict=_verdict(significant, has_dependence, passes_obs, len(details)),
    )
    ensure_dir(os.path.dirname(cfg.out_path))
    with open(cfg.out_path, "w") as f:
        json.dump(report, f, indent=2)
    if getattr(cfg, "make_plot", False):
        _plot(V, cfg.out_path.replace(".json", ".png"))
    _print(report)
    return report


def _verdict(significant: bool, has_dependence: bool, passes: int, total: int) -> str:
    if not has_dependence:
        return ("Observed effect is at/below the shuffle null: the data carries no usable "
                "action-order dependence (use --policy scripted or DT rollouts). PROBE INCONCLUSIVE.")
    if significant and passes >= max(1, total // 2):
        return ("Action analogy structure significantly exceeds the permutation null: the "
                "Architecture-B geometry bet is worth pursuing (confirm with the whitened "
                "post-training probe on a trained model).")
    if significant:
        return "Weak but statistically significant action structure; treat Architecture B as promising-but-unproven."
    return ("No additive action analogy structure beyond the permutation null. Architecture B is "
            "unlikely to pay off on this 17-action set; favour Architecture A (or richer "
            "factored/latent actions at the MC stage).")


def _plot(V: np.ndarray, path: str) -> None:  # pragma: no cover
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[probe] matplotlib not installed; skipping plot")
        return
    U, _, _ = np.linalg.svd(V - V.mean(0), full_matrices=False)
    xy = (V - V.mean(0)) @ U[:, :2]
    plt.figure(figsize=(7, 7))
    plt.scatter(xy[:, 0], xy[:, 1])
    for i, a in enumerate(ACTIONS):
        plt.annotate(a, (xy[i, 0], xy[i, 1]), fontsize=8)
    plt.title("Action vectors (PPMI+SVD" + ("+whiten" if True else "") + "), 2D PCA")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    print(f"[probe] plot -> {path}")


def _print(report: Dict) -> None:
    print("\n=== action geometry probe ===")
    print(f"episodes={report['num_episodes']} actions={report['total_actions']} "
          f"window={report['window']} dim={report['embed_dim']} whiten={report['whiten']}")
    for r in report["analogies"]:
        flag = "PASS" if r["passes"] else "----"
        print(f"  [{flag}] {r['analogy']}  pred={r['pred']}  "
              f"rank(excl)={r['rank_d_excl']} rank(only_c)={r['rank_d_only_c']} "
              f"noexcl_top={r['noexcl_top']}")
    print(f"passing {report['analogies_passing']}/{report['analogies_total']}  "
          f"MRR={report['mrr_observed']} (null mean {report['mrr_null_mean']}, "
          f"p95 {report['mrr_null_p95']})  p={report['p_value']}")
    print(f"VERDICT: {report['verdict']}\n")
