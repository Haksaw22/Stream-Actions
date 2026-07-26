#!/usr/bin/env python
"""CONTROL for the emergence claim: is the analogy-completion result action-SPECIFIC, or is it a
shared front-cell context offset copied across every token by attention?

The headline emergence probe (substrate_probe.analogy_completion) reads ONLY the action token's
contextual state h_a = h[:, -1] and reports analogy_acc ~0.75 vs chance 0.33. If that reflects an
emergent *action* algebra, then tokens that carry NO action information should NOT complete the
analogy. We test exactly that by running the identical whitened analogy on three token positions:

  action token   h[:, -1]            (what the probe uses)
  state token    h[:, grid_cells]    (privileged-state token; ~action-independent)
  front cell     h[:, front_pos]     (the raw obs cell the agent faces; pure context)

and we measure each token's ACTION-DEPENDENCE: how much its representation moves when only the
action changes with context held fixed (normalized). A pure-context token should have ~0 action
dependence yet, if the analogy is a context artifact, still complete the analogy.

Verdict logic: the emergence claim (analogy is emergent action structure) stands ONLY if the
action token BEATS the context-only tokens. If a zero-action token matches or beats it, the
analogy is `rep(a,c) ~ g(a) + f(c)` -- a shared context offset, not action algebra.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.substrate_probe import (ActionContextTransformer, _tensors, _whiten_fit,  # noqa: E402
                                   train_model)
from proto.usegrid import CHEST, DOOR, ENEMY, FOOD, USE, collect_transitions  # noqa: E402


@torch.no_grad()
def all_token_h(m: ActionContextTransformer, trans):
    """Return the FULL transformer output sequence h [N, T, d] plus action/front/effect arrays.
    Mirrors ActionContextTransformer.forward but keeps every token, not just h[:, -1]."""
    m.eval()
    gt, st, stp, a = _tensors(trans)
    B, gh, gw = gt.shape
    cells = m.cell_emb(gt.reshape(B, gh * gw)) + m.pos_emb(torch.arange(m.grid_cells))
    seq = torch.cat([cells, m.state_tok(st).unsqueeze(1), m.action_emb(a).unsqueeze(1)], dim=1)
    h = m.tr(seq)                                  # [N, grid_cells+2, d]
    R = (gh - 1) // 2
    front_pos = (R - 1) * gw + R                    # flattened index of the faced cell [R-1, R]
    front = gt[:, R - 1, R].numpy()
    eff = np.array([t["effect"] for t in trans])
    return h.numpy(), a.numpy(), front, eff, front_pos, m.grid_cells


def analogy_on(H, A, front, seed=0, min_n=20):
    """The SAME whitened analogy-completion as substrate_probe.analogy_completion, but on an
    arbitrary token representation H [N, d] (not hard-wired to the action token)."""
    contexts = [FOOD, DOOR, ENEMY, CHEST]
    mu, W = _whiten_fit(H)
    Hw = (H - mu) @ W

    def mean_rep(a, c):
        mask = (A == a) & (front == c)
        return Hw[mask].mean(0) if mask.sum() >= min_n else None

    def cos(x, y):
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))

    refs = [a for a in np.unique(A) if a != USE]
    correct = base = total = 0
    for ref in refs:
        for cA in contexts:
            for cB in contexts:
                if cA == cB:
                    continue
                uA, rA, rB = mean_rep(USE, cA), mean_rep(ref, cA), mean_rep(ref, cB)
                if any(x is None for x in (uA, rA, rB)):
                    continue
                cands = {c: mean_rep(USE, c) for c in contexts if c != cA}
                cands = {c: v for c, v in cands.items() if v is not None}
                if cB not in cands:
                    continue
                target = uA + (rB - rA)
                correct += (max(cands, key=lambda c: cos(target, cands[c])) == cB)
                base += (max(cands, key=lambda c: cos(uA, cands[c])) == cB)
                total += 1
    chance = 1.0 / (len(contexts) - 1)
    return (correct / total if total else float("nan"),
            base / total if total else float("nan"), chance, total)


def action_dependence(H, A, front):
    """Normalized measure of how much the token rep moves when ONLY the action changes, with
    context held fixed. ~0 => action-independent (pure context); large => encodes the action."""
    contexts = np.unique(front)
    acts = np.unique(A)
    within = []                                     # spread across actions, per fixed context
    for c in contexts:
        means = [H[(A == a) & (front == c)].mean(0)
                 for a in acts if ((A == a) & (front == c)).sum() >= 10]
        if len(means) >= 2:
            within.append(np.stack(means).std(0).mean())
    overall = H.std(0).mean() + 1e-9
    return float(np.mean(within) / overall) if within else float("nan")


def main():
    print("[control] collecting (epsilon=0.35) + training the action-token forward model ...")
    trans = collect_transitions(n_episodes=300, seed=0, epsilon=0.35)
    m = train_model(trans, steps=2000, seed=0)
    H, A, front, eff, front_pos, grid_cells = all_token_h(m, trans)

    tokens = {
        "action  h[:,-1]": H[:, -1, :],
        "state   h[:,gc]": H[:, grid_cells, :],
        "frontc  h[:,%d]" % front_pos: H[:, front_pos, :],
    }
    print(f"\n{'token':<18}{'analogy':>9}{'baseline':>10}{'chance':>9}{'act_dep':>10}   (n)")
    rows = {}
    for name, Ht in tokens.items():
        acc, base, chance, n = analogy_on(Ht, A, front, seed=0)
        adep = action_dependence(Ht, A, front)
        rows[name] = acc
        print(f"{name:<18}{acc:>9.3f}{base:>10.3f}{chance:>9.3f}{adep:>10.3f}   ({n})")

    act = rows["action  h[:,-1]"]
    ctx = max(v for k, v in rows.items() if not k.startswith("action"))
    print()
    if act > ctx + 0.05:
        print(f"ACTION-SPECIFIC: the action token ({act:.2f}) beats the best context-only token "
              f"({ctx:.2f}) -> the analogy reflects emergent action structure.")
    else:
        print(f"CONTEXT ARTIFACT: a zero-action token ({ctx:.2f}) matches/beats the action token "
              f"({act:.2f}) -> the analogy is a shared front-cell offset rep(a,c)~g(a)+f(c) copied "
              f"by attention, NOT emergent action algebra. The emergence headline is confounded.")


if __name__ == "__main__":
    main()
