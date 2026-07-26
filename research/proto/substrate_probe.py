"""Contextual-representation probe: is the thin `use` primitive's meaning emergent in its
CONTEXTUAL hidden state (the right layer), the way 'bank' specializes by sentence?

Model (ActionContextTransformer): the chosen action is a TOKEN that attends over the obs
(grid-cell tokens + state token), and we read the action token's output h_a. It is trained
as a forward model -- predict the state-delta the (action, context) produces -- so `use` MUST
specialize by context to predict the right effect. Then we probe h_a:

  (1) SPECIALIZATION (A): is the use-effect (eat/open/attack/loot) linearly decodable from h_a
      for `use` transitions? (chance = majority class). >> chance => the thin token specialized.
  (2) COMPOSITION: are BOTH action-identity AND front-cell-context linearly decodable from h_a?
      (both present as directions => action (x) context structure, not a fused blob).
  (3) ANALOGY (your 'man+sovereign~=king'): is the CONTEXT offset consistent across actions?
      i.e. h_a(use|ctx1)-h_a(use|ctx2) ~ h_a(forward|ctx1)-h_a(forward|ctx2) (a reusable
      'context direction'), measured by cosine similarity.

The thin token itself (action_emb row) stays context-free (the basis works); meaning lives in
h_a (after attention) -- exactly the A/B unification.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .usegrid import EFFECTS, N_ACTIONS, N_OBJ, USE


class ActionContextTransformer(nn.Module):
    def __init__(self, grid_cells: int, state_dim: int, d: int = 96, layers: int = 2, heads: int = 4):
        super().__init__()
        self.cell_emb = nn.Embedding(N_OBJ, d)
        self.pos_emb = nn.Embedding(grid_cells, d)
        self.state_tok = nn.Linear(state_dim, d)
        self.action_emb = nn.Embedding(N_ACTIONS, d)      # the THIN primitive basis (context-free)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, state_dim)               # predict state-delta (the outcome)
        self.grid_cells = grid_cells

    def forward(self, grid, state, action):
        B, gh, gw = grid.shape
        cells = self.cell_emb(grid.reshape(B, gh * gw)) + self.pos_emb(
            torch.arange(self.grid_cells, device=grid.device))
        seq = torch.cat([cells, self.state_tok(state).unsqueeze(1),
                         self.action_emb(action).unsqueeze(1)], dim=1)
        h = self.tr(seq)
        h_a = h[:, -1, :]                                 # the action token's contextual state
        return h_a, self.head(h_a)


def _tensors(trans):
    gt = torch.from_numpy(np.stack([t["grid_t"] for t in trans])).long()
    st = torch.from_numpy(np.stack([t["state_t"] for t in trans])).float()
    stp = torch.from_numpy(np.stack([t["state_tp1"] for t in trans])).float()
    a = torch.tensor([t["action"] for t in trans]).long()
    return gt, st, stp, a


def train_model(trans: List[Dict], steps=4000, batch=256, lr=1e-3, seed=0) -> ActionContextTransformer:
    torch.manual_seed(seed)
    gt, st, stp, a = _tensors(trans)
    m = ActionContextTransformer(gt.shape[1] * gt.shape[2], st.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = len(trans)
    m.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        _h, pred = m(gt[b], st[b], a[b])
        loss = F.mse_loss(pred, (stp[b] - st[b]))
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 1000 == 0:
            print(f"  model it {it+1}/{steps} dstate-mse {float(loss):.4f}")
    return m


@torch.no_grad()
def reps(m: ActionContextTransformer, trans):
    m.eval()
    gt, st, stp, a = _tensors(trans)
    h_a, _ = m(gt, st, a)
    R = (gt.shape[1] - 1) // 2
    front = gt[:, R - 1, R].numpy()           # the cell the agent faces (fixed obs position)
    return h_a.numpy(), a.numpy(), front, np.array([t["effect"] for t in trans])


def linear_probe(X, y, seed=0, epochs=400) -> float:
    """test accuracy of a linear classifier X->y (held-out 30%)."""
    rng = np.random.default_rng(seed)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    idx = rng.permutation(len(X)); cut = int(0.7 * len(X))
    tr, te = idx[:cut], idx[cut:]
    Xt = torch.tensor(X[tr]).float(); yt = torch.tensor(y[tr]).long()
    nc = int(y.max()) + 1
    W = nn.Linear(X.shape[1], nc)
    opt = torch.optim.Adam(W.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(W(Xt), yt).backward(); opt.step()
    with torch.no_grad():
        pred = W(torch.tensor(X[te]).float()).argmax(1).numpy()
    return float((pred == y[te]).mean())


def context_offset_consistency(H, A, front, seed=0):
    """Analogy: is the 'context' offset h_a(a|ctx1)-h_a(a|ctx2) consistent across actions a?"""
    ctxs = [c for c in np.unique(front) if c != 0]   # object contexts (food/door/enemy/chest)
    if len(ctxs) < 2:
        return float("nan")
    c1, c2 = ctxs[0], ctxs[1]
    sims = []
    for a in np.unique(A):
        m1 = H[(A == a) & (front == c1)]
        m2 = H[(A == a) & (front == c2)]
        if len(m1) >= 5 and len(m2) >= 5:
            sims.append(m1.mean(0) - m2.mean(0))
    if len(sims) < 2:
        return float("nan")
    sims = np.stack(sims)
    sims = sims / (np.linalg.norm(sims, axis=1, keepdims=True) + 1e-9)
    cs = [float(sims[i] @ sims[j]) for i in range(len(sims)) for j in range(i + 1, len(sims))]
    return float(np.mean(cs))


def run_probe(m, trans, seed=0) -> Dict:
    H, A, front, eff = reps(m, trans)
    use = A == USE
    # (1) specialization: effect decodable from h_a for use transitions
    spec_acc = linear_probe(H[use], eff[use], seed)
    spec_chance = float(np.bincount(eff[use]).max() / use.sum())
    # (2) composition: action + front-context both decodable
    act_acc = linear_probe(H, A, seed)
    ctx_acc = linear_probe(H, front, seed)
    act_chance = float(np.bincount(A).max() / len(A))
    ctx_chance = float(np.bincount(front).max() / len(front))
    # thin-basis control: same effect probe on the raw action EMBEDDING (no context) -> ~chance
    base = m.action_emb(torch.tensor(A[use])).detach().numpy()
    base_acc = linear_probe(base, eff[use], seed)
    # (3) analogy: context-offset consistency across actions
    off = context_offset_consistency(H, A, front, seed)
    return dict(
        n_use=int(use.sum()),
        specialization_acc=round(spec_acc, 3), specialization_chance=round(spec_chance, 3),
        thin_basis_acc=round(base_acc, 3),  # use-token embedding alone (should be ~chance)
        action_decode_acc=round(act_acc, 3), action_chance=round(act_chance, 3),
        context_decode_acc=round(ctx_acc, 3), context_chance=round(ctx_chance, 3),
        context_offset_cosine=round(off, 3),
        verdict=_verdict(spec_acc, spec_chance, base_acc, act_acc, act_chance,
                         ctx_acc, ctx_chance, off),
    )


def _verdict(spec, spec_ch, base, act, act_ch, ctx, ctx_ch, off):
    specialized = spec > spec_ch + 0.15 and base < spec_ch + 0.1
    compositional = act > act_ch + 0.2 and ctx > ctx_ch + 0.2
    analog = (off == off) and off > 0.3
    if specialized and compositional:
        return (f"EMERGENCE at the contextual layer: the thin `use` token (context-free in the basis: "
                f"{base:.2f}~chance) becomes effect-specialized in its contextual state ({spec:.2f} vs "
                f"chance {spec_ch:.2f}), and the representation is COMPOSITIONAL (action {act:.2f} AND "
                f"context {ctx:.2f} both linearly present"
                + (f"; reusable context direction, offset-cosine {off:.2f}). " if analog else "). ")
                + "Meaning = thin primitive x context, emergent in the hidden state -- the thesis holds.")
    if specialized:
        return (f"PARTIAL: `use` specializes by context ({spec:.2f} vs {spec_ch:.2f}) but the "
                f"representation isn't cleanly compositional (action {act:.2f}/ctx {ctx:.2f}).")
    return (f"NO contextual emergence: use-effect not decodable from h_a above chance "
            f"({spec:.2f} vs {spec_ch:.2f}).")


def _whiten_fit(H):
    mu = H.mean(0)
    Hc = H - mu
    cov = np.cov(Hc, rowvar=False) + 1e-3 * np.eye(H.shape[1])
    w, Q = np.linalg.eigh(cov)
    W = Q @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-8))) @ Q.T
    return mu, W


def analogy_completion(m, trans, seed=0, min_n=20) -> Dict:
    """man:king :: woman:queen for actions. Predict use@ctxB from use@ctxA + (ref@ctxB - ref@ctxA),
    where ref is a NON-use action -> tests whether the context offset is a REUSABLE direction
    (compositional), not memorized per use-context. Whitened (causal inner product) first."""
    from .usegrid import CHEST, DOOR, ENEMY, FOOD
    contexts = [FOOD, DOOR, ENEMY, CHEST]
    H, A, front, _eff = reps(m, trans)
    mu, W = _whiten_fit(H)
    Hw = (H - mu) @ W

    def mean_rep(a, c):
        mask = (A == a) & (front == c)
        return Hw[mask].mean(0) if mask.sum() >= min_n else None

    def cos(x, y):
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))

    refs = [a for a in np.unique(A) if a != USE]
    correct = base = total = 0
    tcos = []
    for ref in refs:
        for cA in contexts:
            for cB in contexts:
                if cA == cB:
                    continue
                uA, uB, rA, rB = mean_rep(USE, cA), mean_rep(USE, cB), mean_rep(ref, cA), mean_rep(ref, cB)
                if any(x is None for x in (uA, uB, rA, rB)):
                    continue
                cands = {c: mean_rep(USE, c) for c in contexts if c != cA}
                cands = {c: v for c, v in cands.items() if v is not None}
                if cB not in cands:
                    continue
                target = uA + (rB - rA)
                correct += (max(cands, key=lambda c: cos(target, cands[c])) == cB)
                base += (max(cands, key=lambda c: cos(uA, cands[c])) == cB)   # no-offset baseline
                tcos.append(cos(target, uB))
                total += 1
    chance = 1.0 / (len(contexts) - 1)
    acc = correct / total if total else float("nan")
    bacc = base / total if total else float("nan")
    v = ("REUSABLE compositional structure: the context offset from OTHER actions completes "
         f"use-analogies at {acc:.2f} (baseline-no-offset {bacc:.2f}, chance {chance:.2f}) -- the "
         "use-operator + context geometry generalizes, not memorized. Strong de-risk."
         if acc > max(bacc, chance) + 0.2 else
         f"WEAK/NO reusable offset: analogy {acc:.2f} ~ baseline {bacc:.2f}/chance {chance:.2f}; "
         "the context structure may be memorized per use-context, not a composable direction.")
    return dict(analogy_acc=round(acc, 3), baseline_no_offset=round(bacc, 3), chance=round(chance, 3),
                target_cosine=round(float(np.mean(tcos)), 3) if tcos else None,
                n_analogies=total, verdict=v)


if __name__ == "__main__":
    import json
    from .usegrid import collect_transitions
    trans = collect_transitions(n_episodes=300, seed=0)
    print(f"[probe] {len(trans)} transitions; training action-token forward model ...")
    m = train_model(trans, steps=4000, seed=0)
    rep = run_probe(m, trans, seed=0)
    print("\n=== contextual-representation probe ===")
    for k, v in rep.items():
        if k != "verdict":
            print(f"  {k}: {v}")
    print(f"\nVERDICT: {rep['verdict']}\n")
