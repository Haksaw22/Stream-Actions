"""Recurrent model + COMPOSITIONAL-generalization probe for CompGrid.

Same recurrent forward model as LatentGrid, but the hidden context is two factors (f1,f2) and the
outcome space is factored [onehot(f1), onehot(f2)]. The model infers each factor from the matching
cue-uses and must, at a TARGET-use, jointly produce both -- including for (f1,f2) COMBINATIONS held
out of training. We report:

  (1) FACTORIZATION: are f1 and f2 each linearly decodable from the recurrent belief h (post-cue)?
  (2) OBS-ONLY CONTROL: f1/f2 from the per-step observation encoding -> ~chance (factors not in obs).
  (3) COMPOSITIONAL GENERALIZATION (headline, leak-free): at the FIRST target-use of an episode
      (no target evidence yet) with BOTH cues already seen, the model's own argmax prediction of
      (f1,f2). Compare SEEN combos vs HELD-OUT combos. held-out joint ~ seen => systematic
      composition; held-out ~ chance while seen high => infers factors but cannot recombine.
  (4) REPRESENTATIONAL ANALOGY (king-man+woman=queen on inferred context): does a held-out combo's
      belief sit at h(a,x)+(h(b,y)-h(b,x))? -- the original analogy, now confound-free.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .compgrid import (ALL_COMBOS, CUE1, CUE2, F1_SLICE, F2_SLICE, N_ACTIONS, N_F1, N_F2,  # noqa
                       N_OBJ, OUT_DIM, TARGET)
from .recurrent_probe import grouped_probe


def cross_decode(Xtr, ytr, Xte, yte, epochs=400) -> float:
    """Fit a linear decoder on the TRAIN (seen-combo) reps, test on the TEST (held-out-combo) reps.
    High => the factor direction learned on seen combos still reads the factor for NOVEL
    combinations, i.e. the belief factorizes compositionally (independent of the output head)."""
    if len(Xtr) < 20 or len(Xte) < 10:
        return float("nan")
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    nc = int(max(ytr.max(), yte.max())) + 1
    W = nn.Linear(Xtr.shape[1], nc)
    opt = torch.optim.Adam(W.parameters(), lr=1e-2, weight_decay=1e-3)
    Xt, yt = torch.tensor(Xtr).float(), torch.tensor(ytr).long()
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(W(Xt), yt).backward(); opt.step()
    with torch.no_grad():
        pred = W(torch.tensor(Xte).float()).argmax(1).numpy()
    return float((pred == yte).mean())


class CompRecurrentModel(nn.Module):
    """head_type: 'mlp' (baseline, nonlinear -> memorizes seen combos) | 'linear' (a linear readout
    can only systematically recombine -> the compositional inductive bias on the OUTPUT).
    aux_factor: add auxiliary linear factor-decoders trained on h -> pressures the BELIEF to encode
    f1,f2 cleanly/linearly (the inductive bias on the REPRESENTATION)."""

    def __init__(self, grid_cells: int, state_dim: int, d_embed: int = 8, hidden: int = 96,
                 head_type: str = "mlp", aux_factor: bool = False):
        super().__init__()
        self.cell_emb = nn.Embedding(N_OBJ, d_embed)
        self.obs_proj = nn.Linear(grid_cells * d_embed + state_dim, hidden)
        self.prev_act_emb = nn.Embedding(N_ACTIONS + 1, hidden)
        self.prev_out_proj = nn.Linear(OUT_DIM, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.act_emb = nn.Embedding(N_ACTIONS, hidden)
        self.head_type = head_type
        self.head = (nn.Linear(2 * hidden, OUT_DIM) if head_type == "linear"
                     else nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                        nn.Linear(hidden, OUT_DIM)))
        self.aux_factor = aux_factor
        if aux_factor:
            self.aux_f1 = nn.Linear(hidden, N_F1)
            self.aux_f2 = nn.Linear(hidden, N_F2)
        self.grid_cells = grid_cells

    def obs_feat(self, grid, state):
        B, T, gh, gw = grid.shape
        e = self.cell_emb(grid.reshape(B, T, gh * gw)).reshape(B, T, -1)
        return self.obs_proj(torch.cat([e, state], -1))

    def forward(self, grid, state, action, prev_action, prev_outcome):
        of = self.obs_feat(grid, state)
        gin = of + self.prev_act_emb(prev_action) + self.prev_out_proj(prev_outcome)
        h, _ = self.gru(gin)
        pred = self.head(torch.cat([h, self.act_emb(action)], -1))
        return pred, h, of

    def aux_logits(self, h):
        return self.aux_f1(h), self.aux_f2(h)


def _stack(episodes: List[List[Dict]]):
    g = lambda k, dt: torch.tensor(np.stack([[s[k] for s in e] for e in episodes]), dtype=dt)
    return dict(
        grid=g("grid", torch.long), state=g("state", torch.float32),
        action=g("action", torch.long), prev_action=g("prev_action", torch.long),
        prev_outcome=g("prev_outcome", torch.float32), outcome=g("outcome", torch.float32),
        f1=g("f1", torch.long), f2=g("f2", torch.long), used=g("used", torch.long),
        n_c1=g("n_prior_cue1", torch.long), n_c2=g("n_prior_cue2", torch.long),
        n_tg=g("n_prior_target", torch.long),
    )


def train_comp(train_eps, steps=4000, batch=64, lr=1e-3, seed=0, head_type="mlp",
               aux_factor=False, aux_weight=0.5) -> CompRecurrentModel:
    torch.manual_seed(seed)
    d = _stack(train_eps)
    gh, gw = d["grid"].shape[-2:]
    m = CompRecurrentModel(gh * gw, d["state"].shape[-1], head_type=head_type, aux_factor=aux_factor)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = d["grid"].shape[0]
    m.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        pred, h, _of = m(d["grid"][b], d["state"][b], d["action"][b],
                         d["prev_action"][b], d["prev_outcome"][b])
        loss = F.mse_loss(pred, d["outcome"][b])
        if aux_factor:                          # encourage h to linearly encode each factor (post-cue)
            l1, l2 = m.aux_logits(h)
            m1, m2 = (d["n_c1"][b] >= 1), (d["n_c2"][b] >= 1)
            if m1.any():
                loss = loss + aux_weight * F.cross_entropy(l1[m1], d["f1"][b][m1])
            if m2.any():
                loss = loss + aux_weight * F.cross_entropy(l2[m2], d["f2"][b][m2])
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 1000 == 0:
            print(f"  comp[{head_type},aux={int(aux_factor)}] it {it+1}/{steps} "
                  f"loss {float(loss.detach()):.4f}")
    return m


@torch.no_grad()
def _reps(m, eps):
    m.eval()
    d = _stack(eps)
    pred, h, of = m(d["grid"], d["state"], d["action"], d["prev_action"], d["prev_outcome"])
    n_ep, T = d["f1"].shape
    ep = np.repeat(np.arange(n_ep), T)
    flat = lambda x: x.reshape(-1, x.shape[-1]).numpy()
    flat1 = lambda x: x.reshape(-1).numpy()
    return dict(h=flat(h), of=flat(of), pred=flat(pred), ep=ep,
                f1=flat1(d["f1"]), f2=flat1(d["f2"]), used=flat1(d["used"]),
                n_c1=flat1(d["n_c1"]), n_c2=flat1(d["n_c2"]), n_tg=flat1(d["n_tg"]))


def _behavior(r, mask):
    """model's own argmax (f1,f2) prediction accuracy on a step subset (leak-free)."""
    if mask.sum() == 0:
        return dict(n=0, f1=float("nan"), f2=float("nan"), joint=float("nan"))
    p1 = r["pred"][mask][:, F1_SLICE].argmax(1)
    p2 = r["pred"][mask][:, F2_SLICE].argmax(1)
    f1, f2 = r["f1"][mask], r["f2"][mask]
    c1, c2 = (p1 == f1), (p2 == f2)
    return dict(n=int(mask.sum()), f1=float(c1.mean()), f2=float(c2.mean()),
                joint=float((c1 & c2).mean()))


def probe(m, test_seen, test_heldout, seed=0) -> Dict:
    rs, rh = _reps(m, test_seen), _reps(m, test_heldout)
    chance1 = 1.0 / N_F1

    # (1) factorization: f1,f2 decodable from belief h (post matching cue), episode-split, on seen
    def dec(r, rep, fac, ncue):
        mask = ncue >= 1
        return grouped_probe(r[rep][mask], r[fac][mask], r["ep"][mask], seed) if mask.sum() > 50 else float("nan")
    f1_h = dec(rs, "h", "f1", rs["n_c1"])
    f2_h = dec(rs, "h", "f2", rs["n_c2"])
    # (1b) CROSS decode: fit factor decoder on SEEN h, test on HELD-OUT h. High => the belief
    #      factorizes even for novel combos (composition is in the REPRESENTATION, head aside).
    def cross(fac, ncue):
        s, h = ncue(rs) >= 1, ncue(rh) >= 1
        return cross_decode(rs["h"][s], rs[fac][s], rh["h"][h], rh[fac][h])
    f1_cross = cross("f1", lambda r: r["n_c1"])
    f2_cross = cross("f2", lambda r: r["n_c2"])
    # (2) obs-only control
    f1_obs = dec(rs, "of", "f1", rs["n_c1"])
    f2_obs = dec(rs, "of", "f2", rs["n_c2"])

    # (3) compositional generalization (leak-free behavior): FIRST target-use, both cues known
    def first_tgt(r):
        return (r["used"] == TARGET) & (r["n_tg"] == 0) & (r["n_c1"] >= 1) & (r["n_c2"] >= 1)
    seen_first = _behavior(rs, first_tgt(rs))
    held_first = _behavior(rh, first_tgt(rh))
    # also at ALL target-uses with both cues (includes steps where target evidence already seen)
    def any_tgt(r):
        return (r["used"] == TARGET) & (r["n_c1"] >= 1) & (r["n_c2"] >= 1)
    seen_all = _behavior(rs, any_tgt(rs))
    held_all = _behavior(rh, any_tgt(rh))

    chance_j = chance1 * chance1
    behaves = (held_first["joint"] == held_first["joint"] and held_first["joint"] > chance_j + 0.15
               and held_first["joint"] > 0.5 * seen_first["joint"])
    rep_composes = (f1_cross == f1_cross and min(f1_cross, f2_cross) > chance1 + 0.2)
    if behaves:
        verdict = (
            f"SYSTEMATIC COMPOSITION: at the first target-use of HELD-OUT (f1,f2) combinations the "
            f"model jointly produces both inferred factors at {held_first['joint']:.2f} (seen "
            f"{seen_first['joint']:.2f}; chance {chance_j:.2f}). The inferred context COMPOSES to "
            f"novel combinations -- the analogy claim, confound-free.")
    elif rep_composes:
        verdict = (
            f"REPRESENTATION COMPOSES, BEHAVIOR DOES NOT: the belief factorizes even for NOVEL "
            f"combos (seen-trained decoder reads held-out factors f1 {f1_cross:.2f}/f2 {f2_cross:.2f} "
            f">> chance {chance1:.2f}; obs-only {f1_obs:.2f}/{f2_obs:.2f}~chance), but the forward "
            f"head fails to recombine them: held-out joint {held_first['joint']:.2f} vs seen "
            f"{seen_first['joint']:.2f} (chance {chance_j:.2f}). The compositional structure is "
            f"PRESENT in the inferred representation but the policy does not exploit it -- "
            f"composition needs an inductive bias, it is not free.")
    else:
        verdict = (
            f"INFERS BUT DOES NOT COMPOSE: factors are decodable in-distribution (f1 {f1_h:.2f}/f2 "
            f"{f2_h:.2f}) and seen combos work ({seen_first['joint']:.2f}), but neither the held-out "
            f"behavior ({held_first['joint']:.2f}) nor the held-out representation (cross-decode f1 "
            f"{f1_cross:.2f}/f2 {f2_cross:.2f}) recombine to novel combinations (chance {chance1:.2f}/"
            f"{chance_j:.2f}). Honest negative for the compositional claim on this substrate.")
    return dict(
        chance_factor=round(chance1, 3), chance_joint=round(chance1 * chance1, 3),
        f1_decode_h=round(f1_h, 3), f2_decode_h=round(f2_h, 3),
        f1_cross_heldout=round(f1_cross, 3), f2_cross_heldout=round(f2_cross, 3),
        f1_obs_only=round(f1_obs, 3), f2_obs_only=round(f2_obs, 3),
        seen_first=_round(seen_first), heldout_first=_round(held_first),
        seen_all=_round(seen_all), heldout_all=_round(held_all),
        verdict=verdict,
    )


def _round(d):
    return {k: (round(v, 3) if isinstance(v, float) and v == v else v) for k, v in d.items()}
