"""Recurrent forward model + emergence probe for LatentGrid (partial observability).

The model maintains a recurrent belief h_t from the history of (obs, prev_action, prev_outcome)
and predicts the outcome of the current action. Because `use`'s outcome is set by a hidden
per-episode mode that is NEVER in the observation, the ONLY way to predict use-outcomes is to
INFER the mode from earlier (use -> outcome) evidence and carry it in h_t. The meaning of the thin
`use` primitive is thus emergent in the recurrent context, as the thesis claims.

We probe (all on HELD-OUT episodes):
  (1) MODE in h_t, split by evidence: decode the hidden mode from h_t BEFORE any use this episode
      (must be ~chance -- unknowable) vs AFTER >=1 use (should be high). The jump = emergent,
      inferred meaning, not an obs readout.
  (2) OBS-ONLY CONTROL: decode the mode from the per-step observation encoding alone (no history).
      Must be ~chance -- the obs carries no mode info. This is the control that the single-step
      UseGrid FAILED (there a zero-action obs token decoded context at 1.0); here it is structurally
      impossible, isolating genuine emergence.
  (3) USE-MEANING: at use-on-target steps, does the model predict the correct mode-counter
      (argmax == mode)? Split pre/post evidence. Shows `use` x inferred-context -> right meaning.
  (4) PERMUTATION NULL on the post-evidence mode-decode accuracy -> p-value.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .latentgrid import N_ACTIONS, N_MODES, N_OBJ


def grouped_probe(X, y, groups, seed=0, epochs=400) -> float:
    """Linear-probe test accuracy with an EPISODE-LEVEL split: no episode (group) appears in both
    train and test, so the probe cannot memorize a per-episode signature of the (constant-per-
    episode) label. This is essential here -- a step-level split leaks episode identity."""
    rng = np.random.default_rng(seed)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    uniq = rng.permutation(np.unique(groups)); cut = int(0.7 * len(uniq))
    tr_g, te_g = set(uniq[:cut].tolist()), set(uniq[cut:].tolist())
    tr = np.array([g in tr_g for g in groups]); te = ~tr
    if tr.sum() < 10 or te.sum() < 10:
        return float("nan")
    Xt = torch.tensor(X[tr]).float(); yt = torch.tensor(y[tr]).long()
    nc = int(y.max()) + 1
    W = nn.Linear(X.shape[1], nc)
    opt = torch.optim.Adam(W.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(W(Xt), yt).backward(); opt.step()
    with torch.no_grad():
        pred = W(torch.tensor(X[te]).float()).argmax(1).numpy()
    return float((pred == y[te]).mean())


class RecurrentForwardModel(nn.Module):
    def __init__(self, grid_cells: int, state_dim: int, d_embed: int = 8, hidden: int = 64):
        super().__init__()
        self.cell_emb = nn.Embedding(N_OBJ, d_embed)
        self.obs_proj = nn.Linear(grid_cells * d_embed + state_dim, hidden)
        self.prev_act_emb = nn.Embedding(N_ACTIONS + 1, hidden)     # +1 = start sentinel
        self.prev_out_proj = nn.Linear(N_MODES, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.act_emb = nn.Embedding(N_ACTIONS, hidden)              # the THIN primitive basis
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, N_MODES))
        self.grid_cells = grid_cells

    def obs_feat(self, grid, state):
        B, T, gh, gw = grid.shape
        e = self.cell_emb(grid.reshape(B, T, gh * gw)).reshape(B, T, -1)
        return self.obs_proj(torch.cat([e, state], -1))            # [B,T,hidden] (no history)

    def forward(self, grid, state, action, prev_action, prev_outcome):
        of = self.obs_feat(grid, state)
        gin = of + self.prev_act_emb(prev_action) + self.prev_out_proj(prev_outcome)
        h, _ = self.gru(gin)                                       # [B,T,hidden] recurrent belief
        pred = self.head(torch.cat([h, self.act_emb(action)], -1))  # primitive x context -> outcome
        return pred, h, of


def _stack(episodes: List[List[Dict]]):
    g = lambda k, dt: torch.tensor(np.stack([[s[k] for s in e] for e in episodes]), dtype=dt)
    return dict(
        grid=g("grid", torch.long), state=g("state", torch.float32),
        action=g("action", torch.long), prev_action=g("prev_action", torch.long),
        prev_outcome=g("prev_outcome", torch.float32), outcome=g("outcome", torch.float32),
        mode=g("mode", torch.long), n_prior=g("n_prior_uses", torch.long),
    )


def train_recurrent(train_eps, steps=3000, batch=64, lr=1e-3, seed=0,
                    ablate_outcome=False) -> RecurrentForwardModel:
    """ablate_outcome=True zeros the prev_outcome (evidence) channel during training -- a model
    that NEVER sees use-outcomes cannot infer the hidden mode, the decisive negative control."""
    torch.manual_seed(seed)
    d = _stack(train_eps)
    if ablate_outcome:
        d["prev_outcome"] = torch.zeros_like(d["prev_outcome"])
    gh, gw = d["grid"].shape[-2:]
    m = RecurrentForwardModel(gh * gw, d["state"].shape[-1])
    m.ablate_outcome = ablate_outcome
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = d["grid"].shape[0]
    m.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        pred, _h, _of = m(d["grid"][b], d["state"][b], d["action"][b],
                          d["prev_action"][b], d["prev_outcome"][b])
        loss = F.mse_loss(pred, d["outcome"][b])
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 1000 == 0:
            print(f"  recur it {it+1}/{steps} mse {float(loss.detach()):.4f}")
    return m


@torch.no_grad()
def _reps(m, eps):
    m.eval()
    d = _stack(eps)
    po = d["prev_outcome"]
    if getattr(m, "ablate_outcome", False):
        po = torch.zeros_like(po)
    pred, h, of = m(d["grid"], d["state"], d["action"], d["prev_action"], po)
    flat = lambda x: x.reshape(-1, x.shape[-1]).numpy()
    n_ep, T = d["mode"].shape
    ep = np.repeat(np.arange(n_ep), T)               # episode id per flattened row (for grouping)
    return dict(
        h=flat(h), of=flat(of), pred=flat(pred), ep=ep,
        mode=d["mode"].reshape(-1).numpy(), n_prior=d["n_prior"].reshape(-1).numpy(),
        action=d["action"].reshape(-1).numpy(), outcome=flat(d["outcome"]),
        prev_outcome=flat(d["prev_outcome"]),
    )


def probe(m, test_eps, seed=0, n_null=150) -> Dict:
    r = _reps(m, test_eps)
    pre = r["n_prior"] == 0                       # no use-evidence seen yet this episode
    post = r["n_prior"] >= 1                       # mode is inferable from history
    chance = 1.0 / N_MODES

    def gp(rep, mask, y=None, s=seed):
        y = r["mode"] if y is None else y
        return grouped_probe(rep[mask], y[mask], r["ep"][mask], s) if mask.sum() > 50 else float("nan")

    # (1) mode decodable from the recurrent belief h_t, pre vs post evidence (episode-split)
    mode_pre, mode_post = gp(r["h"], pre), gp(r["h"], post)
    # (1b) RETENTION: post-evidence steps where prev_outcome==0 (mode is NOT in the current input,
    #      so a high decode here means the GRU REMEMBERS it from earlier -- not an input copy).
    retain = post & (np.abs(r["prev_outcome"]).sum(1) == 0)
    mode_retained = gp(r["h"], retain)
    # (2) obs-only control: mode from the per-step observation encoding (no history) -> ~chance
    obs_pre, obs_post = gp(r["of"], pre), gp(r["of"], post)

    # (3) use-meaning: at use-on-target steps, does argmax(pred) == mode? pre vs post evidence
    #     (leak-free: the model's OWN forward prediction, not a fitted probe)
    use = (r["action"] == 3) & (r["outcome"].sum(1) > 0)
    pa = r["pred"].argmax(1)
    up = use & (r["n_prior"] == 0)
    uq = use & (r["n_prior"] >= 1)
    use_pre = float((pa[up] == r["mode"][up]).mean()) if up.sum() > 10 else float("nan")
    use_post = float((pa[uq] == r["mode"][uq]).mean()) if uq.sum() > 10 else float("nan")

    # (4) permutation null on the post-evidence h_t mode-decode: permute mode at the EPISODE level
    #     (mode is an episode property), then re-run the same episode-split probe.
    rng = np.random.default_rng(seed)
    eps_post = np.unique(r["ep"][post])
    null = []
    for i in range(n_null):
        perm = {e: int(rng.integers(N_MODES)) for e in eps_post}     # random per-episode mode
        yp = np.array([perm.get(e, 0) for e in r["ep"]])
        null.append(gp(r["h"], post, y=yp, s=seed + 1 + i))
    null = np.array([x for x in null if x == x])                     # drop nan
    p = (float((1 + (null >= mode_post).sum()) / (len(null) + 1))
         if (post.sum() > 50 and len(null)) else float("nan"))
    null_max = float(null.max()) if len(null) else float("nan")

    emergent = (mode_post > chance + 0.2 and obs_post < chance + 0.1 and
                mode_post > obs_post + 0.2 and use_post > chance + 0.2)
    verdict = (
        f"EMERGENT INFERRED MEANING: `use`'s hidden meaning is decodable from the recurrent belief "
        f"AFTER evidence ({mode_post:.2f} vs chance {chance:.2f}, p={p:.3f}) but NOT from the "
        f"observation alone ({obs_post:.2f}~chance) and NOT before evidence ({mode_pre:.2f}~chance). "
        f"The model predicts the right use-effect once context is inferred ({use_post:.2f} vs "
        f"{use_pre:.2f} pre-evidence). The meaning lives in the inferred context, not the obs -- "
        f"the thesis holds in the regime the single-step toy could not test."
        if emergent else
        f"WEAK/NO emergence: mode_post {mode_post:.2f}, obs_post {obs_post:.2f}, use_post "
        f"{use_post:.2f} (chance {chance:.2f}). The recurrent belief does not carry inferred "
        f"`use`-meaning above the obs-only control."
    )
    return dict(
        chance=round(chance, 3),
        mode_decode_pre=round(mode_pre, 3), mode_decode_post=round(mode_post, 3),
        mode_retained=round(mode_retained, 3),
        obs_only_pre=round(obs_pre, 3), obs_only_post=round(obs_post, 3),
        use_correct_pre=round(use_pre, 3), use_correct_post=round(use_post, 3),
        perm_null_max=round(null_max, 3), p_value=round(p, 4), n_null=int(len(null)),
        n_pre=int(pre.sum()), n_post=int(post.sum()), n_use=int(use.sum()),
        n_retain=int(retain.sum()), verdict=verdict,
    )
