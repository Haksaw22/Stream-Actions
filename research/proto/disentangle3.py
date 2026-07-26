"""3-factor disentanglement ladder — does the conjunction conclusion generalize? (2026-06-11)

Mirrors proto/disentangle.py + comp_probe.py, generalized to N_FACTORS=3 (CompGrid3). Same
hyperparameters (hidden=96, slot_dim=96, lr 1e-3, MSE on the factored outcome) so results are
comparable to the 2-factor ladder. Modes:
  single          1 GRU, joint MLP head over [h, action]              (entangled baseline)
  single_factored 1 GRU, 3 linear heads each reading the FULL h       (factored readout, no slots)
  slots_joint     3 separate GRUCell slots, joint MLP head            (slots, no per-factor readout)
  soft_slots      3 slots + learned per-slot sigmoid gate + 3 heads   (conjunction, routing learned)
  hard_slots      3 slots, evidence hard-split by factor + 3 heads    (conjunction, imposed)

Probe (held-out vs seen): FIRST target-use with all 3 cues seen, no target evidence -> zero-shot
joint (all 3 factors right; chance 1/27=0.037), per-factor, and cross-decode (belief factorizes?).

  python proto/disentangle3.py single:0 hard_slots:1 soft_slots:2 ...   (resumable -> JSON)
  python proto/disentangle3.py --smoke
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid3 import (ALL_COMBOS, DEFAULT_HELDOUT, F_SLICES, HELDOUT_SETS, N_ACTIONS,  # noqa
                             N_COMBO, N_FACTORS, NF, N_OBJ, OUT_DIM, TARGET, collect_episodes)
from proto.recurrent_probe import grouped_probe  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "compgrid3_results")
EPISODES, STEPS = 800, 4000
MODES = ("single", "single_factored", "slots_joint", "soft_slots", "hard_slots")


class FactoredRecurrentModel3(nn.Module):
    def __init__(self, grid_cells: int, state_dim: int, d_embed: int = 8, hidden: int = 96,
                 mode: str = "single", slot_dim: int = 96):
        super().__init__()
        self.mode = mode
        self.hidden = hidden
        self.slot_dim = slot_dim
        self.cell_emb = nn.Embedding(N_OBJ, d_embed)
        self.obs_proj = nn.Linear(grid_cells * d_embed + state_dim, hidden)
        self.prev_act_emb = nn.Embedding(N_ACTIONS + 1, hidden)
        self.prev_out_proj = nn.Linear(OUT_DIM, hidden)
        self.act_emb = nn.Embedding(N_ACTIONS, hidden)
        self.grid_cells = grid_cells
        self.factored = mode in ("single_factored", "soft_slots", "hard_slots")

        if mode in ("single", "single_factored"):
            self.gru = nn.GRU(hidden, hidden, batch_first=True)
            if mode == "single":
                self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                          nn.Linear(hidden, OUT_DIM))
            else:
                self.heads = nn.ModuleList([nn.Linear(2 * hidden, NF) for _ in range(N_FACTORS)])
        else:                                           # slot modes
            self.n_slots = N_FACTORS
            self.cells = nn.ModuleList([nn.GRUCell(hidden, slot_dim) for _ in range(self.n_slots)])
            if self.factored:
                self.heads = nn.ModuleList([nn.Linear(slot_dim + hidden, NF)
                                            for _ in range(N_FACTORS)])
            else:
                self.head = nn.Sequential(nn.Linear(self.n_slots * slot_dim + hidden, hidden),
                                          nn.GELU(), nn.Linear(hidden, OUT_DIM))
            if mode == "hard_slots":
                self.ev = nn.ModuleList([nn.Linear(NF, hidden) for _ in range(N_FACTORS)])
            elif mode == "soft_slots":
                self.router = nn.Linear(OUT_DIM, N_FACTORS)

    def obs_feat(self, grid, state):
        B, T, gh, gw = grid.shape
        e = self.cell_emb(grid.reshape(B, T, gh * gw)).reshape(B, T, -1)
        return self.obs_proj(torch.cat([e, state], -1))

    def forward(self, grid, state, action, prev_action, prev_outcome):
        of = self.obs_feat(grid, state)
        pae = self.prev_act_emb(prev_action)
        ae = self.act_emb(action)
        B, T, H = of.shape

        if self.mode in ("single", "single_factored"):
            h, _ = self.gru(of + pae + self.prev_out_proj(prev_outcome))
            if self.mode == "single":
                return self.head(torch.cat([h, ae], -1)), h, of
            outs = [hd(torch.cat([h, ae], -1)) for hd in self.heads]
            return torch.cat(outs, -1), h, of

        n = self.n_slots
        ev_full = self.prev_out_proj(prev_outcome)
        slots = [of.new_zeros(B, self.slot_dim) for _ in range(n)]
        seqs = [[] for _ in range(n)]
        for t in range(T):
            base = of[:, t] + pae[:, t]
            ev = ev_full[:, t]
            if self.mode == "hard_slots":
                ins = [base + self.ev[k](prev_outcome[:, t, F_SLICES[k]]) for k in range(n)]
            elif self.mode == "soft_slots":
                g = torch.sigmoid(self.router(prev_outcome[:, t]))            # [B,n] independent gates
                ins = [base + g[:, k:k + 1] * ev for k in range(n)]
            else:                                                            # slots_joint
                ins = [base + ev for _ in range(n)]
            for k in range(n):
                slots[k] = self.cells[k](ins[k], slots[k]); seqs[k].append(slots[k])
        slot_seq = [torch.stack(s, 1) for s in seqs]
        h = torch.cat(slot_seq, -1)
        if self.factored:
            outs = [self.heads[k](torch.cat([slot_seq[k], ae], -1)) for k in range(N_FACTORS)]
            return torch.cat(outs, -1), h, of
        return self.head(torch.cat(slot_seq + [ae], -1)), h, of


# ---- data stacking / training (mirror comp_probe) -------------------------------------------
def _stack(episodes: List[List[Dict]]):
    g = lambda k, dt: torch.tensor(np.stack([[s[k] for s in e] for e in episodes]), dtype=dt)
    return dict(
        grid=g("grid", torch.long), state=g("state", torch.float32),
        action=g("action", torch.long), prev_action=g("prev_action", torch.long),
        prev_outcome=g("prev_outcome", torch.float32), outcome=g("outcome", torch.float32),
        f1=g("f1", torch.long), f2=g("f2", torch.long), f3=g("f3", torch.long),
        used=g("used", torch.long), n_c1=g("n_prior_cue1", torch.long),
        n_c2=g("n_prior_cue2", torch.long), n_c3=g("n_prior_cue3", torch.long),
        n_tg=g("n_prior_target", torch.long),
    )


def train_factored3(train_eps, mode="single", steps=STEPS, batch=64, lr=1e-3, seed=0, hidden=96):
    torch.manual_seed(seed)
    d = _stack(train_eps)
    gh, gw = d["grid"].shape[-2:]
    m = FactoredRecurrentModel3(gh * gw, d["state"].shape[-1], mode=mode, hidden=hidden)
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
            print(f"  d3[{mode}] it {it+1}/{steps} mse {float(loss.detach()):.4f}", flush=True)
    return m


@torch.no_grad()
def _reps(m, eps):
    m.eval()
    d = _stack(eps)
    pred, h, of = m(d["grid"], d["state"], d["action"], d["prev_action"], d["prev_outcome"])
    n_ep, T = d["f1"].shape
    ep = np.repeat(np.arange(n_ep), T)
    flat = lambda x: x.reshape(-1, x.shape[-1]).numpy()
    f = lambda x: x.reshape(-1).numpy()
    return dict(h=flat(h), of=flat(of), pred=flat(pred), ep=ep,
                f1=f(d["f1"]), f2=f(d["f2"]), f3=f(d["f3"]), used=f(d["used"]),
                n_c1=f(d["n_c1"]), n_c2=f(d["n_c2"]), n_c3=f(d["n_c3"]), n_tg=f(d["n_tg"]))


def _behavior(r, mask):
    if mask.sum() == 0:
        return dict(n=0, joint=float("nan"), **{f"f{k+1}": float("nan") for k in range(N_FACTORS)})
    preds = [r["pred"][mask][:, F_SLICES[k]].argmax(1) for k in range(N_FACTORS)]
    trues = [r[f"f{k+1}"][mask] for k in range(N_FACTORS)]
    oks = [p == t for p, t in zip(preds, trues)]
    joint = np.ones(int(mask.sum()), bool)
    for ok in oks:
        joint &= ok
    out = dict(n=int(mask.sum()), joint=float(joint.mean()))
    for k in range(N_FACTORS):
        out[f"f{k+1}"] = float(oks[k].mean())
    return out


def cross_decode(Xtr, ytr, Xte, yte, epochs=400) -> float:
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


def probe3(m, test_seen, test_held, seed=0) -> Dict:
    rs, rh = _reps(m, test_seen), _reps(m, test_held)
    allcue = lambda r: (r["n_c1"] >= 1) & (r["n_c2"] >= 1) & (r["n_c3"] >= 1)
    first = lambda r: (r["used"] == TARGET) & (r["n_tg"] == 0) & allcue(r)
    seen_first = _behavior(rs, first(rs))
    held_first = _behavior(rh, first(rh))
    # cross-decode each factor: train on seen belief, read held-out belief (does it factorize?)
    cross = []
    for k in range(N_FACTORS):
        ncue = rs[f"n_c{k+1}"] >= 1
        ncue_h = rh[f"n_c{k+1}"] >= 1
        cross.append(cross_decode(rs["h"][ncue], rs[f"f{k+1}"][ncue],
                                  rh["h"][ncue_h], rh[f"f{k+1}"][ncue_h]))
    return dict(
        chance_joint=round(1.0 / N_COMBO, 4), chance_factor=round(1.0 / NF, 3),
        seen_joint=round(seen_first["joint"], 3), held_joint=round(held_first["joint"], 3),
        seen_first=seen_first, held_first=held_first,
        cross=[round(c, 3) for c in cross], n_held=held_first["n"], n_seen=seen_first["n"],
    )


def run_combo(mode, seed, hidden=96, heldset="diag", steps=STEPS):
    heldout = HELDOUT_SETS[heldset]
    seen = [c for c in ALL_COMBOS if c not in heldout]
    t0 = time.time()
    print(f"[d3] {mode} seed {seed} h{hidden} steps{steps}: collecting ...", flush=True)
    train_eps = collect_episodes(seen, n_episodes=EPISODES, seed=seed, epsilon=0.2)
    test_seen = collect_episodes(seen, n_episodes=EPISODES // 3, seed=1000 + seed, epsilon=0.2)
    test_held = collect_episodes(heldout, n_episodes=EPISODES // 3, seed=2000 + seed, epsilon=0.2)
    m = train_factored3(train_eps, mode=mode, steps=steps, seed=seed, hidden=hidden)
    r = probe3(m, test_seen, test_held, seed=seed)
    r.update(mode=mode, seed=seed, hidden=hidden, heldset=heldset, wall_s=round(time.time() - t0, 1))
    print(f"[d3] DONE {mode} s{seed}: seen {r['seen_joint']} HELD {r['held_joint']} "
          f"cross {r['cross']} (n_held {r['n_held']}) ({r['wall_s']}s)", flush=True)
    return r


def main():
    if "--smoke" in sys.argv:
        seen = [c for c in ALL_COMBOS if c not in DEFAULT_HELDOUT]
        tr = collect_episodes(seen, n_episodes=40, seed=0)
        ts = collect_episodes(seen, n_episodes=20, seed=1000)
        th = collect_episodes(DEFAULT_HELDOUT, n_episodes=20, seed=2000)
        for mode in MODES:
            m = train_factored3(tr, mode=mode, steps=60, seed=0)
            r = probe3(m, ts, th)
            print(f"  smoke {mode}: seen {r['seen_joint']} held {r['held_joint']} "
                  f"cross {r['cross']} n_held {r['n_held']}")
        print("[d3] smoke OK")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    heldset = os.environ.get("D3_HELDSET", "diag")          # "diag" (default) | "pair" (control)
    steps = int(os.environ.get("D3_STEPS", STEPS))
    suffix = "" if heldset == "diag" else f"_{heldset}"
    if steps != STEPS:
        suffix += f"_st{steps}"                              # tag higher-budget reruns separately
    for spec in sys.argv[1:]:
        parts = spec.split(":")
        mode, seed = parts[0], int(parts[1])
        hidden = int(parts[2]) if len(parts) > 2 else 96
        path = os.path.join(OUT_DIR, f"{mode}_s{seed}_h{hidden}{suffix}.json")
        if os.path.exists(path):
            print(f"[d3] SKIP (done): {path}", flush=True)
            continue
        r = run_combo(mode, seed, hidden, heldset=heldset, steps=steps)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(r, f, indent=1)
        os.replace(tmp, path)
    print("[d3] ALL COMBOS IN ARGLIST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
