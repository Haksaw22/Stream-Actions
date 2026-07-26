#!/usr/bin/env python
"""Env-axis SCAFFOLD-then-FADE test (the core thesis mechanism).

The thesis: a new action/object token is initialized AT a real word's embedding (linguistic
grounding), a learnable "env axis" lets it SHIFT to an env-specific meaning during a scaffold
phase, and then the scaffold FADES -- leaving an emergent, env-specific meaning that no longer
depends on the word.

We realize this as an effective token embedding
    e_i(t) = beta(t) * word_anchor_i  +  env_token_i
where `word_anchor_i` is a FROZEN GPT-2 word vector (the scaffold / privileged linguistic
grounding) and `env_token_i` is a free parameter initialized at ZERO (so early on the token IS
the word). `beta(t)` schedules the scaffold: 1 -> 0 over the first `fade_frac` of training. By
the end beta=0, so the token is PURE env_token -- there is NO word information at test time.

Three conditions (3 seeds):
  scratch          beta=0 throughout, env_token random-init  (no linguistic scaffold)
  anchored_persist beta=1 fixed, env_token init 0            (word stays present forever)
  scaffold_fade    beta 1->0, env_token init 0               (scaffold fades; meaning must migrate)

Questions:
  (A) PERSISTENCE: after the scaffold fades to 0, does the emergent token retain compositional
      meaning -- analogy_completion(scaffold_fade) >= scratch (ideally >= anchored)?
  (B) NOT-A-COPY: does env_token end up DIFFERENT from the word anchor (low env<->anchor cosine)
      yet still compositional -- i.e. an emergent organization, not a memorized word vector?
  (C) ALIGNMENT: word_align stays low (consistent with the discriminating result: the benefit is
      a structured prior, not word-geometry that the emergent reps ride on).

This is the faithful "ground-truth/scaffold-then-fade" mechanism the project commits to, tested
on the same UseGrid toy + ActionContextTransformer as the emergence/anchoring probes.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.run_anchor import OBJ_WORDS, alignment, get_word_vectors  # noqa: E402
from proto.substrate_probe import ActionContextTransformer, _tensors, analogy_completion  # noqa: E402
from proto.usegrid import CHEST, DOOR, ENEMY, FOOD, USE, collect_transitions  # noqa: E402


class ScaffoldFadeTransformer(ActionContextTransformer):
    """ActionContextTransformer whose token embeddings are `beta*anchor + env_token`.

    Reuses the parent transformer/head; only the embedding lookup is overridden. The parent's
    `cell_emb.weight` / `action_emb.weight` ARE the env_token tables (so optimizer/init reuse the
    same parameters). Anchors are frozen buffers. `self.beta` is set externally each step.
    """

    def __init__(self, grid_cells, state_dim, obj_anchor, act_anchor, d, mode):
        super().__init__(grid_cells, state_dim, d=d, layers=2, heads=4)
        self.register_buffer("obj_anchor", torch.tensor(obj_anchor).float())
        self.register_buffer("act_anchor", torch.tensor(act_anchor).float())
        self.mode = mode
        self.beta = 0.0 if mode == "scratch" else 1.0
        if mode != "scratch":
            # env_token starts at ZERO: the token begins life exactly at the word anchor.
            nn.init.zeros_(self.cell_emb.weight)
            nn.init.zeros_(self.action_emb.weight)
        # scratch keeps the default random env_token init and beta=0 (anchors unused).

    def _eff(self):
        b = 0.0 if self.mode == "scratch" else self.beta
        return (b * self.obj_anchor + self.cell_emb.weight,
                b * self.act_anchor + self.action_emb.weight)

    def forward(self, grid, state, action):
        B, gh, gw = grid.shape
        cw, aw = self._eff()
        cells = F.embedding(grid.reshape(B, gh * gw), cw) + self.pos_emb(
            torch.arange(self.grid_cells, device=grid.device))
        seq = torch.cat([cells, self.state_tok(state).unsqueeze(1),
                         F.embedding(action, aw).unsqueeze(1)], dim=1)
        h = self.tr(seq)
        h_a = h[:, -1, :]
        return h_a, self.head(h_a)


def _beta_schedule(it, steps, mode, fade_frac=0.5):
    if mode == "scratch":
        return 0.0
    if mode == "anchored_persist":
        return 1.0
    # scaffold_fade: linear 1 -> 0 over the first fade_frac of training, then 0.
    fade_steps = max(1, int(fade_frac * steps))
    return float(max(0.0, 1.0 - it / fade_steps))


def train(m: ScaffoldFadeTransformer, trans, steps=4000, batch=128, lr=1e-3, seed=0,
          fade_frac=0.5):
    gt, st, stp, a = _tensors(trans)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    rng = np.random.default_rng(seed)
    n = len(trans)
    m.train()
    last = 0.0
    for it in range(steps):
        m.beta = _beta_schedule(it, steps, m.mode, fade_frac)
        b = rng.integers(0, n, batch)
        _h, pred = m(gt[b], st[b], a[b])
        loss = F.mse_loss(pred, stp[b] - st[b])
        opt.zero_grad(); loss.backward(); opt.step()
        last = float(loss.detach())
    m.beta = _beta_schedule(steps, steps, m.mode, fade_frac)  # final beta (0 for scratch/fade)
    return last


@torch.no_grad()
def env_anchor_cosine(m: ScaffoldFadeTransformer) -> float:
    """Mean |cosine| between each learned env_token and its word anchor (objects+actions).
    Low => the emergent token is NOT just a copy of the word vector."""
    if m.mode == "scratch":
        return float("nan")
    e = torch.cat([m.cell_emb.weight, m.action_emb.weight], 0).numpy()
    w = torch.cat([m.obj_anchor, m.act_anchor], 0).numpy()
    cs = [abs(float(e[i] @ w[i] / (np.linalg.norm(e[i]) * np.linalg.norm(w[i]) + 1e-9)))
          for i in range(len(e))]
    return float(np.mean(cs))


def main():
    import argparse
    p = argparse.ArgumentParser(description="env-axis scaffold-then-fade test on UseGrid")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--fade-frac", type=float, default=0.5)
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()

    print(f"[envaxis] collecting {args.episodes} eps (epsilon=0.35 for coverage) ...")
    trans = collect_transitions(n_episodes=args.episodes, seed=0, epsilon=0.35)
    gt = np.stack([t["grid_t"] for t in trans])
    grid_cells, state_dim = gt.shape[1] * gt.shape[2], len(trans[0]["state_t"])
    obj_vecs, act_vecs, vec = get_word_vectors(args.dim)

    modes = ("scratch", "anchored_persist", "scaffold_fade")
    print(f"\n{'condition':<18}{'fwd_loss':>10}{'analogy':>9}{'baseline':>10}"
          f"{'word_align':>12}{'env~anchor':>12}   (per-seed analogy)")
    for mode in modes:
        loss_s, an_s, base_s, wa_s, ea_s = [], [], [], [], []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            m = ScaffoldFadeTransformer(grid_cells, state_dim, obj_vecs, act_vecs,
                                        d=args.dim, mode=mode)
            loss = train(m, trans, steps=args.steps, seed=seed, fade_frac=args.fade_frac)
            an = analogy_completion(m, trans, seed=seed)
            loss_s.append(loss); an_s.append(an["analogy_acc"])
            base_s.append(an["baseline_no_offset"])
            wa_s.append(alignment(m, trans, vec))
            ea_s.append(env_anchor_cosine(m))
        print(f"{mode:<18}{np.mean(loss_s):>10.4f}{np.mean(an_s):>9.3f}{np.mean(base_s):>10.3f}"
              f"{np.nanmean(wa_s):>12.3f}{np.nanmean(ea_s):>12.3f}"
              f"   {[round(x, 2) for x in an_s]}")

    print("\nRead:")
    print("  (A) PERSISTENCE: scaffold_fade analogy >= scratch, at final beta=0 (no word info at "
          "test) => the emergent meaning survived the scaffold fading.")
    print("  (B) NOT-A-COPY: env~anchor cosine LOW while analogy stays high => emergent "
          "organization, not a memorized word vector.")
    print("  (C) word_align LOW everywhere => benefit is a structured scaffold, not word geometry "
          "the reps ride on (consistent with the discriminating result).")


if __name__ == "__main__":
    main()
