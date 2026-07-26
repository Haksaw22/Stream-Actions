#!/usr/bin/env python
"""Word-anchoring test (the actual thesis mechanism + the REAL transfer question).

Initialize UseGrid's object/action tokens AT real GPT-2 word embeddings (food->'apple',
door->'door', use->'use', ...), vs random init, and ask:
  A. TRANSFER: does anchoring to real word geometry HELP (lower forward-loss / better analogy
     generalization / data-efficiency) vs random? (the transfer question the gate never tested).
  B. ALIGNMENT: does the EMERGENT action-in-context geometry ride on word geometry --
     is h_a(use|ctxA)-h_a(use|ctxB) aligned with wte(wordA)-wte(wordB)?

Three conditions: random | anchored_frozen (tokens pinned at word vectors) | anchored_trainable
(start at words, may shift -- the 'env-axis shift' your thesis predicts). GPT-2 wte is PCA-reduced
to a small dim. NOTE: GPT-2 *input* embeddings have weaker linear-analogy structure than word2vec
(see geometry-analogy caveat); this is the faithful 'anchor to the LLM we'd actually use' choice.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.substrate_probe import (ActionContextTransformer, _tensors,  # noqa: E402
                                   analogy_completion, reps, run_probe)
from proto.usegrid import (CHEST, DOOR, EMPTY, ENEMY, FOOD, N_ACTIONS, N_OBJ, USE, WALL,  # noqa: E402
                           collect_transitions)

OBJ_WORDS = {EMPTY: "floor", WALL: "wall", FOOD: "apple", DOOR: "door",
             ENEMY: "zombie", CHEST: "chest"}
ACT_WORDS = {0: "left", 1: "right", 2: "forward", 3: "use"}   # turn_l, turn_r, forward, use


def get_word_vectors(d: int = 128, seed: int = 0):
    """GPT-2 wte -> PCA(d) -> per-token vectors for our object/action words. Returns
    obj_vecs[N_OBJ,d], act_vecs[N_ACTIONS,d], and a project() for any word (for alignment)."""
    from transformers import GPT2Model, GPT2TokenizerFast
    print("[anchor] loading GPT-2 wte (first run downloads ~500MB) ...")
    W = GPT2Model.from_pretrained("gpt2").get_input_embeddings().weight.detach().numpy()  # [V,768]
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    mu = W.mean(0)
    rng = np.random.default_rng(seed)
    samp = W[rng.choice(len(W), 6000, replace=False)] - mu
    _U, _S, Vt = np.linalg.svd(samp, full_matrices=False)
    P = Vt[:d].T                                  # [768, d]

    def vec(word: str) -> np.ndarray:
        ids = tok.encode(" " + word)
        return ((W[ids].mean(0) - mu) @ P).astype(np.float32)

    obj = np.stack([vec(OBJ_WORDS[i]) for i in range(N_OBJ)])
    act = np.stack([vec(ACT_WORDS[i]) for i in range(N_ACTIONS)])
    return obj, act, vec


def build(grid_cells, state_dim, d, obj_vecs, act_vecs, mode):
    torch.manual_seed(0)
    m = ActionContextTransformer(grid_cells, state_dim, d=d, layers=2, heads=4)
    if mode != "random":
        with torch.no_grad():
            m.cell_emb.weight.copy_(torch.tensor(obj_vecs))
            m.action_emb.weight.copy_(torch.tensor(act_vecs))
        if mode == "anchored_frozen":
            m.cell_emb.weight.requires_grad_(False)
            m.action_emb.weight.requires_grad_(False)
    return m


def train(m, trans, steps=3000, batch=128, lr=1e-3, seed=0):
    gt, st, stp, a = _tensors(trans)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    rng = np.random.default_rng(seed)
    n = len(trans)
    m.train()
    last = 0.0
    for it in range(steps):
        b = rng.integers(0, n, batch)
        _h, pred = m(gt[b], st[b], a[b])
        loss = F.mse_loss(pred, stp[b] - st[b])
        opt.zero_grad(); loss.backward(); opt.step()
        last = float(loss)
    return last


def alignment(m, trans, vec) -> float:
    """cosine between emergent h_a(use|objA)-h_a(use|objB) and wte(wordA)-wte(wordB)."""
    H, A, front, _ = reps(m, trans)
    objs = [FOOD, DOOR, ENEMY, CHEST]
    def mean_use(c):
        mask = (A == USE) & (front == c)
        return H[mask].mean(0) if mask.sum() >= 20 else None
    sims = []
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            hi, hj = mean_use(objs[i]), mean_use(objs[j])
            if hi is None or hj is None:
                continue
            ho = hi - hj
            wo = vec(OBJ_WORDS[objs[i]]) - vec(OBJ_WORDS[objs[j]])
            sims.append(abs(float(ho @ wo / (np.linalg.norm(ho) * np.linalg.norm(wo) + 1e-9))))
    return float(np.mean(sims)) if sims else float("nan")


def main():
    d = 128
    print("[anchor] collecting ...")
    trans = collect_transitions(n_episodes=300, seed=0, epsilon=0.35)
    gt = np.stack([t["grid_t"] for t in trans])
    grid_cells, state_dim = gt.shape[1] * gt.shape[2], len(trans[0]["state_t"])
    obj_vecs, act_vecs, vec = get_word_vectors(d)

    print(f"\n{'condition':<20}{'fwd_loss':>10}{'analogy':>10}{'baseline':>10}{'word_align':>12}")
    for mode in ("random", "anchored_frozen", "anchored_trainable"):
        m = build(grid_cells, state_dim, d, obj_vecs, act_vecs, mode)
        loss = train(m, trans, steps=3000, seed=0)
        an = analogy_completion(m, trans, seed=0)
        al = alignment(m, trans, vec)
        print(f"{mode:<20}{loss:>10.4f}{an['analogy_acc']:>10.3f}"
              f"{an['baseline_no_offset']:>10.3f}{al:>12.3f}")
    print("\n(A=transfer: does anchoring lower loss / raise analogy vs random?  "
          "B=alignment: does emergent use-geometry ride on word geometry?)")


if __name__ == "__main__":
    main()
