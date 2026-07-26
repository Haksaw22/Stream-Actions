#!/usr/bin/env python
"""WHY does word-anchoring help? word-SEMANTICS or just a structured spread-out prior?
And does GPT-2's weak analogy geometry mask alignment (would GloVe do better)?

Conditions (trainable from init), 3 seeds each:
  random          default init (no structure)
  gpt2            init at GPT-2 word embeddings (PCA-100), correct token<->word mapping
  gpt2_shuffled   SAME GPT-2 vectors, assignment PERMUTED (kills semantics, keeps geometry/scale)
  glove           init at GloVe-100 (strong linear-analogy geometry), correct mapping
  glove_shuffled  GloVe vectors, permuted
Read: gpt2 >> gpt2_shuffled => semantics matter (not just structure). glove aligns/helps more
than gpt2 => GPT-2's weak embeddings were masking it.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.run_anchor import ACT_WORDS, OBJ_WORDS, alignment, train  # noqa: E402
from proto.substrate_probe import ActionContextTransformer, analogy_completion  # noqa: E402
from proto.usegrid import N_ACTIONS, N_OBJ, collect_transitions  # noqa: E402

D = 100


def gpt2_vectors(d=D, seed=0):
    from transformers import GPT2Model, GPT2TokenizerFast
    W = GPT2Model.from_pretrained("gpt2").get_input_embeddings().weight.detach().numpy()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    mu = W.mean(0)
    rng = np.random.default_rng(seed)
    _U, _S, Vt = np.linalg.svd(W[rng.choice(len(W), 6000, replace=False)] - mu, full_matrices=False)
    P = Vt[:d].T

    def vec(w):
        return ((W[tok.encode(" " + w)].mean(0) - mu) @ P).astype(np.float32)
    obj = np.stack([vec(OBJ_WORDS[i]) for i in range(N_OBJ)])
    act = np.stack([vec(ACT_WORDS[i]) for i in range(N_ACTIONS)])
    return obj, act, vec


def glove_vectors(d=D):
    import gensim.downloader as api
    g = api.load("glove-wiki-gigaword-100")

    def vec(w):
        w = w.lower()
        return g[w].astype(np.float32) if w in g else np.zeros(d, np.float32)
    obj = np.stack([vec(OBJ_WORDS[i]) for i in range(N_OBJ)])
    act = np.stack([vec(ACT_WORDS[i]) for i in range(N_ACTIONS)])
    return obj, act, vec


def build(grid_cells, state_dim, vecs, seed):
    torch.manual_seed(seed)
    m = ActionContextTransformer(grid_cells, state_dim, d=D, layers=2, heads=4)
    if vecs is not None:
        obj, act = vecs
        with torch.no_grad():
            m.cell_emb.weight.copy_(torch.tensor(obj).float())
            m.action_emb.weight.copy_(torch.tensor(act).float())
    return m


def shuffle(obj, act, seed):
    r = np.random.default_rng(1000 + seed)
    return obj[r.permutation(len(obj))], act[r.permutation(len(act))]


def main():
    trans = collect_transitions(n_episodes=300, seed=0, epsilon=0.35)
    g0 = np.stack([t["grid_t"] for t in trans])
    grid_cells, state_dim = g0.shape[1] * g0.shape[2], len(trans[0]["state_t"])

    objG, actG, vecG = gpt2_vectors()
    conds = [("random", None, None), ("gpt2", (objG, actG), vecG),
             ("gpt2_shuffled", "shuf_g", vecG)]
    try:
        objL, actL, vecL = glove_vectors()
        conds += [("glove", (objL, actL), vecL), ("glove_shuffled", "shuf_l", vecL)]
    except Exception as e:
        print(f"[discriminate] glove unavailable ({e}); proceeding without it")

    print(f"\n{'condition':<18}{'analogy(mean)':>14}{'word_align':>12}{'fwd_loss':>10}  (3 seeds)")
    for name, spec, av in conds:
        anas, alis, losses = [], [], []
        for seed in (0, 1, 2):
            if spec is None:
                v = None
            elif spec == "shuf_g":
                v = shuffle(objG, actG, seed)
            elif spec == "shuf_l":
                v = shuffle(objL, actL, seed)
            else:
                v = spec
            m = build(grid_cells, state_dim, v, seed)
            losses.append(train(m, trans, steps=3000, seed=seed))
            anas.append(analogy_completion(m, trans, seed=seed)["analogy_acc"])
            alis.append(alignment(m, trans, av) if av is not None else float("nan"))
        print(f"{name:<18}{np.mean(anas):>14.3f}{np.nanmean(alis):>12.3f}{np.mean(losses):>10.4f}"
              f"   (analogy {[round(x,2) for x in anas]})")
    print("\nchance/baseline analogy ~0.33. gpt2>>gpt2_shuffled => semantics; glove>gpt2 => "
          "GPT-2 embeddings were masking it.")


if __name__ == "__main__":
    main()
