"""Lang-CompGrid — the THREAD-MERGE experiment (2026-06-11).

Two findings to reconcile:
  * Architecture ladder (CompGrid, GRU backbones): held-out compositional behavior needs the
    CONJUNCTION of separate per-factor recurrent slots x a per-factor readout. A monolithic GRU
    with a factored readout (`single_factored`) FAILS: held-out joint 0.074 (chance 0.111). The
    slots were the load-bearing structure the recurrence could not discover.
  * Conjunction experiment (LangLatentGrid, GPT-2 backbone): a pretrained LLM substrate is
    decisive at low data — its in-context (attention) machinery infers a hidden latent from
    history where a from-scratch model is at chance.

THE QUESTION: does a pretrained LLM's attention-based in-context inference SUBSTITUTE for the
explicit recurrent slots? I.e. on the SAME CompGrid held-out-combination test, does
  pretrained-GPT2 + a simple factored readout (two heads, NO slots)
reach hard_slots-level composition (~0.85), where the monolithic GRU + the same readout failed
(single_factored 0.074)? Three outcomes, each decisive:
  (a) pretrained+factored composes (>> 0.074, ~hard_slots): the LLM's attention IS the missing
      per-factor inference structure — composition comes from the pretrained substrate, not from
      hand-built slots. Strongest form of the thesis.
  (b) pretrained+factored fails (~0.074): even an LLM-scale substrate needs explicit slots ->
      directly motivates porting the slotted backbone into Minecraft.
  (c) pretrained+joint also composes: composition is free from pretraining, no readout structure
      needed (would overturn the readout-is-load-bearing finding for LLM substrates).

DESIGN — identical world/split/metric to the GRU ladder, only the backbone changes.
Serialize each CompGrid step to tokens:  [9 ego-view cells][action][f1_out][f2_out]
The factored outcome is TWO evidence tokens (f1_out, f2_out in {none,0,1,2}); a CUE1-use emits
(f1=v, f2=none), CUE2 (none, f2=v), TARGET (f1=a, f2=b). These in-stream outcome tokens are the
ONLY channel through which factors can be inferred (factors are never in the observation) — exactly
the GRU's prev_outcome, now as tokens the attention reads. A readout head on the action-position
hidden predicts (f1, f2). At the FIRST target-use of a held-out combo (both cues already used, no
target evidence yet, causal mask => no within-step leak) we score zero-shot joint accuracy.

2x2 x 3 seeds:  sub {pt, sc} x readout {factored (two linear heads), joint (one MLP)}.
Comparators (GRU ladder, chance 0.111): single 0.116, single_factored 0.074, hard_slots 0.845.

  python proto/lang_compgrid.py pt-factored:0 sc-joint:1 ...     (per-cell resumable JSONs)
  python proto/lang_compgrid.py --smoke
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid import (ALL_COMBOS, CUE1, CUE2, DEFAULT_HELDOUT, F1_SLICE, F2_SLICE,  # noqa
                            N_F1, N_F2, TARGET, collect_episodes)

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "lang_compgrid_results")
EPISODES, STEPS = 800, 3000          # train eps / optimizer steps (ladder used 800 / 4000)
CELL_NAMES = ["empty", "wall", "cue1", "cue2", "target"]
ACT_NAMES = ["left", "right", "forward", "use"]
F1_NAMES = ["f1none", "f1a", "f1b", "f1c"]      # none + 3 values
F2_NAMES = ["f2none", "f2a", "f2b", "f2c"]
GROUPS = [CELL_NAMES, ACT_NAMES, F1_NAMES, F2_NAMES]


def build_backbone(sub: str, seed: int, model_name: str = "gpt2"):
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(model_name)
    torch.manual_seed(seed)
    if sub == "pt":
        model = GPT2LMHeadModel.from_pretrained(model_name)
    elif sub == "sc":
        model = GPT2LMHeadModel(GPT2Config.from_pretrained(model_name))   # same arch, random
    else:
        raise ValueError(sub)
    base = model.config.vocab_size
    n_new = sum(len(g) for g in GROUPS)
    model.resize_token_embeddings(base + n_new)         # mean-resizing keeps new tokens in-region
    ids, o = {}, base
    for key, group in zip(("cell", "act", "f1", "f2"), GROUPS):
        ids[key] = list(range(o, o + len(group))); o += len(group)
    return model.transformer, tok, ids                  # we only need the transformer trunk


class LangCompModel(nn.Module):
    """GPT-2 trunk (inference via attention) + a readout head on the action-position hidden.
    readout='factored' -> two independent linear heads (f1<-h, f2<-h); 'joint' -> one MLP -> [f1;f2].
    Mirrors the GRU ladder's factored-vs-joint readout, with attention replacing recurrence."""

    def __init__(self, sub: str, readout: str, seed: int, model_name: str = "gpt2"):
        super().__init__()
        self.trunk, self.tok, self.ids = build_backbone(sub, seed, model_name)
        h = self.trunk.config.n_embd
        self.readout = readout
        if readout == "factored":
            self.head_f1 = nn.Linear(h, N_F1)
            self.head_f2 = nn.Linear(h, N_F2)
        elif readout == "joint":
            self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, N_F1 + N_F2))
        else:
            raise ValueError(readout)

    def factor_logits(self, h_act):                      # h_act: [..., n_embd]
        if self.readout == "factored":
            return self.head_f1(h_act), self.head_f2(h_act)
        out = self.head(h_act)
        return out[..., :N_F1], out[..., N_F1:]

    def forward(self, input_ids, attention_mask):
        h = self.trunk(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return h                                         # [B,T,n_embd]


# ---- episode -> token stream -----------------------------------------------------------------
def stream_episode(ep, ids):
    """-> dict(ids, act_pos[list], meta[list]) for one episode."""
    seq, act_pos, meta = [], [], []
    for s in ep:
        cells = [ids["cell"][int(v)] for v in s["grid"].ravel()]
        seq += cells
        act_pos.append(len(seq))
        seq.append(ids["act"][int(s["action"])])
        o = s["outcome"]
        f1v = (int(np.argmax(o[F1_SLICE])) + 1) if o[F1_SLICE].any() else 0   # 0=none
        f2v = (int(np.argmax(o[F2_SLICE])) + 1) if o[F2_SLICE].any() else 0
        seq.append(ids["f1"][f1v]); seq.append(ids["f2"][f2v])
        meta.append(dict(used=int(s["used"]), f1=int(s["f1"]), f2=int(s["f2"]),
                         n_c1=int(s["n_prior_cue1"]), n_c2=int(s["n_prior_cue2"]),
                         n_tg=int(s["n_prior_target"])))
    return dict(ids=seq, act_pos=act_pos, meta=meta)


def _pad_batch(streams, pad_id, device):
    mx = max(len(s["ids"]) for s in streams)
    x = torch.full((len(streams), mx), pad_id, dtype=torch.long)
    att = torch.zeros((len(streams), mx), dtype=torch.long)
    for r, s in enumerate(streams):
        x[r, :len(s["ids"])] = torch.tensor(s["ids"]); att[r, :len(s["ids"])] = 1
    return x.to(device), att.to(device)


def _gather_act(h, streams, key):
    """Collect (rows, labels, meta) at action positions where `key`(meta) selects supervision.
    key returns (use_for_f1, use_for_f2) booleans per step."""
    rows, f1y, f2y, m1, m2, meta = [], [], [], [], [], []
    for r, s in enumerate(streams):
        for ap, mt in zip(s["act_pos"], s["meta"]):
            use1, use2 = key(mt)
            if use1 or use2:
                rows.append(h[r, ap]); f1y.append(mt["f1"]); f2y.append(mt["f2"])
                m1.append(use1); m2.append(use2); meta.append(mt)
    return rows, f1y, f2y, m1, m2, meta


def train_cell(sub, readout, seed, episodes=EPISODES, steps=STEPS, batch=8, lr=5e-5,
               model_name="gpt2", eval_every=500, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = LangCompModel(sub, readout, seed, model_name).to(device)
    pad = m.tok.eos_token_id

    heldout = DEFAULT_HELDOUT
    seen = [c for c in ALL_COMBOS if c not in heldout]
    train_eps = collect_episodes(seen, n_episodes=episodes, seed=seed, epsilon=0.2)
    test_seen = collect_episodes(seen, n_episodes=episodes // 3, seed=1000 + seed, epsilon=0.2)
    test_held = collect_episodes(heldout, n_episodes=episodes // 3, seed=2000 + seed, epsilon=0.2)
    train_streams = [stream_episode(e, m.ids) for e in train_eps]
    seen_streams = [stream_episode(e, m.ids) for e in test_seen]
    held_streams = [stream_episode(e, m.ids) for e in test_held]

    # supervise f1 when CUE1/TARGET used, f2 when CUE2/TARGET used (the factor is revealed)
    sup_key = lambda mt: (mt["used"] in (CUE1, TARGET), mt["used"] in (CUE2, TARGET))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda"
                else torch.autocast("cpu", enabled=False))
    rng = np.random.default_rng(seed)
    curve, t0 = [], time.time()
    m.train()
    for it in range(steps):
        bi = rng.integers(0, len(train_streams), batch)
        bs = [train_streams[i] for i in bi]
        x, att = _pad_batch(bs, pad, device)
        with autocast:
            h = m(x, att)
            rows, f1y, f2y, mk1, mk2, _ = _gather_act(h, bs, sup_key)
            if not rows:                 # no supervised (cue/target-use) step in this batch -> skip
                continue
            H = torch.stack(rows)
            l1, l2 = m.factor_logits(H)
            f1y = torch.tensor(f1y, device=device); f2y = torch.tensor(f2y, device=device)
            mk1 = torch.tensor(mk1, device=device); mk2 = torch.tensor(mk2, device=device)
            loss = 0.0
            if mk1.any():
                loss = loss + F.cross_entropy(l1[mk1], f1y[mk1])
            if mk2.any():
                loss = loss + F.cross_entropy(l2[mk2], f2y[mk2])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if (it + 1) % eval_every == 0 or it == steps - 1:
            sj = eval_first_target(m, seen_streams, pad, device)
            hj = eval_first_target(m, held_streams, pad, device)
            curve.append(dict(step=it + 1, seen_joint=sj["joint"], held_joint=hj["joint"],
                              held_f1=hj["f1"], held_f2=hj["f2"]))
            print(f"  [{sub}-{readout} s{seed}] it {it+1}/{steps} loss {float(loss):.3f} "
                  f"seen {sj['joint']:.3f} HELD {hj['joint']:.3f} "
                  f"(f1 {hj['f1']:.2f}/f2 {hj['f2']:.2f}) [{time.time()-t0:.0f}s]", flush=True)
            m.train()
    sj = eval_first_target(m, seen_streams, pad, device)
    hj = eval_first_target(m, held_streams, pad, device)
    cross = cross_decode_probe(m, seen_streams, held_streams, pad, device, seed)
    return dict(seen_joint=sj["joint"], held_joint=hj["joint"], held_f1=hj["f1"],
                held_f2=hj["f2"], seen_f1=sj["f1"], seen_f2=sj["f2"],
                cross_f1=cross[0], cross_f2=cross[1],
                n_held=hj["n"], n_seen=sj["n"], chance_joint=round(1.0 / (N_F1 * N_F2), 3),
                curve=curve)


@torch.no_grad()
def _gather_belief(m, streams, pad, device, bs=8):
    """action-position hiddens at all-cue-seen steps + (f1,f2) labels -> does the LLM belief
    factorize for novel combos? (cross-decode, the analog of comp_probe's representation test)."""
    rows, f1, f2 = [], [], []
    for i in range(0, len(streams), bs):
        chunk = streams[i:i + bs]
        x, att = _pad_batch(chunk, pad, device)
        h = m(x, att)
        for r, s in enumerate(chunk):
            for ap, mt in zip(s["act_pos"], s["meta"]):
                if mt["n_c1"] >= 1 and mt["n_c2"] >= 1:
                    rows.append(h[r, ap].float().cpu().numpy()); f1.append(mt["f1"]); f2.append(mt["f2"])
    return (np.stack(rows) if rows else np.zeros((0, 1))), np.array(f1), np.array(f2)


def cross_decode_probe(m, seen_streams, held_streams, pad, device, seed):
    """Fit a linear factor decoder on SEEN beliefs, read HELD-OUT beliefs. High => the belief
    factorizes even for novel combos (composition present in representation, head aside)."""
    Xs, s1, s2 = _gather_belief(m, seen_streams, pad, device)
    Xh, h1, h2 = _gather_belief(m, held_streams, pad, device)
    if len(Xs) < 30 or len(Xh) < 15:
        return [float("nan"), float("nan")]
    out = []
    for ys, yh in ((s1, h1), (s2, h2)):
        mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
        Xtr, Xte = (Xs - mu) / sd, (Xh - mu) / sd
        W = nn.Linear(Xtr.shape[1], int(max(ys.max(), yh.max())) + 1)
        opt = torch.optim.Adam(W.parameters(), lr=1e-2, weight_decay=1e-3)
        Xt, yt = torch.tensor(Xtr).float(), torch.tensor(ys).long()
        for _ in range(300):
            opt.zero_grad(); F.cross_entropy(W(Xt), yt).backward(); opt.step()
        with torch.no_grad():
            pred = W(torch.tensor(Xte).float()).argmax(1).numpy()
        out.append(round(float((pred == yh).mean()), 3))
    return out


@torch.no_grad()
def eval_first_target(m, streams, pad, device, bs=8):
    """zero-shot accuracy at the FIRST target-use (both cues seen, no target evidence yet). joint
    is the PAIRED conjunction (both factors right on the same step), not f1*f2."""
    m.eval()
    first = lambda mt: (mt["used"] == TARGET and mt["n_tg"] == 0
                        and mt["n_c1"] >= 1 and mt["n_c2"] >= 1)
    c1 = c2 = both = n = 0
    for i in range(0, len(streams), bs):
        chunk = streams[i:i + bs]
        x, att = _pad_batch(chunk, pad, device)
        h = m(x, att)
        for r, s in enumerate(chunk):
            for ap, mt in zip(s["act_pos"], s["meta"]):
                if first(mt):
                    l1, l2 = m.factor_logits(h[r, ap])
                    ok1 = l1.argmax().item() == mt["f1"]
                    ok2 = l2.argmax().item() == mt["f2"]
                    c1 += int(ok1); c2 += int(ok2); both += int(ok1 and ok2); n += 1
    if n == 0:
        return dict(joint=float("nan"), f1=float("nan"), f2=float("nan"), n=0)
    return dict(joint=both / n, f1=c1 / n, f2=c2 / n, n=n)


def main():
    if "--smoke" in sys.argv:
        print("[lang_compgrid] smoke: tiny pt-factored on CPU")
        rep = train_cell("pt", "factored", 0, episodes=10, steps=6, batch=2, eval_every=3,
                         device="cpu")
        print({k: v for k, v in rep.items() if k != "curve"})
        print("[lang_compgrid] smoke OK")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    kw = {}
    for ev, k in (("LANGCG_EPISODES", "episodes"), ("LANGCG_STEPS", "steps"),
                  ("LANGCG_EVAL_EVERY", "eval_every"), ("LANGCG_BATCH", "batch")):
        if os.environ.get(ev):
            kw[k] = int(os.environ[ev])
    tag = os.environ.get("LANGCG_TAG", "")
    for spec in sys.argv[1:]:
        cell, seed = spec.rsplit(":", 1)
        sub, readout = cell.split("-")
        seed = int(seed)
        path = os.path.join(OUT_DIR, f"{cell}_s{seed}{tag}.json")
        if os.path.exists(path):
            print(f"[lang_compgrid] SKIP (done): {path}", flush=True)
            continue
        t0 = time.time()
        rep = train_cell(sub, readout, seed, **kw)
        rep.update(cell=cell, seed=seed, sub=sub, readout=readout, wall_s=round(time.time() - t0, 1))
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rep, f, indent=1)
        os.replace(tmp, path)
        print(f"[lang_compgrid] DONE {cell} s{seed}: seen {rep['seen_joint']:.3f} "
              f"HELD {rep['held_joint']:.3f} (f1 {rep['held_f1']:.2f}/f2 {rep['held_f2']:.2f}) "
              f"({rep['wall_s']}s)", flush=True)
    print("[lang_compgrid] ALL CELLS IN ARGLIST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
