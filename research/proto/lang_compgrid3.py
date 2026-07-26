"""3-factor Lang-CompGrid — does the pretrained LLM's composition track held-out ORDER? (2026-06-27)

Merges the two session-4 threads at 3 factors:
  * 3-factor GRU ladder finding: monolithic composition is governed by held-out NOVELTY ORDER —
    `diag` (full pairwise scaffold) composes even monolithically (single 0.888); `pair` (broken
    (0,0) pairwise coverage) collapses the joint-head modes (single 0.276) while the per-factor
    readout stays robust (hard_slots 0.566).
  * Conjunction finding: a pretrained LLM substrate is decisive at low data.

THE QUESTION: does a pretrained LLM (attention as the inference) show the SAME held-out-order
dependence as the GRU — composing on `diag` but collapsing on `pair` unless given a factored
readout — or does its in-context machinery supply the per-factor robustness for free (compose on
BOTH)? Serializes CompGrid3 to token streams ([9 ego cells][action][f1][f2][f3]; factored outcome
= 3 in-stream evidence tokens) and runs {pt,sc} x {factored,joint} x {diag,pair}.

  python proto/lang_compgrid3.py pt-factored-diag:0 sc-joint-pair:1 ...   (resumable JSONs)
  python proto/lang_compgrid3.py --smoke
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

from proto.compgrid3 import (ALL_COMBOS, CUES, F_SLICES, HELDOUT_SETS, N_FACTORS, NF,  # noqa
                             TARGET, collect_episodes)

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "lang_compgrid3_results")
EPISODES, STEPS = 800, 3000
CELL_NAMES = ["empty", "wall", "cue1", "cue2", "cue3", "target"]
ACT_NAMES = ["left", "right", "forward", "use"]
FOUT_NAMES = [[f"f{k+1}none", f"f{k+1}a", f"f{k+1}b", f"f{k+1}c"] for k in range(N_FACTORS)]
GROUPS = [CELL_NAMES, ACT_NAMES] + FOUT_NAMES


def build_backbone(sub, seed, model_name="gpt2"):
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(model_name)
    torch.manual_seed(seed)
    model = (GPT2LMHeadModel.from_pretrained(model_name) if sub == "pt"
             else GPT2LMHeadModel(GPT2Config.from_pretrained(model_name)))
    base = model.config.vocab_size
    model.resize_token_embeddings(base + sum(len(g) for g in GROUPS))
    ids, o = {}, base
    keys = ["cell", "act"] + [f"f{k+1}" for k in range(N_FACTORS)]
    for key, group in zip(keys, GROUPS):
        ids[key] = list(range(o, o + len(group))); o += len(group)
    return model.transformer, tok, ids


class LangComp3Model(nn.Module):
    def __init__(self, sub, readout, seed, model_name="gpt2"):
        super().__init__()
        self.trunk, self.tok, self.ids = build_backbone(sub, seed, model_name)
        h = self.trunk.config.n_embd
        self.readout = readout
        if readout == "factored":
            self.heads = nn.ModuleList([nn.Linear(h, NF) for _ in range(N_FACTORS)])
        else:
            self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, N_FACTORS * NF))

    def factor_logits(self, h_act):
        if self.readout == "factored":
            return [hd(h_act) for hd in self.heads]
        out = self.head(h_act)
        return [out[..., F_SLICES[k]] for k in range(N_FACTORS)]

    def forward(self, input_ids, attention_mask):
        return self.trunk(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def stream_episode(ep, ids):
    seq, act_pos, meta = [], [], []
    for s in ep:
        seq += [ids["cell"][int(v)] for v in s["grid"].ravel()]
        act_pos.append(len(seq))
        seq.append(ids["act"][int(s["action"])])
        o = s["outcome"]
        fv = []
        for k in range(N_FACTORS):
            blk = o[F_SLICES[k]]
            v = (int(np.argmax(blk)) + 1) if blk.any() else 0
            fv.append(v); seq.append(ids[f"f{k+1}"][v])
        meta.append(dict(used=int(s["used"]), f1=int(s["f1"]), f2=int(s["f2"]), f3=int(s["f3"]),
                         n_c1=int(s["n_prior_cue1"]), n_c2=int(s["n_prior_cue2"]),
                         n_c3=int(s["n_prior_cue3"]), n_tg=int(s["n_prior_target"])))
    return dict(ids=seq, act_pos=act_pos, meta=meta)


def _pad(streams, pad, device):
    mx = max(len(s["ids"]) for s in streams)
    x = torch.full((len(streams), mx), pad, dtype=torch.long)
    att = torch.zeros((len(streams), mx), dtype=torch.long)
    for r, s in enumerate(streams):
        x[r, :len(s["ids"])] = torch.tensor(s["ids"]); att[r, :len(s["ids"])] = 1
    return x.to(device), att.to(device)


def train_cell(sub, readout, heldset, seed, episodes=EPISODES, steps=STEPS, batch=8, lr=5e-5,
               model_name="gpt2", eval_every=500, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = LangComp3Model(sub, readout, seed, model_name).to(device)
    pad = m.tok.eos_token_id
    heldout = HELDOUT_SETS[heldset]
    seen = [c for c in ALL_COMBOS if c not in heldout]
    # 13 tokens/step (9 ego cells + action + 3 outcome); cap episode length so the full stream fits
    # GPT-2's 1024-position context (76*13=988). Same world/split as the GRU ladder; only the
    # max_steps differs slightly (80->76), which does not affect the zero-shot first-target test.
    MS = 76
    tr = [stream_episode(e, m.ids) for e in collect_episodes(seen, n_episodes=episodes, seed=seed, max_steps=MS)]
    ts = [stream_episode(e, m.ids) for e in collect_episodes(seen, n_episodes=episodes // 3, seed=1000 + seed, max_steps=MS)]
    th = [stream_episode(e, m.ids) for e in collect_episodes(heldout, n_episodes=episodes // 3, seed=2000 + seed, max_steps=MS)]

    cue_used = lambda mt: tuple(mt["used"] == c for c in CUES)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda"
                else torch.autocast("cpu", enabled=False))
    rng = np.random.default_rng(seed)
    curve, t0 = [], time.time()
    m.train()
    for it in range(steps):
        bs = [tr[i] for i in rng.integers(0, len(tr), batch)]
        x, att = _pad(bs, pad, device)
        with autocast:
            h = m(x, att)
            rows, ys, masks = [], [[] for _ in range(N_FACTORS)], [[] for _ in range(N_FACTORS)]
            for r, s in enumerate(bs):
                for ap, mt in zip(s["act_pos"], s["meta"]):
                    sup = [mt["used"] == CUES[k] or mt["used"] == TARGET for k in range(N_FACTORS)]
                    if any(sup):
                        rows.append(h[r, ap])
                        for k in range(N_FACTORS):
                            ys[k].append(mt[f"f{k+1}"]); masks[k].append(sup[k])
            if not rows:                 # no supervised step in this batch -> skip
                continue
            H = torch.stack(rows)
            logits = m.factor_logits(H)
            loss = 0.0
            for k in range(N_FACTORS):
                mk = torch.tensor(masks[k], device=device)
                if mk.any():
                    yk = torch.tensor(ys[k], device=device)
                    loss = loss + F.cross_entropy(logits[k][mk], yk[mk])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if (it + 1) % eval_every == 0 or it == steps - 1:
            hj = eval_first_target(m, th, pad, device)
            sj = eval_first_target(m, ts, pad, device)
            curve.append(dict(step=it + 1, seen_joint=sj["joint"], held_joint=hj["joint"]))
            print(f"  [{sub}-{readout}-{heldset} s{seed}] it {it+1}/{steps} loss {float(loss):.3f} "
                  f"seen {sj['joint']:.3f} HELD {hj['joint']:.3f} "
                  f"(f {'/'.join(f'{x:.2f}' for x in hj['fk'])}) [{time.time()-t0:.0f}s]", flush=True)
            m.train()
    sj = eval_first_target(m, ts, pad, device)
    hj = eval_first_target(m, th, pad, device)
    return dict(seen_joint=sj["joint"], held_joint=hj["joint"], held_fk=hj["fk"],
                n_held=hj["n"], n_seen=sj["n"], chance_joint=round(1.0 / NF ** N_FACTORS, 4),
                curve=curve)


@torch.no_grad()
def eval_first_target(m, streams, pad, device, bs=8):
    m.eval()
    first = lambda mt: (mt["used"] == TARGET and mt["n_tg"] == 0 and mt["n_c1"] >= 1
                        and mt["n_c2"] >= 1 and mt["n_c3"] >= 1)
    ok_k = [0] * N_FACTORS; both = n = 0
    for i in range(0, len(streams), bs):
        chunk = streams[i:i + bs]
        x, att = _pad(chunk, pad, device)
        h = m(x, att)
        for r, s in enumerate(chunk):
            for ap, mt in zip(s["act_pos"], s["meta"]):
                if first(mt):
                    logits = m.factor_logits(h[r, ap])
                    oks = [logits[k].argmax().item() == mt[f"f{k+1}"] for k in range(N_FACTORS)]
                    for k in range(N_FACTORS):
                        ok_k[k] += int(oks[k])
                    both += int(all(oks)); n += 1
    if n == 0:
        return dict(joint=float("nan"), fk=[float("nan")] * N_FACTORS, n=0)
    return dict(joint=both / n, fk=[c / n for c in ok_k], n=n)


def main():
    if "--smoke" in sys.argv:
        print("[lang_compgrid3] smoke: tiny pt-factored-pair on CPU")
        rep = train_cell("pt", "factored", "pair", 0, episodes=10, steps=4, batch=2,
                         eval_every=2, device="cpu")
        print({k: v for k, v in rep.items() if k != "curve"})
        print("[lang_compgrid3] smoke OK")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    kw = {}
    for ev, k in (("LANGCG3_EPISODES", "episodes"), ("LANGCG3_STEPS", "steps"),
                  ("LANGCG3_EVAL_EVERY", "eval_every"), ("LANGCG3_BATCH", "batch")):
        if os.environ.get(ev):
            kw[k] = int(os.environ[ev])
    if os.environ.get("LANGCG3_LR"):
        kw["lr"] = float(os.environ["LANGCG3_LR"])
    for spec in sys.argv[1:]:
        cell, seed = spec.rsplit(":", 1)
        sub, readout, heldset = cell.split("-")
        seed = int(seed)
        path = os.path.join(OUT_DIR, f"{cell}_s{seed}.json")
        if os.path.exists(path):
            print(f"[lang_compgrid3] SKIP (done): {path}", flush=True)
            continue
        t0 = time.time()
        rep = train_cell(sub, readout, heldset, seed, **kw)
        rep.update(cell=cell, seed=seed, sub=sub, readout=readout, heldset=heldset,
                   wall_s=round(time.time() - t0, 1))
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rep, f, indent=1)
        os.replace(tmp, path)
        print(f"[lang_compgrid3] DONE {cell} s{seed}: seen {rep['seen_joint']:.3f} "
              f"HELD {rep['held_joint']:.3f} ({rep['wall_s']}s)", flush=True)
    print("[lang_compgrid3] ALL CELLS IN ARGLIST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
