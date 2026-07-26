"""FAIR pretrained test — 3-factor Lang-CompGrid with the LM-HEAD readout (2026-06-27).

The self-recheck (REVIEW §6e) retracted the "pretrained is a handicap" claim: Lang-CompGrid
(lang_compgrid3.py) bypassed the tied LM head with a fresh readout, didn't anchor tokens, and ran
at rich data — removing exactly the mechanisms behind LangLatentGrid's pretrained win. THIS restores
them, so the pretrained-vs-scratch comparison on the compositional held-out is finally fair:
  * readout = the TIED GPT-2 LM HEAD (next-token CE on outcome tokens), as in proto/langgrid.py;
  * new cell/action/outcome tokens INITIALIZED AT word embeddings (anchored);
  * LOW-DATA regime (default 40 eps) — where the §6b pretrained advantage actually appeared.

Question: at low data on the 3-factor compositional held-out, does a PRETRAINED LLM compose (and
beat scratch) — i.e. does the in-context machinery read through the LM head provide a
sample-efficiency / composition advantage that the fresh-readout design hid? Run on diag (full
pairwise scaffold; composition achievable) and pair (broken (0,0) coverage). cells/actions are
anchored at their natural words; factor-value tokens at distinct color/number/direction words
(anchoring is secondary per §6b — the LM-head readout is the load-bearing restoration).

Outcome tokens are emitted AUTOREGRESSIVELY through the LM head: [..action][f1][f2][f3]; at a
first-target-use we read the LM-head logits restricted to each factor's token group (f_k read at
the position before its token), joint = all 3 correct. Same world/split/first-target metric as
disentangle3 / lang_compgrid3.

  python proto/lang_compgrid3_lmhead.py pt-diag:0 sc-pair:1 ...     (resumable JSONs)
  python proto/lang_compgrid3_lmhead.py --smoke
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.compgrid3 import (ALL_COMBOS, CUES, F_SLICES, HELDOUT_SETS, N_FACTORS, NF,  # noqa
                             TARGET, collect_episodes)

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "lang_compgrid3_lmhead_results")
EPISODES, STEPS, MS = 40, 1500, 76          # LOW-data regime; 76-step cap fits GPT-2 ctx
# word anchors (real, distinct tokens) — cells, actions, and per-factor [none,a,b,c]
CELL_WORDS = ["ground", "wall", "apple", "door", "chest", "table"]
ACT_WORDS = ["left", "right", "forward", "use"]
FVAL_WORDS = [["off", "red", "green", "blue"],
              ["zero", "one", "two", "three"],
              ["none", "north", "south", "east"]]
GROUP_WORDS = [CELL_WORDS, ACT_WORDS] + FVAL_WORDS


def _anchor(wte, tok, word):
    return wte[tok.encode(" " + word)].mean(0)


def build_model(sub, seed, model_name="gpt2"):
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(model_name)
    torch.manual_seed(seed)
    model = (GPT2LMHeadModel.from_pretrained(model_name) if sub == "pt"
             else GPT2LMHeadModel(GPT2Config.from_pretrained(model_name)))
    base = model.config.vocab_size
    model.resize_token_embeddings(base + sum(len(g) for g in GROUP_WORDS))
    wte = model.get_input_embeddings().weight
    ids, o = {}, base
    keys = ["cell", "act"] + [f"f{k+1}" for k in range(N_FACTORS)]
    with torch.no_grad():
        for key, words in zip(keys, GROUP_WORDS):
            ids[key] = list(range(o, o + len(words)))
            for j, w in enumerate(words):                # anchor each new token at its word
                wte[o + j] = _anchor(wte[:base], tok, w)
            o += len(words)
    return model, tok, ids                               # full LM model (tied head kept)


def stream_episode(ep, ids):
    """[9 ego cells][action][f1][f2][f3] per step; mask=1 on the 3 outcome tokens (LM-head loss),
    meta records act_pos and the 3 outcome-token positions for the first-target readout."""
    seq, mask, meta = [], [], []
    for s in ep:
        seq += [ids["cell"][int(v)] for v in s["grid"].ravel()]; mask += [0] * 9
        act_pos = len(seq)
        seq.append(ids["act"][int(s["action"])]); mask.append(0)
        o = s["outcome"]; fpos = []
        for k in range(N_FACTORS):
            blk = o[F_SLICES[k]]
            v = (int(np.argmax(blk)) + 1) if blk.any() else 0
            fpos.append(len(seq)); seq.append(ids[f"f{k+1}"][v]); mask.append(1)
        meta.append(dict(used=int(s["used"]), f1=int(s["f1"]), f2=int(s["f2"]), f3=int(s["f3"]),
                         n_c1=int(s["n_prior_cue1"]), n_c2=int(s["n_prior_cue2"]),
                         n_c3=int(s["n_prior_cue3"]), n_tg=int(s["n_prior_target"]),
                         act_pos=act_pos, fpos=fpos))
    return dict(ids=seq[:MS * 13], mask=mask[:MS * 13],
                meta=[m for m in meta if m["fpos"][-1] < MS * 13])


def _pad(streams, pad, device):
    mx = max(len(s["ids"]) for s in streams)
    x = torch.full((len(streams), mx), pad, dtype=torch.long)
    att = torch.zeros((len(streams), mx), dtype=torch.long)
    for r, s in enumerate(streams):
        x[r, :len(s["ids"])] = torch.tensor(s["ids"]); att[r, :len(s["ids"])] = 1
    return x.to(device), att.to(device)


def train_cell(sub, heldset, seed, episodes=EPISODES, steps=STEPS, batch=8, lr=5e-5,
               model_name="gpt2", eval_every=300, device=None, none_weight=1.0):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, ids = build_model(sub, seed, model_name); model.to(device)
    pad = tok.eos_token_id
    heldout = HELDOUT_SETS[heldset]
    seen = [c for c in ALL_COMBOS if c not in heldout]
    tr = [stream_episode(e, ids) for e in collect_episodes(seen, n_episodes=episodes, seed=seed, max_steps=MS)]
    ts = [stream_episode(e, ids) for e in collect_episodes(seen, n_episodes=max(60, episodes), seed=1000 + seed, max_steps=MS)]
    th = [stream_episode(e, ids) for e in collect_episodes(heldout, n_episodes=max(60, episodes), seed=2000 + seed, max_steps=MS)]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda"
                else torch.autocast("cpu", enabled=False))
    rng = np.random.default_rng(seed)
    none_ids = torch.tensor([ids[f"f{k+1}"][0] for k in range(N_FACTORS)], device=device)  # the 3 "none" tokens
    curve, t0 = [], time.time()
    model.train()
    for it in range(steps):
        bs = [tr[i] for i in rng.integers(0, len(tr), batch)]
        x, att = _pad(bs, pad, device)
        m = torch.zeros_like(x)
        for r, s in enumerate(bs):
            m[r, :len(s["mask"])] = torch.tensor(s["mask"], device=device)
        with autocast:
            logits = model(input_ids=x, attention_mask=att).logits[:, :-1]
            tgt, tm = x[:, 1:], m[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                 reduction="none").reshape(tgt.shape)
            w = (tm == 1).float()
            if none_weight != 1.0:                        # downweight the dominant "none" class so
                is_none = torch.isin(tgt, none_ids)       # scratch can't trivially collapse to it
                w = w * torch.where(is_none, none_weight, 1.0)
            loss = (ce * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (it + 1) % eval_every == 0 or it == steps - 1:
            sj = eval_first_target(model, ts, ids, pad, device)
            hj = eval_first_target(model, th, ids, pad, device)
            curve.append(dict(step=it + 1, seen_joint=sj["joint"], held_joint=hj["joint"]))
            print(f"  [{sub}-{heldset} s{seed}] it {it+1}/{steps} loss {float(loss):.3f} "
                  f"seen {sj['joint']:.3f} HELD {hj['joint']:.3f} "
                  f"(f {'/'.join(f'{x:.2f}' for x in hj['fk'])}) [{time.time()-t0:.0f}s]", flush=True)
            model.train()
    sj = eval_first_target(model, ts, ids, pad, device)
    hj = eval_first_target(model, th, ids, pad, device)
    return dict(seen_joint=sj["joint"], held_joint=hj["joint"], held_fk=hj["fk"],
                n_held=hj["n"], n_seen=sj["n"], chance_joint=round(1.0 / NF ** N_FACTORS, 4),
                curve=curve)


@torch.no_grad()
def eval_first_target(model, streams, ids, pad, device, bs=8):
    """zero-shot at first target-use, read via the LM head restricted to each factor's token group.
    f_k is read at the position BEFORE its outcome token (fpos[k]-1)."""
    model.eval()
    grp = [torch.tensor(ids[f"f{k+1}"], device=device) for k in range(N_FACTORS)]
    first = lambda mt: (mt["used"] == TARGET and mt["n_tg"] == 0 and mt["n_c1"] >= 1
                        and mt["n_c2"] >= 1 and mt["n_c3"] >= 1)
    ok_k = [0] * N_FACTORS; both = n = 0
    for i in range(0, len(streams), bs):
        chunk = streams[i:i + bs]
        x, att = _pad(chunk, pad, device)
        logits = model(input_ids=x, attention_mask=att).logits
        for r, s in enumerate(chunk):
            for mt in s["meta"]:
                if first(mt):
                    oks = []
                    for k in range(N_FACTORS):
                        lg = logits[r, mt["fpos"][k] - 1][grp[k]]    # restrict to factor-k tokens
                        pred = int(grp[k][lg.argmax()].item()) - ids[f"f{k+1}"][0]  # 0=none,1..3=val
                        oks.append(pred - 1 == mt[f"f{k+1}"])        # token idx 1 == value 0
                    for k in range(N_FACTORS):
                        ok_k[k] += int(oks[k])
                    both += int(all(oks)); n += 1
    if n == 0:
        return dict(joint=float("nan"), fk=[float("nan")] * N_FACTORS, n=0)
    return dict(joint=both / n, fk=[c / n for c in ok_k], n=n)


def main():
    if "--smoke" in sys.argv:
        print("[lmhead] smoke: tiny pt-diag on CPU")
        rep = train_cell("pt", "diag", 0, episodes=8, steps=4, batch=2, eval_every=2, device="cpu")
        print({k: v for k, v in rep.items() if k != "curve"})
        print("[lmhead] smoke OK")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    kw = {}
    for ev, k in (("LMH_EPISODES", "episodes"), ("LMH_STEPS", "steps"), ("LMH_LR", "lr_i"),
                  ("LMH_EVAL_EVERY", "eval_every")):
        if os.environ.get(ev):
            kw[k] = int(os.environ[ev]) if k != "lr_i" else None
    if os.environ.get("LMH_LR"):
        kw["lr"] = float(os.environ["LMH_LR"])
    if os.environ.get("LMH_NONE_WEIGHT"):
        kw["none_weight"] = float(os.environ["LMH_NONE_WEIGHT"])
    kw.pop("lr_i", None)
    tag = "_bal" if os.environ.get("LMH_NONE_WEIGHT") else ""
    tag += os.environ.get("LMH_TAG", "")
    for spec in sys.argv[1:]:
        cell, seed = spec.rsplit(":", 1)
        sub, heldset = cell.split("-")
        seed = int(seed)
        path = os.path.join(OUT_DIR, f"{cell}_s{seed}{tag}.json")
        if os.path.exists(path):
            print(f"[lmhead] SKIP (done): {path}", flush=True)
            continue
        t0 = time.time()
        rep = train_cell(sub, heldset, seed, **kw)
        rep.update(cell=cell, seed=seed, sub=sub, heldset=heldset, wall_s=round(time.time() - t0, 1))
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rep, f, indent=1)
        os.replace(tmp, path)
        print(f"[lmhead] DONE {cell} s{seed}: seen {rep['seen_joint']:.3f} "
              f"HELD {rep['held_joint']:.3f} ({rep['wall_s']}s)", flush=True)
    print("[lmhead] ALL CELLS IN ARGLIST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
