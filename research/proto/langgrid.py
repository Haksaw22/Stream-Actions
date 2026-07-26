"""LangLatentGrid — the CONJUNCTION experiment (first run of the project's actual thesis, 2026-06-11).

Every prior "transfer REJECTED" verdict came from experiments that tested a crippled half of the
mechanism (GPT-2 blocks without word embeddings; word embeddings without pretrained dynamics).
This is the first experiment where all three pillars run TOGETHER, in the confound-free
partial-observability regime of proto/latentgrid.py (item 6):

  Pillar 1  a PRETRAINED LLM (full weights: dynamics + embeddings, GPT-2 124M) is the substrate;
  Pillar 3  env/action/outcome tokens are NEW tokens appended to the vocab, INITIALIZED AT the
            word embeddings of their English names (weight-tied: readable AND emittable);
  Pillar 2  a DESCRIPTIVE LANGUAGE SCAFFOLD (English sentences naming what happened) is mixed
            into training streams early and FADED on schedule; evaluation is language-free.

World -> token stream. Each LatentGrid step serializes as
      [9 ego-view cell tokens][action token][outcome token]
so step t's outcome token sits in-stream before step t+1 — exactly the evidence channel the
recurrent substrate used (prev_outcome), but in token space. The hidden per-episode mode
(eat/open/attack/loot) is provably absent from the observation (latentgrid.py); the model must
INFER it from earlier (use -> outcome) evidence to predict use-outcomes.

Scaffold: with probability p (1 -> 0 over the first 60% of training for 'fade'; 1 for 'keep';
0 for 'none'), each use-with-outcome step is followed by an English sentence naming the outcome
in words ("you use the target and eat fresh bread."), with LM loss on those positions. The
outcome tokens are anchored at exactly the verbs those sentences use — the language pathway is
how word semantics could matter (which the single-step toys could not test even in principle).

Conditions (cells = sub-init-scaf):
  sub  : pt (pretrained gpt2) | sc (same architecture, random init; 'anchored' then anchors at
         the scratch model's OWN random wte rows — same mechanism, no pretrained geometry)
  init : anchor (at word-embedding of the token's name) | rand (random direction, SAME norm as
         the matching anchor — the scale lesson from run_anchor_matched) | shuf (anchors
         DERANGED within each token group — kills semantics, keeps geometry/scale)
  scaf : none | fade | keep

Primary metrics (all on held-out episodes, language-free):
  use_post / use_pre   model's argmax outcome prediction at use-on-target steps, after vs
                       before the episode's first evidence (chance 0.25)
  belief_post / _pre   mode decoded from the hidden state at action positions (episode-split
                       linear probe, grouped_probe) — the item-6 belief metric
  curve                use_post at checkpoints (sample efficiency)

  python proto/langgrid.py pt-anchor-fade:0 sc-rand-none:0 ...      (per-cell resumable JSONs)
  python proto/langgrid.py --smoke                                  (tiny local CPU check)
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

from proto.latentgrid import MODES, N_ACTIONS, collect_episodes  # noqa: E402
from proto.recurrent_probe import grouped_probe  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "langgrid_results")

# ---- new-token schema (names double as anchor words) --------------------------------------
CELL_WORDS = ["empty", "wall", "target"]                  # ego-view cell types (ids 0..2)
ACT_WORDS = ["left", "right", "forward", "use"]           # actions (ids 0..3)
OUT_WORDS = ["nothing", "eat", "open", "attack", "loot"]  # outcome: none + 4 modes
SCAFFOLD = {                                              # mode -> sentence naming the outcome
    0: " you use the target and eat fresh bread.",
    1: " you use the target and open a wooden door.",
    2: " you use the target and attack the monster.",
    3: " you use the target and loot a treasure chest.",
}
GROUPS = [CELL_WORDS, ACT_WORDS, OUT_WORDS]


def _anchor_vec(wte: torch.Tensor, tok, word: str) -> torch.Tensor:
    ids = tok.encode(" " + word)
    return wte[ids].mean(0)


def build_model(sub: str, init: str, seed: int, model_name: str = "gpt2"):
    """-> (model, tok, base_vocab, id maps). New tokens appended after the base vocab."""
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(model_name)
    torch.manual_seed(seed)
    if sub == "pt":
        model = GPT2LMHeadModel.from_pretrained(model_name)
    else:
        model = GPT2LMHeadModel(GPT2Config.from_pretrained(model_name))   # same arch, random
    base = model.config.vocab_size
    n_new = sum(len(g) for g in GROUPS)
    model.resize_token_embeddings(base + n_new)            # weight-tied: in == out rows

    wte = model.get_input_embeddings().weight
    rng = np.random.default_rng(10_000 + seed)
    with torch.no_grad():
        offset = base
        for group in GROUPS:
            anchors = torch.stack([_anchor_vec(wte[:base], tok, w) for w in group])
            if init == "anchor":
                rows = anchors
            elif init == "rand":                            # random direction, matched norm
                g = torch.tensor(rng.standard_normal(anchors.shape), dtype=anchors.dtype)
                rows = g / g.norm(dim=1, keepdim=True) * anchors.norm(dim=1, keepdim=True)
            elif init == "shuf":                            # derangement within the group
                n = len(group)
                while True:
                    p = rng.permutation(n)
                    if not np.any(p == np.arange(n)):
                        break
                rows = anchors[torch.tensor(p)]
            else:
                raise ValueError(init)
            wte[offset:offset + len(group)] = rows
            offset += len(group)

    ids = {}
    o = base
    ids["cell"] = list(range(o, o + len(CELL_WORDS))); o += len(CELL_WORDS)
    ids["act"] = list(range(o, o + len(ACT_WORDS))); o += len(ACT_WORDS)
    ids["out"] = list(range(o, o + len(OUT_WORDS))); o += len(OUT_WORDS)
    return model, tok, base, ids


# ---- episode -> token stream ----------------------------------------------------------------
def streams_from_episodes(episodes, ids, tok, p_scaffold_fn=None, rng=None, max_len=1024):
    """-> list of dicts: input_ids, loss_mask ('out'=1, scaffold text=2, else 0), plus per-
    outcome-position metadata (mode, n_prior, is_use_target, act_pos) for the probes."""
    out_streams = []
    cache = {m: tok.encode(SCAFFOLD[m]) for m in range(len(MODES))}
    for ep in episodes:
        seq, mask, meta = [], [], []
        for s in ep:
            cells = [ids["cell"][int(v)] for v in s["grid"].ravel()]
            seq += cells; mask += [0] * len(cells)
            act_pos = len(seq)
            seq.append(ids["act"][int(s["action"])]); mask.append(0)
            o = s["outcome"]
            out_id = ids["out"][int(np.argmax(o)) + 1] if o.sum() > 0 else ids["out"][0]
            meta.append(dict(pos=len(seq), act_pos=act_pos, mode=int(s["mode"]),
                             n_prior=int(s["n_prior_uses"]),
                             use_target=bool(o.sum() > 0)))
            seq.append(out_id); mask.append(1)
            if o.sum() > 0 and p_scaffold_fn is not None and rng is not None:
                if rng.random() < p_scaffold_fn():
                    text = cache[int(s["mode"])]
                    seq += text; mask += [2] * len(text)
        out_streams.append(dict(ids=seq[:max_len], mask=mask[:max_len],
                                meta=[m for m in meta if m["pos"] < max_len - 1]))
    return out_streams


def _batchify(streams, batch, rng, pad_id):
    idx = rng.integers(0, len(streams), batch)
    mx = max(len(streams[i]["ids"]) for i in idx)
    x = torch.full((batch, mx), pad_id, dtype=torch.long)
    m = torch.zeros((batch, mx), dtype=torch.long)
    att = torch.zeros((batch, mx), dtype=torch.long)
    for r, i in enumerate(idx):
        s = streams[i]
        x[r, :len(s["ids"])] = torch.tensor(s["ids"])
        m[r, :len(s["mask"])] = torch.tensor(s["mask"])
        att[r, :len(s["ids"])] = 1
    return x, m, att


# ---- train + eval ----------------------------------------------------------------------------
def train_cell(sub, init, scaf, seed, episodes=400, steps=2000, batch=8, lr=5e-5,
               model_name="gpt2", eval_every=500, device=None, test_episodes=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, base, ids = build_model(sub, init, seed, model_name)
    model.to(device)

    train_eps = collect_episodes(n_episodes=episodes, seed=seed, epsilon=0.25)
    test_eps = collect_episodes(n_episodes=test_episodes or max(120, episodes // 3),
                                seed=7000 + seed, epsilon=0.25)
    rng = np.random.default_rng(seed)

    step_box = {"i": 0}
    if scaf == "none":
        p_fn = lambda: 0.0
    elif scaf == "keep":
        p_fn = lambda: 1.0
    else:                                              # fade: 1 -> 0 over first 60% of steps
        p_fn = lambda: max(0.0, 1.0 - step_box["i"] / (0.6 * steps))

    test_streams = streams_from_episodes(test_eps, ids, tok)        # language-free, fixed
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device == "cuda" else torch.autocast("cpu", enabled=False))
    curve = []
    model.train()
    t0 = time.time()
    for it in range(steps):
        step_box["i"] = it
        # re-serialize a fresh batch each step so the fade schedule applies per-batch
        bi = rng.integers(0, len(train_eps), batch)
        bstreams = streams_from_episodes([train_eps[i] for i in bi], ids, tok,
                                         p_scaffold_fn=p_fn, rng=rng)
        mx = max(len(s["ids"]) for s in bstreams)
        x = torch.full((batch, mx), tok.eos_token_id, dtype=torch.long)
        m = torch.zeros((batch, mx), dtype=torch.long)
        att = torch.zeros((batch, mx), dtype=torch.long)
        for r, s in enumerate(bstreams):
            x[r, :len(s["ids"])] = torch.tensor(s["ids"])
            m[r, :len(s["mask"])] = torch.tensor(s["mask"])
            att[r, :len(s["ids"])] = 1
        x, m, att = x.to(device), m.to(device), att.to(device)
        with autocast:
            logits = model(input_ids=x, attention_mask=att).logits[:, :-1]
            tgt = x[:, 1:]
            tm = m[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                 reduction="none").reshape(tgt.shape)
            out_loss = (ce * (tm == 1)).sum() / (tm == 1).sum().clamp(min=1)
            txt_n = (tm == 2).sum()
            txt_loss = (ce * (tm == 2)).sum() / txt_n.clamp(min=1)
            loss = out_loss + (txt_loss if txt_n > 0 else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (it + 1) % eval_every == 0 or it == steps - 1:
            acc = quick_use_acc(model, test_streams, ids, device)
            curve.append(dict(step=it + 1, **acc))
            print(f"  [{sub}-{init}-{scaf} s{seed}] it {it+1}/{steps} out_loss "
                  f"{float(out_loss):.3f} use_post {acc['use_post']:.3f} "
                  f"(pre {acc['use_pre']:.3f}) [{time.time()-t0:.0f}s]", flush=True)
            model.train()
    rep = full_probe(model, test_streams, ids, device, seed)
    rep["curve"] = curve
    return rep


@torch.no_grad()
def _eval_pass(model, streams, ids, device, want_hidden=False, bs=8):
    """-> per-outcome-position records (pred over outcome ids, mode, n_prior, use_target)."""
    model.eval()
    out_ids = torch.tensor(ids["out"], device=device)
    recs, hs = [], []
    for i in range(0, len(streams), bs):
        chunk = streams[i:i + bs]
        mx = max(len(s["ids"]) for s in chunk)
        x = torch.full((len(chunk), mx), 50256, dtype=torch.long)
        att = torch.zeros((len(chunk), mx), dtype=torch.long)
        for r, s in enumerate(chunk):
            x[r, :len(s["ids"])] = torch.tensor(s["ids"]); att[r, :len(s["ids"])] = 1
        x, att = x.to(device), att.to(device)
        out = model(input_ids=x, attention_mask=att, output_hidden_states=want_hidden)
        for r, s in enumerate(chunk):
            for mt in s["meta"]:
                # logits at the position BEFORE the outcome token (i.e. at the action token)
                lg = out.logits[r, mt["pos"] - 1]
                pred = int(out_ids[lg[out_ids].argmax()].item())
                rec = dict(ep=i + r, pred=pred, mode=mt["mode"], n_prior=mt["n_prior"],
                           use_target=mt["use_target"])
                recs.append(rec)
                if want_hidden:
                    hs.append(out.hidden_states[-1][r, mt["act_pos"]].float().cpu().numpy())
    return recs, (np.stack(hs) if hs else None)


def quick_use_acc(model, streams, ids, device):
    recs, _ = _eval_pass(model, streams, ids, device)
    use = [r for r in recs if r["use_target"]]
    pre = [r for r in use if r["n_prior"] == 0]
    post = [r for r in use if r["n_prior"] >= 1]
    hit = lambda rs: (np.mean([r["pred"] == ids["out"][r["mode"] + 1] for r in rs])
                      if rs else float("nan"))
    return dict(use_pre=float(hit(pre)), use_post=float(hit(post)),
                n_pre=len(pre), n_post=len(post))


def full_probe(model, streams, ids, device, seed):
    recs, H = _eval_pass(model, streams, ids, device, want_hidden=True)
    acc = quick_use_acc(model, streams, ids, device)
    ep = np.array([r["ep"] for r in recs])
    mode = np.array([r["mode"] for r in recs])
    n_prior = np.array([r["n_prior"] for r in recs])
    pre, post = n_prior == 0, n_prior >= 1
    bp = lambda mask: (grouped_probe(H[mask], mode[mask], ep[mask], seed)
                       if mask.sum() > 60 else float("nan"))
    return dict(**acc, belief_pre=float(bp(pre)), belief_post=float(bp(post)),
                chance=0.25, n_eval_positions=len(recs))


# ---- CLI -------------------------------------------------------------------------------------
def main():
    if "--smoke" in sys.argv:
        print("[langgrid] smoke: tiny pt-anchor-fade on CPU")
        rep = train_cell("pt", "anchor", "fade", seed=0, episodes=12, steps=6, batch=2,
                         eval_every=3, device="cpu", test_episodes=8)
        print(json.dumps({k: v for k, v in rep.items() if k != "curve"}, indent=1))
        print("[langgrid] smoke OK")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    # regime overrides via env (e.g. the low-data sample-efficiency regime where priors bite):
    #   LANGGRID_EPISODES=25 LANGGRID_STEPS=600 LANGGRID_EVAL_EVERY=50 LANGGRID_TAG=_low
    kw = {}
    if os.environ.get("LANGGRID_EPISODES"):
        kw["episodes"] = int(os.environ["LANGGRID_EPISODES"])
    if os.environ.get("LANGGRID_STEPS"):
        kw["steps"] = int(os.environ["LANGGRID_STEPS"])
    if os.environ.get("LANGGRID_EVAL_EVERY"):
        kw["eval_every"] = int(os.environ["LANGGRID_EVAL_EVERY"])
    tag = os.environ.get("LANGGRID_TAG", "")
    for spec in sys.argv[1:]:
        cell, seed = spec.rsplit(":", 1)
        sub, init, scaf = cell.split("-")
        seed = int(seed)
        path = os.path.join(OUT_DIR, f"{cell}_s{seed}{tag}.json")
        if os.path.exists(path):
            print(f"[langgrid] SKIP (done): {path}", flush=True)
            continue
        t0 = time.time()
        rep = train_cell(sub, init, scaf, seed, **kw)
        rep.update(kw)
        rep.update(cell=cell, seed=seed, wall_s=round(time.time() - t0, 1))
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rep, f, indent=1)
        os.replace(tmp, path)
        print(f"[langgrid] DONE {cell} s{seed}: use_post {rep['use_post']:.3f} "
              f"(pre {rep['use_pre']:.3f}) belief_post {rep['belief_post']:.3f} "
              f"({rep['wall_s']}s)", flush=True)
    print("[langgrid] ALL CELLS IN ARGLIST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
