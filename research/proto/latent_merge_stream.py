"""Latent-merge agent v3 — the STREAMING obs/action <-> frozen-LLM-latent hybrid (2026-06-29).

WHY (author's redirection, end of session 8): v1 (latent_merge.py) proved a FROZEN pretrained LLM's
dispositions SURFACE through a grounded merged latent (avoid-lava / eat-when-hungry, scene-sensitive;
scratch flat) but are REACTIVE/LOCAL — each decision is a fresh single-frame prompt with NO memory,
so the agent cannot navigate to food it saw earlier or foresee starvation, and survival = random.
v2's explicit world-model + imagine-and-judge MPC is DEPRECATED ("LLMs don't have world models but
still operate fine; anticipation should be IMPLICIT in the running latent / emergent").

THE NECESSITY = handle the FLOW of incoming observation data: continuously MERGE the obs stream into
the LLM's RUNNING latent, interleave the emitted actions, carry recurrent state. Anticipation
(navigate, foresee) should emerge IMPLICITLY from the running latent — no explicit WM, no MPC.

ARCHITECTURE (this file; toy-scale on LivingGrid; ports to MC):
  Keep v1's primitives UNCHANGED — the learned PerceptionProjector (obs -> K soft tokens in the
  frozen GPT-2 embedding space) + the self-supervised CAPTION grounding (perc tokens decode a plain-
  language scene caption through the frozen LM head; aligns obs to the LLM's concepts; NO behaviour,
  NO reward). The ONLY change: at ROLLOUT, instead of resetting each step, we STREAM one growing
  interleaved sequence

      [perc_0][" i should"][act_0] [perc_1][" i should"][act_1] [perc_2]...   (one episode)

  through the frozen LLM with a KV-CACHE. The KV-cache IS the recurrent carry / running latent: the
  action at step t is the frozen LLM's next-token disposition over action-words AFTER the cue,
  conditioned on the ENTIRE history (so it is no longer local — it can integrate "food was to my
  left 3 steps ago, I'm now hungry"). Only the projector ever trained; the LLM is frozen; the action
  is READ, never trained (no reward, no BC, no value, no imagine-and-judge).

FALSIFIER (load-bearing): a SCRATCH GPT-2 (identical projector + identical grounding + identical
streaming). The headline is an internal 2x2 -- {pretrained, scratch} x {stream, single-frame=v1} --
plus forager + random, ALL at one horizon. If streaming lifts the PRETRAINED agent's survival above
its own single-frame self AND above the scratch-streaming control, the running latent surfaces a
TEMPORALLY-INTEGRATED disposition that is the pretrained LLM's, not the projector's.

Context note: GPT-2 ctx = 1024 absolute positions. Per step the stream costs ~(K + cue + 1) tokens,
so a full episode must fit (K=4, cue=2 -> ~7/step -> ~140 steps). We cap the eval HORIZON to fit and
run every arm at the same horizon (a fair internal comparison). Design-2 (a compressed recurrent
latent that removes this wall) is the next step if streaming helps.

  python proto/latent_merge_stream.py --smoke
  python proto/latent_merge_stream.py pt|sc [--steps N --rollouts M --k 4 --horizon 140 --temp T]
  python proto/latent_merge_stream.py summarize         (load pt.json + sc.json -> 2x2 table)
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

from proto.livinggrid import (APPLE, EMPTY, LAVA, LivingGrid, MAXH, N_ACTIONS, N_OBJ, WALL,  # noqa
                              TURN_L, TURN_R, FORWARD, USE, collect_demos)
from proto.latent_merge import ACTION_WORDS, CELL_WORD, CUE, caption  # KEEP v1's primitives  # noqa

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "latent_merge_stream_results")
DEFAULT_K = 4          # soft perception tokens per frame (v1 used 8; reduced for the ctx budget)
DEFAULT_HORIZON = 140  # eval episode cap so a full stream fits GPT-2's 1024 ctx (see header)
GPT2_CTX = 1024


# ---- the merge + grounding primitive (v1, parameterized by k) --------------------------------
class StreamProjector(nn.Module):
    """raw obs (one-hot ego grid + 2 state scalars) -> k soft tokens in the LLM embedding space.
    Identical to v1's PerceptionProjector but with a configurable token count k."""
    def __init__(self, n_embd: int, k: int, hidden: int = 256):
        super().__init__()
        self.k = k
        self.n_embd = n_embd
        self.net = nn.Sequential(nn.Linear(9 * N_OBJ + 2, hidden), nn.GELU(),
                                 nn.Linear(hidden, k * n_embd))

    def forward(self, grid, state):  # grid [B,3,3] long, state [B,2]
        oh = F.one_hot(grid.reshape(grid.shape[0], 9), N_OBJ).float().reshape(grid.shape[0], -1)
        x = torch.cat([oh, state], -1)
        return self.net(x).reshape(grid.shape[0], self.k, self.n_embd)


class StreamAgent(nn.Module):
    """Frozen GPT-2 + learned projector. Same as v1's LatentMergeAgent (per-frame caption grounding
    + single-frame action read) but k-configurable, plus the streaming-rollout helpers below."""
    def __init__(self, sub: str = "pt", model_name: str = "gpt2", k: int = DEFAULT_K, seed: int = 0):
        super().__init__()
        from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
        torch.manual_seed(seed)
        self.k = k
        self.tok = GPT2TokenizerFast.from_pretrained(model_name)
        self.lm = (GPT2LMHeadModel.from_pretrained(model_name) if sub == "pt"
                   else GPT2LMHeadModel(GPT2Config.from_pretrained(model_name)))
        for p in self.lm.parameters():            # FROZEN — behaviour must come from the LLM as-is
            p.requires_grad_(False)
        assert all(not p.requires_grad for p in self.lm.parameters()), "LLM must be frozen"
        self.proj = StreamProjector(self.lm.config.n_embd, k)   # the ONLY trained params
        self.wte = self.lm.get_input_embeddings()
        self.act_ids = [self.tok.encode(ACTION_WORDS[a])[0] for a in range(N_ACTIONS)]
        self.cue_ids = self.tok.encode(CUE)

    def _embed_ids(self, ids, B, device):
        return self.wte(torch.tensor(ids, device=device)).unsqueeze(0).expand(B, -1, -1)

    # --- grounding (self-supervised, per-frame; identical objective to v1) ---
    def ground_loss(self, grid, state, cap_ids, cap_mask):
        perc = self.proj(grid, state)                              # [B,k,h]
        inp = torch.cat([perc, self.wte(cap_ids)], 1)
        out = self.lm(inputs_embeds=inp).logits                   # [B,k+L,V]
        logits = out[:, self.k - 1:-1]                            # predict cap token t from k-1+t
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cap_ids.reshape(-1),
                             reduction="none").reshape(cap_ids.shape)
        return (ce * cap_mask).sum() / cap_mask.sum().clamp(min=1)

    @torch.no_grad()
    def act_single(self, grid, state, temperature=1.0, rng=None):
        """v1 single-frame action read (the memoryless baseline arm)."""
        B, device = grid.shape[0], grid.device
        inp = torch.cat([self.proj(grid, state), self._embed_ids(self.cue_ids, B, device)], 1)
        last = self.lm(inputs_embeds=inp).logits[:, -1]
        act_logits = last[:, torch.tensor(self.act_ids, device=device)]
        if rng is None:
            return act_logits.argmax(-1)
        p = torch.softmax(act_logits / temperature, -1).cpu().numpy()
        return np.array([rng.choice(N_ACTIONS, p=pi / pi.sum()) for pi in p])


# ---- per-frame grounding training (projector only; no behaviour, no reward) -------------------
def _stack_caps(agent, eps, device, maxlen=24):
    caps = [caption(s["grid"], s["state"]) for e in eps for s in e]
    ids = [agent.tok.encode(c)[:maxlen] for c in caps]
    L = max(len(i) for i in ids)
    arr = np.full((len(ids), L), agent.tok.eos_token_id, np.int64)
    m = np.zeros((len(ids), L), np.float32)
    for i, x in enumerate(ids):
        arr[i, :len(x)] = x
        m[i, :len(x)] = 1.0
    return torch.tensor(arr, device=device), torch.tensor(m, device=device)


def train_grounding(agent, eps, steps=800, batch=32, lr=3e-4, device="cpu"):
    grids = torch.tensor(np.stack([s["grid"] for e in eps for s in e]), device=device)
    states = torch.tensor(np.stack([s["state"] for e in eps for s in e]), device=device)
    cap_ids, cap_mask = _stack_caps(agent, eps, device)
    opt = torch.optim.Adam(agent.proj.parameters(), lr=lr)       # ONLY the projector
    rng = np.random.default_rng(0)
    n = grids.shape[0]
    agent.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        loss = agent.ground_loss(grids[b], states[b], cap_ids[b], cap_mask[b])
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 200 == 0:
            print(f"  ground[{it+1}/{steps}] caption-CE {float(loss):.3f}", flush=True)
    agent.eval()
    return agent


# ---- predictive-coding STREAMED grounding (the soft-merge fix; self-supervised, no reward/BC) -
# The per-frame grounding above makes each soft frame decode its OWN caption in isolation, so the
# soft tokens are NOT legible as a running STREAM (session-9: soft-merge stays at the floor while
# legible-text reaches 30). Here we additionally ground the projector on STREAMED windows with a
# NEXT-SCENE prediction objective: from the running latent over [perc_0][act_0]...[perc_{L-1}]
# [act_{L-1}] (pure soft tokens + teacher-forced mixed-policy actions = the rollout history format)
# predict caption(obs_L) — the scene the agent is ABOUT to see given its history + last action.
# This forces the soft tokens to carry coherent, forward-PREDICTIVE temporal structure (anticipation
# implicit in the running latent). Targets are future OBSERVATIONS (captions), never actions/returns
# -> not BC, not reward; actions are inputs only. Only the projector trains; the LM stays frozen.
PRED_CUE = " i see"                            # [history] i see [next-scene caption]


def _pad_cap_strings(tok, strings, device, maxlen=16):
    ids = [tok.encode(c)[:maxlen] for c in strings]
    L = max(len(i) for i in ids)
    arr = np.full((len(ids), L), tok.eos_token_id, np.int64)
    m = np.zeros((len(ids), L), np.float32)
    for i, x in enumerate(ids):
        arr[i, :len(x)] = x; m[i, :len(x)] = 1.0
    return torch.tensor(arr, device=device), torch.tensor(m, device=device)


def _streamed_pred_loss(agent, long_eps, batch, L, pred_cue_ids, rng, device):
    """Next-scene-caption prediction from an L-step soft+action history (the anticipation objective)."""
    k = agent.k
    Gs, Ss, As, capL = [], [], [], []
    for _ in range(batch):
        e = long_eps[rng.integers(len(long_eps))]
        t0 = rng.integers(0, len(e) - L)               # window [t0, t0+L); target = scene t0+L
        win = e[t0:t0 + L]
        Gs.append(np.stack([s["grid"] for s in win])); Ss.append(np.stack([s["state"] for s in win]))
        As.append([int(s["action"]) for s in win]); capL.append(caption(e[t0 + L]["grid"], e[t0 + L]["state"]))
    G = torch.tensor(np.stack(Gs), device=device); S = torch.tensor(np.stack(Ss), device=device)
    B, h = G.shape[0], agent.lm.config.n_embd
    perc = agent.proj(G.reshape(B * L, 3, 3), S.reshape(B * L, 2)).reshape(B, L, k, h)
    actword_ids = torch.tensor([[agent.act_ids[a] for a in row] for row in As], device=device)  # [B,L]
    actemb = agent.wte(actword_ids).unsqueeze(2)                                  # [B,L,1,h]
    prefix = torch.cat([perc, actemb], 2).reshape(B, L * (k + 1), h)              # [B,L*(k+1),h]
    cue = agent.wte(torch.tensor(pred_cue_ids, device=device)).unsqueeze(0).expand(B, -1, -1)
    cap_ids, cap_mask = _pad_cap_strings(agent.tok, capL, device)
    inp = torch.cat([prefix, cue, agent.wte(cap_ids)], 1)
    start = prefix.shape[1] + cue.shape[1]                                        # caption starts here
    logits = agent.lm(inputs_embeds=inp).logits[:, start - 1:start - 1 + cap_ids.shape[1]]
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cap_ids.reshape(-1),
                         reduction="none").reshape(cap_ids.shape)
    return (ce * cap_mask).sum() / cap_mask.sum().clamp(min=1)


def train_grounding_streamed(agent, eps, steps=1200, batch=24, lr=3e-4, L=10, lam=1.0, device="cpu"):
    """Combined objective: v1 per-frame grounding (legibility) + streamed next-scene prediction
    (anticipation). Only the projector trains."""
    grids = torch.tensor(np.stack([s["grid"] for e in eps for s in e]), device=device)
    states = torch.tensor(np.stack([s["state"] for e in eps for s in e]), device=device)
    cap_ids, cap_mask = _stack_caps(agent, eps, device)
    long_eps = [e for e in eps if len(e) >= L + 1]
    assert long_eps, f"need episodes with >= {L+1} steps for streamed grounding"
    pred_cue_ids = agent.tok.encode(PRED_CUE)
    opt = torch.optim.Adam(agent.proj.parameters(), lr=lr)
    rng = np.random.default_rng(0); n = grids.shape[0]
    agent.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        gl = agent.ground_loss(grids[b], states[b], cap_ids[b], cap_mask[b])     # per-frame legibility
        pl = _streamed_pred_loss(agent, long_eps, batch, L, pred_cue_ids, rng, device)  # next-scene
        loss = gl + lam * pl
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 200 == 0:
            print(f"  pred-ground[{it+1}/{steps}] frame-CE {float(gl):.3f} next-scene-CE {float(pl):.3f}", flush=True)
    agent.eval()
    return agent


# ---- policies for living_eval ----------------------------------------------------------------
class SingleFramePolicy:
    """v1-style memoryless baseline arm (no running latent)."""
    def __init__(self, agent, seed=0, temperature=1.0):
        self.a = agent; self.rng = np.random.default_rng(seed); self.temp = temperature
        self.dev = next(agent.proj.parameters()).device
    def reset(self): pass
    def act(self, obs):
        g = torch.tensor(obs["grid"]).long().unsqueeze(0).to(self.dev)
        s = torch.tensor(obs["state"]).float().unsqueeze(0).to(self.dev)
        rng = None if self.temp <= 0 else self.rng
        return int(self.a.act_single(g, s, temperature=max(self.temp, 1e-6), rng=rng)[0])


class StreamingPolicy:
    """THE streaming hybrid: the frozen LLM's disposition conditioned on a RUNNING latent (KV-cache)
    over the interleaved [perc][cue][action]... stream. The KV-cache IS the recurrent carry.

    Per step t (one frozen-LLM forward over the new chunk, attending the cached past):
       chunk = [ act_word(a_{t-1}) ]?  + [ perc(o_t) (k tokens) ] + [ cue (" i should") ]
       a_t   = argmax / sample over action-word logits at the last position (the disposition,
               conditioned on the WHOLE stream so far via the cache).
    The previous action word is prepended so the executed action enters the running latent. No new
    params, no training beyond v1's grounding — this isolates "does a running latent fix locality?".

    frame_mode:
      "soft" (default, the CENTERPIECE) — the current frame is the learned merge: k soft perception
             tokens proj(obs). The on-thesis "merge obs into the LLM latent".
      "text" (the LEGIBILITY escalation) — the current frame is the obs CAPTION rendered as TEXT
             (obs-derived, no privileged state), so the running latent is a legible agent-narrative
             the frozen text LM can actually read ("food ahead. open left. hungry. i should forward.
             ..."). Tests whether the soft-stream's failure is OOD-soft-tokens vs the LM's disposition
             itself. No projector used at rollout in this mode; grounding is irrelevant here.

    feed_action (default True): re-inject the chosen action WORD into the running latent (efference
      copy). The review found this verbatim-token feedback is a co-driver of the induction/repetition
      echo. feed_action=False streams ONLY [perc][cue] per step — the carry integrates the pure obs
      FLOW with NO action token to copy — the clean test of obs-flow integration vs the action-echo.

    rep_penalty (default 0): subtract rep_penalty * (decaying recent-action count) from the action
      logits before choosing — a surgical de-induction control. The review proved the collapse is an
      induction-head COPY loop (argmax = previous action word, P~0.92). If a repetition penalty alone
      restores navigation/survival, the underlying running-latent disposition was fine and only the
      copy loop blocked it; if not, the disposition itself is insufficient.
    """
    def __init__(self, agent, seed=0, temperature=1.0, frame_mode="soft", feed_action=True,
                 rep_penalty=0.0, rep_decay=0.85):
        self.a = agent; self.rng = np.random.default_rng(seed); self.temp = temperature
        self.dev = next(agent.proj.parameters()).device
        self.frame_mode = frame_mode
        self.feed_action = feed_action
        self.rep_penalty = rep_penalty; self.rep_decay = rep_decay
        self._cue = None
        self.reset()
    def reset(self):
        self.past = None          # KV-cache = the running latent / recurrent carry
        self.pos = 0              # tokens currently in the cache
        self.prev_act_emb = None  # embedding of the last executed action word
        self.act_counts = np.zeros(N_ACTIONS)   # decaying recent-action counts (for rep_penalty)
    def _frame_emb(self, obs, g, s):
        if self.frame_mode == "soft":
            return self.a.proj(g, s)                                      # [1,k,h] learned merge
        ids = self.a.tok.encode(caption(obs["grid"], obs["state"]))       # [Lc] obs-derived text
        return self.a.wte(torch.tensor(ids, device=self.dev)).unsqueeze(0)  # [1,Lc,h]
    @torch.no_grad()
    def act(self, obs):
        g = torch.tensor(obs["grid"]).long().unsqueeze(0).to(self.dev)
        s = torch.tensor(obs["state"]).float().unsqueeze(0).to(self.dev)
        if self._cue is None:
            self._cue = self.a._embed_ids(self.a.cue_ids, 1, self.dev)   # [1,Lc,h]
        frame = self._frame_emb(obs, g, s)                               # soft tokens OR caption text
        parts = ([self.prev_act_emb] if self.prev_act_emb is not None else []) + [frame, self._cue]
        inp = torch.cat(parts, 1)                                        # [1,n,h]
        if self.pos + inp.shape[1] >= GPT2_CTX:        # ctx wall — graceful reset (memory drops)
            self.past, self.pos = None, 0
        out = self.a.lm(inputs_embeds=inp, past_key_values=self.past, use_cache=True)
        self.past = out.past_key_values
        self.pos += inp.shape[1]
        last = out.logits[0, -1]
        act_logits = last[torch.tensor(self.a.act_ids, device=self.dev)]
        if self.rep_penalty > 0:   # break the induction copy-loop: penalize recently-taken actions
            act_logits = act_logits - self.rep_penalty * torch.tensor(self.act_counts, device=self.dev,
                                                                      dtype=act_logits.dtype)
        if self.temp <= 0:
            a = int(act_logits.argmax())
        else:
            p = torch.softmax(act_logits / self.temp, -1).cpu().numpy()
            a = int(self.rng.choice(N_ACTIONS, p=p / p.sum()))
        self.act_counts *= self.rep_decay; self.act_counts[a] += 1.0
        if self.feed_action:   # efference copy (off => pure obs-flow carry, no action token to echo)
            self.prev_act_emb = self.a.wte(torch.tensor([self.a.act_ids[a]], device=self.dev)).unsqueeze(0)
        return a


# ---- carry-is-inert diagnostic (the panel's key cheap check; runs BEFORE any rollout) ---------
@torch.no_grad()
def carry_inert_diagnostic(agent, eps, device="cpu", n_episodes=8):
    """Does the RUNNING latent change the disposition at all? Replay real obs trajectories; at each
    step compare the action-word distribution read from the STREAMED cache vs the v1 SINGLE-FRAME
    read on the SAME obs. If mean-KL ~ 0 and argmax-agreement ~ 1.0, the KV-carry is INERT (streaming
    adds nothing) and we must escalate the grounding (predictive-coding). The recorded action is
    committed to the cache so the stream is realistic. Cheap: a few hundred forward passes, no env."""
    cue = agent._embed_ids(agent.cue_ids, 1, device)
    act_ids = torch.tensor(agent.act_ids, device=device)
    kls, disagree, n = [], 0, 0
    for e in eps[:n_episodes]:
        past, pos, prev = None, 0, None
        for s in e:
            g = torch.tensor(s["grid"]).long().unsqueeze(0).to(device)
            st = torch.tensor(s["state"]).float().unsqueeze(0).to(device)
            perc = agent.proj(g, st)
            sf = agent.lm(inputs_embeds=torch.cat([perc, cue], 1)).logits[0, -1][act_ids]   # v1 single-frame
            parts = ([prev] if prev is not None else []) + [perc, cue]
            inp = torch.cat(parts, 1)
            if pos + inp.shape[1] >= GPT2_CTX:
                past, pos = None, 0
            out = agent.lm(inputs_embeds=inp, past_key_values=past, use_cache=True)   # streamed
            past = out.past_key_values; pos += inp.shape[1]
            stl = out.logits[0, -1][act_ids]
            p_sf = torch.softmax(sf, -1); p_st = torch.softmax(stl, -1)
            kls.append(float((p_st * (torch.log(p_st + 1e-9) - torch.log(p_sf + 1e-9))).sum()))
            disagree += int(stl.argmax() != sf.argmax()); n += 1
            a = int(s["action"])
            prev = agent.wte(torch.tensor([agent.act_ids[a]], device=device)).unsqueeze(0)
    return dict(mean_kl_stream_vs_single=round(float(np.mean(kls)), 4),
                argmax_disagree_frac=round(disagree / max(1, n), 3), n_steps=n)


# ---- experiment -------------------------------------------------------------------------------
def run_arm(sub, steps=800, rollouts=120, k=DEFAULT_K, horizon=DEFAULT_HORIZON, seed=0,
            device=None, temperature=1.0, frame_mode="soft", feed_action=True, rep_penalty=0.0,
            ground="per_frame"):
    """Train one substrate's grounding (pt or sc), then roll out its STREAM + SINGLE arms at
    `horizon`. forager/random (sub-independent) are rolled out here too for a self-contained report;
    the pt-vs-sc comparison is done by summarize(). frame_mode: "soft" (learned merge, centerpiece)
    or "text" (legible caption-narrative escalation)."""
    from proto.living_eval import (LivingGridEnv, RandomPolicy, ObsForagerPolicy, rollout,
                                    falsification_report)
    from proto.latent_merge import sensibility
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    eps, _ = collect_demos(n_episodes=300, seed=seed)
    agent = StreamAgent(sub, k=k, seed=seed).to(device)
    if frame_mode == "soft":   # soft footprint is fixed; assert it fits (text varies -> graceful reset)
        per_step = 1 + k + len(agent.cue_ids)
        assert per_step * horizon < GPT2_CTX - per_step, (
            f"horizon {horizon} x per_step {per_step} exceeds GPT-2 ctx; lower --horizon or --k")
    if ground == "predictive":
        train_grounding_streamed(agent, eps, steps=steps, device=device)   # per-frame + next-scene
    else:
        train_grounding(agent, eps, steps=steps, device=device)            # v1 per-frame only
    sens = sensibility(agent, eps, device=device)   # reuse v1's scene-sensitivity check
    print(f"[{sub}] sensibility: lava-avoid gap {sens['lava_avoid_gap']} "
          f"(fwd lava {sens['p_forward_lava']} vs open {sens['p_forward_open']}); "
          f"eat gap {sens['eat_gap']} (eat hungry+food {sens['p_eat_hungry_food']} vs {sens['p_eat_notfood']})",
          flush=True)
    inert = carry_inert_diagnostic(agent, eps, device=device)
    print(f"[{sub}] carry-inert diagnostic: mean-KL(stream||single) {inert['mean_kl_stream_vs_single']} "
          f"argmax-disagree {inert['argmax_disagree_frac']} over {inert['n_steps']} steps "
          f"(~0 => running latent is INERT, streaming adds nothing)", flush=True)
    ef = lambda s: LivingGridEnv(seed=s)
    rolls = {
        "prior": rollout(ef, lambda s: StreamingPolicy(agent, s, temperature, frame_mode=frame_mode,
                                                        feed_action=feed_action, rep_penalty=rep_penalty),
                         n_episodes=rollouts, max_steps=horizon, seed=123),     # the streaming hybrid
        "single": rollout(ef, lambda s: SingleFramePolicy(agent, s, temperature),
                          n_episodes=rollouts, max_steps=horizon, seed=123),     # v1 memoryless
        "forager": rollout(ef, lambda s: ObsForagerPolicy(s), n_episodes=rollouts, max_steps=horizon, seed=123),
        "random": rollout(ef, lambda s: RandomPolicy(N_ACTIONS, s), n_episodes=rollouts, max_steps=horizon, seed=123),
    }
    rep = falsification_report(rolls)   # H1 stream-vs-random, H3 not-degenerate
    m = rep["metrics"]
    g_stream_single, p_ss = _gap(rolls["prior"]["surv"], rolls["single"]["surv"])
    print(f"[{sub}/{frame_mode}] survival: STREAM {m['prior']['median']:.0f} (iqm {m['prior']['iqm']:.0f}) | "
          f"single {m['single']['median']:.0f} | forager {m['forager']['median']:.0f} | "
          f"random {m['random']['median']:.0f}  (horizon {horizon})", flush=True)
    print(f"[{sub}/{frame_mode}] stream-vs-single IQM gap {g_stream_single:+.1f} (perm p {p_ss:.3f}); "
          f"H1 stream>random {rep['H1_vs_random']['passed']}; H3 {rep['H3_not_degenerate']['passed']}", flush=True)
    return dict(sub=sub, frame_mode=frame_mode, ground=ground, feed_action=feed_action,
                rep_penalty=rep_penalty, k=k, horizon=horizon, temperature=temperature,
                steps=steps, rollouts=rollouts, sensibility=sens, carry_inert=inert, metrics=m,
                stream_vs_single=dict(iqm_gap=round(g_stream_single, 2), p=round(p_ss, 4)),
                H1_stream_vs_random=rep["H1_vs_random"], H3_not_degenerate=rep["H3_not_degenerate"])


def _gap(a, b):
    from proto.living_metrics import _perm_test
    return _perm_test(a, b)


def summarize(frame_mode="soft", seed=0):
    """Load pt + sc json for a frame_mode/seed and print the 2x2 (pt/sc x stream/single) + falsifier."""
    suf = ("" if frame_mode == "soft" else f"_{frame_mode}") + (f"_s{seed}" if seed else "")
    res = {}
    for sub in ("pt", "sc"):
        p = os.path.join(OUT_DIR, f"{sub}{suf}.json")
        if os.path.exists(p):
            res[sub] = json.load(open(p))
    if "pt" not in res or "sc" not in res:
        print(f"need both pt{suf}.json and sc{suf}.json in {OUT_DIR} (run `pt`/`sc` first)")
        return
    print(f"\n=== STREAMING latent-merge [{frame_mode}]: 2x2 survival (median / IQM), horizon "
          f"{res['pt']['horizon']} ===")
    print(f"{'arm':<10}{'pt stream':>11}{'pt single':>11}{'sc stream':>11}{'sc single':>11}"
          f"{'forager':>10}{'random':>9}")
    pm, sm = res["pt"]["metrics"], res["sc"]["metrics"]
    row = lambda key: f"{key:<10}{pm['prior'][key]:>11.0f}{pm['single'][key]:>11.0f}{sm['prior'][key]:>11.0f}{sm['single'][key]:>11.0f}{pm['forager'][key]:>10.0f}{pm['random'][key]:>9.0f}"
    print(row("median")); print(row("iqm"))
    print(f"\npt stream-vs-single IQM gap {res['pt']['stream_vs_single']['iqm_gap']:+.1f} "
          f"(p {res['pt']['stream_vs_single']['p']})")
    print(f"sc stream-vs-single IQM gap {res['sc']['stream_vs_single']['iqm_gap']:+.1f} "
          f"(p {res['sc']['stream_vs_single']['p']})")
    print("Falsifier (the headline): does STREAMING lift PT above its single-frame self AND above "
          "SC-streaming?\n  -> pt-stream iqm "
          f"{pm['prior']['iqm']:.1f} vs sc-stream iqm {sm['prior']['iqm']:.1f}; "
          f"pt-stream vs pt-single gap {res['pt']['stream_vs_single']['iqm_gap']:+.1f}")


def _smoke():
    print("[stream] smoke (CPU, tiny): merge + grounding + STREAMING rollout (KV-cache carry)")
    eps, _ = collect_demos(n_episodes=6, seed=0)
    agent = StreamAgent("pt", k=DEFAULT_K, seed=0)
    print("  action word token ids:", agent.act_ids, "| cue ids:", agent.cue_ids,
          f"| per-step footprint {1 + agent.k + len(agent.cue_ids)} tokens")
    train_grounding(agent, eps, steps=4, batch=4, device="cpu")
    from proto.living_eval import LivingGridEnv
    env = LivingGridEnv(seed=1)
    pol = StreamingPolicy(agent, seed=0, temperature=1.0)
    pol.reset()
    o = env.reset()
    acts = []
    for _ in range(12):
        a = pol.act(o)
        acts.append(a)
        o, done, info = env.step(a)
        if done:
            break
    print(f"  streamed {len(acts)} steps; cache length now {pol.pos} tokens; actions {acts}")
    assert pol.pos > 0 and pol.past is not None, "KV-cache (running latent) did not accumulate"
    # single-frame path still works (the baseline arm)
    g = torch.tensor(eps[0][0]["grid"]).unsqueeze(0); s = torch.tensor(eps[0][0]["state"]).unsqueeze(0)
    print(f"  single-frame act -> {int(agent.act_single(g, s)[0])}")
    print("[stream] smoke OK (frozen LLM + trained projector; action streamed from running latent)")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        _smoke()
    elif len(sys.argv) > 1 and sys.argv[1] == "summarize":
        gi = lambda flag, d: (type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d)
        summarize(frame_mode=gi("--mode", "soft"), seed=gi("--seed", 0))
    elif len(sys.argv) > 1 and sys.argv[1] in ("pt", "sc"):
        sub = sys.argv[1]
        gi = lambda flag, d: (type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d)
        steps = gi("--steps", 800); rollouts = gi("--rollouts", 120); seed = gi("--seed", 0)
        k = gi("--k", DEFAULT_K); horizon = gi("--horizon", DEFAULT_HORIZON); temp = gi("--temp", 1.0)
        mode = gi("--mode", "soft"); feed = "--no-act-feedback" not in sys.argv
        rep = gi("--rep-penalty", 0.0); ground = gi("--ground", "per_frame")
        suf = (("" if mode == "soft" else f"_{mode}") + ("_pred" if ground == "predictive" else "")
               + ("" if feed else "_noaf") + (f"_rep{rep}" if rep else "") + (f"_s{seed}" if seed else ""))
        os.makedirs(OUT_DIR, exist_ok=True)
        t0 = time.time()
        res = run_arm(sub, steps=steps, rollouts=rollouts, k=k, horizon=horizon, temperature=temp,
                      frame_mode=mode, seed=seed, feed_action=feed, rep_penalty=rep, ground=ground)
        res["wall_s"] = round(time.time() - t0, 1)
        with open(os.path.join(OUT_DIR, f"{sub}{suf}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"[{sub}/{mode}/s{seed}] DONE ({res['wall_s']}s) -> {sub}{suf}.json")
    else:
        print("usage: python proto/latent_merge_stream.py [--smoke | pt|sc [--steps N --rollouts M "
              "--k K --horizon H --temp T --mode soft|text --ground per_frame|predictive "
              "--no-act-feedback --rep-penalty R --seed S] | summarize [--mode m --seed S]]")
