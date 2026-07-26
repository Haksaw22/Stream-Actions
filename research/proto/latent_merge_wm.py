"""Latent-merge agent v2 — the LLM as world model AND open-ended judge of its imagination.

v1 (latent_merge.py) showed a frozen pretrained LLM's dispositions SURFACE through a grounded
merged latent (avoid-lava / eat-when-hungry, scene-sensitive; scratch flat) but are too LOCAL to
survive — it can't foresee consequences. v2 adds imagination, with the preference "completely up to
the LLM" (author's call): the LLM is BOTH

  - the WORLD MODEL: given the merged perception + a candidate action, it predicts the consequence
    in its own concept/language space ("...then you fall in lava and die"). Trained self-supervised
    on DYNAMICS only (random+mixed transitions, incl. deaths) — what actions DO, never which to take.
  - the JUDGE: it evaluates each imagined consequence by ITS OWN open-ended assessment (the LLM's
    good-vs-bad continuation of the imagined caption) — no reward, no learned value, no hand-coded
    "viable". Avoid-death emerges because the LLM itself judges an imagined death as bad.

Decision (model-predictive, all LLM): for each action a, imagine consequence c_a (LLM world model),
score by the LLM's own endorsement(c_a); act = argmax_a endorsement. Only the projector is trained
(grounding + dynamics); the LLM is frozen. Control = scratch GPT-2 (same projector + WM data): if
pretrained now navigates/survives and scratch doesn't, the imagination+judgement are the pretrained
LLM's. NO reward, NO behaviour-cloning anywhere.

  python proto/latent_merge_wm.py --smoke
  python proto/latent_merge_wm.py pt|sc --steps N --rollouts M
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
                              TURN_L, TURN_R, FORWARD, USE, forager_policy)
from proto.latent_merge import (ACTION_WORDS, CELL_WORD, K_PERC, PerceptionProjector, caption)  # noqa

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "latent_merge_wm_results")
WM_CUE = " then"                              # [perc][action word][" then"] -> consequence caption
# the LLM's OWN good/bad words for open-ended judgement of an imagined consequence
GOOD_WORDS = [" safe", " fine", " alive", " good"]
BAD_WORDS = [" dead", " hurt", " lava", " bad"]
JUDGE_CUE = " i am"                           # [consequence][" i am"] -> good vs bad continuation


def next_caption(grid, state, alive):
    return " you die." if not alive else caption(grid, state)


def collect_transitions(n_episodes=400, seed=0):
    """Dynamics coverage (NOT behaviour): mix forager + random so consequences incl. deaths/lava are
    seen. Returns (grid, state, action, next_caption_text)."""
    rng = np.random.default_rng(seed)
    G, S, A, C = [], [], [], []
    for _ in range(n_episodes):
        env = LivingGrid(seed=int(rng.integers(1 << 31))); o = env.reset(); done = False
        while not done:
            a = forager_policy(env, rng) if rng.random() < 0.5 else int(rng.integers(N_ACTIONS))
            g, s = o["grid"], o["state"]
            o, done, info = env.step(a)
            G.append(g); S.append(s); A.append(a); C.append(next_caption(o["grid"], o["state"], info["alive"]))
    return G, S, A, C


class WorldModelAgent(nn.Module):
    def __init__(self, sub="pt", model_name="gpt2", seed=0):
        super().__init__()
        from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
        torch.manual_seed(seed)
        self.tok = GPT2TokenizerFast.from_pretrained(model_name)
        self.lm = (GPT2LMHeadModel.from_pretrained(model_name) if sub == "pt"
                   else GPT2LMHeadModel(GPT2Config.from_pretrained(model_name)))
        for p in self.lm.parameters():
            p.requires_grad_(False)
        self.proj = PerceptionProjector(self.lm.config.n_embd)   # only trained params
        self.wte = self.lm.get_input_embeddings()
        self.act_word_ids = [self.tok.encode(ACTION_WORDS[a]) for a in range(N_ACTIONS)]
        self.wm_cue = self.tok.encode(WM_CUE)
        self.judge_cue = self.tok.encode(JUDGE_CUE)
        self.good_ids = [self.tok.encode(w)[0] for w in GOOD_WORDS]
        self.bad_ids = [self.tok.encode(w)[0] for w in BAD_WORDS]

    def _emb(self, ids, B, dev): return self.wte(torch.tensor(ids, device=dev)).unsqueeze(0).expand(B, -1, -1)

    def wm_loss(self, grid, state, action, cap_ids, cap_mask):
        """Self-supervised DYNAMICS: predict the consequence caption from [perc][action word][then]."""
        B, dev = grid.shape[0], grid.device
        perc = self.proj(grid, state)
        aw = torch.stack([self.wte(torch.tensor(self.act_word_ids[int(a)][:1], device=dev))[0] for a in action])
        cue = self._emb(self.wm_cue, B, dev)
        inp = torch.cat([perc, aw.unsqueeze(1), cue, self.wte(cap_ids)], 1)
        pre = K_PERC + 1 + len(self.wm_cue)                       # caption starts here
        logits = self.lm(inputs_embeds=inp).logits[:, pre - 1:-1]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cap_ids.reshape(-1),
                             reduction="none").reshape(cap_ids.shape)
        return (ce * cap_mask).sum() / cap_mask.sum().clamp(min=1)

    @torch.no_grad()
    def imagine_consequence(self, perc, action, n_tok=8):
        """Greedy-decode the consequence caption for one action (the LLM's world model). perc:[1,K,h]."""
        dev = perc.device
        aw = self.wte(torch.tensor(self.act_word_ids[action][:1], device=dev)).unsqueeze(0)
        inp = torch.cat([perc, aw, self._emb(self.wm_cue, 1, dev)], 1)
        out_ids = []
        cur = inp
        for _ in range(n_tok):
            nxt = self.lm(inputs_embeds=cur).logits[:, -1].argmax(-1)
            out_ids.append(int(nxt))
            cur = torch.cat([cur, self.wte(nxt).unsqueeze(1)], 1)
            if int(nxt) == self.tok.encode(".")[0]:
                break
        return out_ids

    @torch.no_grad()
    def endorse(self, conseq_ids):
        """The LLM's OWN open-ended judgement of an imagined consequence: good-vs-bad continuation."""
        dev = next(self.parameters()).device
        ids = conseq_ids + self.judge_cue
        last = self.lm(input_ids=torch.tensor(ids, device=dev).unsqueeze(0)).logits[0, -1]
        good = torch.logsumexp(last[torch.tensor(self.good_ids, device=dev)], 0)
        bad = torch.logsumexp(last[torch.tensor(self.bad_ids, device=dev)], 0)
        return float(good - bad)

    @torch.no_grad()
    def act(self, grid, state, rng=None, temperature=1.0):
        """Model-predictive, all-LLM: imagine each action's consequence, judge it, pick the best."""
        perc = self.proj(grid, state)
        scores = []
        for a in range(N_ACTIONS):
            c = self.imagine_consequence(perc, a)
            scores.append(self.endorse(c))
        scores = np.array(scores)
        if rng is None:
            return int(scores.argmax())
        p = np.exp((scores - scores.max()) / temperature); p /= p.sum()
        return int(rng.choice(N_ACTIONS, p=p))


def _cap_batch(tok, caps, dev, maxlen=12):
    ids = [tok.encode(c)[:maxlen] for c in caps]
    L = max(len(i) for i in ids)
    arr = np.full((len(ids), L), tok.eos_token_id, np.int64); m = np.zeros((len(ids), L), np.float32)
    for i, x in enumerate(ids):
        arr[i, :len(x)] = x; m[i, :len(x)] = 1.0
    return torch.tensor(arr, device=dev), torch.tensor(m, device=dev)


def train_wm(agent, G, S, A, C, steps=1000, batch=32, lr=3e-4, device="cpu"):
    grids = torch.tensor(np.stack(G), device=device)
    states = torch.tensor(np.stack(S), device=device)
    acts = torch.tensor(np.array(A), device=device)
    cap_ids, cap_mask = _cap_batch(agent.tok, C, device)
    opt = torch.optim.Adam(agent.proj.parameters(), lr=lr)
    rng = np.random.default_rng(0); n = grids.shape[0]
    agent.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        loss = agent.wm_loss(grids[b], states[b], acts[b], cap_ids[b], cap_mask[b])
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 250 == 0:
            print(f"  wm[{it+1}/{steps}] consequence-CE {float(loss):.3f}", flush=True)
    agent.eval(); return agent


class WMPolicy:
    def __init__(self, agent, seed=0, temperature=1.0):
        self.a = agent; self.rng = np.random.default_rng(seed); self.temp = temperature
        self.dev = next(agent.proj.parameters()).device
    def reset(self): pass
    def act(self, obs):
        g = torch.tensor(obs["grid"]).long().unsqueeze(0).to(self.dev)
        s = torch.tensor(obs["state"]).float().unsqueeze(0).to(self.dev)
        return int(self.a.act(g, s, rng=(None if self.temp <= 0 else self.rng), temperature=max(self.temp, 1e-6)))


def run(sub, steps=1000, rollouts=120, seed=0, device=None, temperature=0.0):
    from proto.living_eval import LivingGridEnv, RandomPolicy, rollout, falsification_report
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    G, S, A, C = collect_transitions(n_episodes=400, seed=seed)
    agent = WorldModelAgent(sub, seed=seed).to(device)
    train_wm(agent, G, S, A, C, steps=steps, device=device)
    # quick imagination check: consequence of stepping FORWARD when lava is ahead
    probe = next(((g, s) for g, s in zip(G, S) if g[0, 1] == LAVA), None)
    if probe is not None:
        perc = agent.proj(torch.tensor(probe[0]).long().unsqueeze(0).to(device),
                          torch.tensor(probe[1]).float().unsqueeze(0).to(device))
        c = agent.imagine_consequence(perc, FORWARD)
        print(f"[{sub}] imagine(forward|lava ahead) -> '{agent.tok.decode(c)}' endorse={agent.endorse(c):.2f}", flush=True)
    ef = lambda s: LivingGridEnv(seed=s)
    rolls = {
        "prior": rollout(ef, lambda s: WMPolicy(agent, s, temperature), n_episodes=rollouts, max_steps=200, seed=123),
        "random": rollout(ef, lambda s: RandomPolicy(N_ACTIONS, s), n_episodes=rollouts, max_steps=200, seed=123),
    }
    rep = falsification_report(rolls); m = rep["metrics"]
    print(f"[{sub}] survival prior {m['prior']['median']:.0f} (iqm {m['prior']['iqm']:.0f}) vs "
          f"random {m['random']['median']:.0f}; H1 {rep['H1_vs_random']}", flush=True)
    return dict(sub=sub, survival_prior=m["prior"], survival_random=m["random"], H1=rep["H1_vs_random"],
                temperature=temperature)


def _smoke():
    print("[wm] smoke (CPU tiny): dynamics train + imagine + judge + one act")
    G, S, A, C = collect_transitions(n_episodes=6, seed=0)
    ag = WorldModelAgent("pt", seed=0)
    train_wm(ag, G, S, A, C, steps=3, batch=4, device="cpu")
    g = torch.tensor(G[0]).long().unsqueeze(0); s = torch.tensor(S[0]).float().unsqueeze(0)
    perc = ag.proj(g, s); c = ag.imagine_consequence(perc, FORWARD)
    print(f"  imagine(forward) -> '{ag.tok.decode(c)}'  endorse={ag.endorse(c):.2f}")
    print(f"  act -> {ag.act(g, s)} (argmax over LLM-judged imagined consequences)")
    print("[wm] smoke OK (LLM as world model + open-ended judge; only projector trained)")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        _smoke()
    elif len(sys.argv) > 1 and sys.argv[1] in ("pt", "sc"):
        sub = sys.argv[1]
        steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 1000
        rollouts = int(sys.argv[sys.argv.index("--rollouts") + 1]) if "--rollouts" in sys.argv else 120
        os.makedirs(OUT_DIR, exist_ok=True)
        t0 = time.time(); res = run(sub, steps=steps, rollouts=rollouts); res["wall_s"] = round(time.time() - t0, 1)
        with open(os.path.join(OUT_DIR, f"{sub}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"[{sub}] DONE ({res['wall_s']}s)")
    else:
        print("usage: python proto/latent_merge_wm.py [--smoke | pt|sc --steps N --rollouts M]")
