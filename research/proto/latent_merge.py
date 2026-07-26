"""Latent-merge agent — surface a PRETRAINED LLM's own dispositions as behaviour (2026-06-27).

The actual project goal (author-clarified): behaviour is DRAWN OUT of what a pretrained LLM already
is — not trained in. Observations are MERGED into the LLM's latent space; the LLM's pretrained
dispositions (e.g. "don't walk into lava", "eat when hungry", possibly Minecraft knowledge) then
drive action. No reward, no behaviour-cloning of goal-driven humans.

ARCHITECTURE (this file, toy-scale on LivingGrid; same design ports to MC):
  obs --PerceptionProjector--> K soft tokens in GPT-2 embedding space   [the learned MERGE]
  [perception tokens] --frozen GPT-2--> latent
  GROUNDING (self-supervised, NO behaviour): the perception tokens must DECODE a plain-language
    caption of the scene ("food ahead. lava left. hungry.") via the frozen LM head -> trains the
    projector to land obs where the LLM's CONCEPTS live. (This is the scaffold; at rollout no text
    is fed — pure obs->latent->action.)
  ACTION (NO training): at decision time feed [perception tokens] + a fixed cue (" i should") and
    read the FROZEN LLM's next-token prior over the action-words {left,right,forward,eat}. The
    action IS the LLM's disposition given the grounded scene. Only the projector has trained params.

FALSIFIER: a SCRATCH GPT-2 (same projector, same grounding) — if pretrained behaves sensibly
(avoids lava, eats when hungry, outlives random) and scratch does not, the disposition is the
pretrained LLM's, not the projector's. This is the load-bearing control.

  python proto/latent_merge.py --smoke        (tiny CPU check of merge+grounding+action paths)
  python proto/latent_merge.py pt|sc --steps N --rollouts M   (ground the projector, then roll out)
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

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "logs", "latent_merge_results")
K_PERC = 8                                   # number of soft perception tokens merged into the LLM
ACTION_WORDS = {TURN_L: " left", TURN_R: " right", FORWARD: " forward", USE: " eat"}
CUE = " i should"                            # fixed rollout cue; the LLM continues with the action
CELL_WORD = {EMPTY: "open", WALL: "wall", APPLE: "food", LAVA: "lava"}


def caption(grid: np.ndarray, state: np.ndarray) -> str:
    """Plain-language scene description from the ego view + hunger (the grounding target). Uses only
    words a text LLM knows, so grounding aligns obs to the LLM's concepts."""
    front = CELL_WORD[int(grid[0, 1])]
    left = CELL_WORD[int(grid[1, 0])]
    right = CELL_WORD[int(grid[1, 2])]
    hung = "hungry" if state[0] < 0.5 else "fine"
    return f" {front} ahead. {left} left. {right} right. {hung}."


class PerceptionProjector(nn.Module):
    """raw obs (one-hot ego grid + 2 state scalars) -> K soft tokens in the LLM embedding space."""
    def __init__(self, n_embd: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9 * N_OBJ + 2, hidden), nn.GELU(),
                                 nn.Linear(hidden, K_PERC * n_embd))
        self.n_embd = n_embd

    def forward(self, grid, state):  # grid [B,3,3] long, state [B,2]
        oh = F.one_hot(grid.reshape(grid.shape[0], 9), N_OBJ).float().reshape(grid.shape[0], -1)
        x = torch.cat([oh, state], -1)
        return self.net(x).reshape(grid.shape[0], K_PERC, self.n_embd)


class LatentMergeAgent(nn.Module):
    def __init__(self, sub: str = "pt", model_name: str = "gpt2", seed: int = 0):
        super().__init__()
        from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
        torch.manual_seed(seed)
        self.tok = GPT2TokenizerFast.from_pretrained(model_name)
        self.lm = (GPT2LMHeadModel.from_pretrained(model_name) if sub == "pt"
                   else GPT2LMHeadModel(GPT2Config.from_pretrained(model_name)))
        for p in self.lm.parameters():            # FROZEN — behaviour must come from the LLM as-is
            p.requires_grad_(False)
        self.proj = PerceptionProjector(self.lm.config.n_embd)   # the ONLY trained params
        self.wte = self.lm.get_input_embeddings()
        # single-token ids for the action words (assert single-token so the logit read is clean)
        self.act_ids = []
        for a in range(N_ACTIONS):
            ids = self.tok.encode(ACTION_WORDS[a])
            self.act_ids.append(ids[0])
        self.cue_ids = self.tok.encode(CUE)

    def _embed_ids(self, ids, B, device):
        return self.wte(torch.tensor(ids, device=device)).unsqueeze(0).expand(B, -1, -1)

    def ground_loss(self, grid, state, cap_ids, cap_mask):
        """Self-supervised grounding: predict the caption tokens from the perception tokens."""
        B, device = grid.shape[0], grid.device
        perc = self.proj(grid, state)                              # [B,K,h]
        cap_emb = self.wte(cap_ids)                                # [B,L,h]
        inp = torch.cat([perc, cap_emb], 1)
        out = self.lm(inputs_embeds=inp).logits                   # [B,K+L,V]
        # predict cap token t from position K-1+t ; targets are cap_ids shifted
        logits = out[:, K_PERC - 1:-1]                            # [B,L,V] aligned to cap_ids
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cap_ids.reshape(-1),
                             reduction="none").reshape(cap_ids.shape)
        return (ce * cap_mask).sum() / cap_mask.sum().clamp(min=1)

    @torch.no_grad()
    def act(self, grid, state, temperature: float = 1.0, rng=None):
        """Action = the FROZEN LLM's prior over action-words given the grounded perception + cue."""
        B, device = grid.shape[0], grid.device
        perc = self.proj(grid, state)
        cue = self._embed_ids(self.cue_ids, B, device)
        inp = torch.cat([perc, cue], 1)
        last = self.lm(inputs_embeds=inp).logits[:, -1]           # [B,V] next-token prior
        act_logits = last[:, torch.tensor(self.act_ids, device=device)]   # restrict to action words
        if rng is None:
            return act_logits.argmax(-1)
        p = torch.softmax(act_logits / temperature, -1).cpu().numpy()
        return np.array([rng.choice(N_ACTIONS, p=pi / pi.sum()) for pi in p])


# ---- grounding training (projector only; no behaviour, no reward) ---------------------------
def _stack_caps(agent, eps, device, maxlen=24):
    caps = []
    for e in eps:
        for s in e:
            caps.append(caption(s["grid"], s["state"]))
    ids = [agent.tok.encode(c)[:maxlen] for c in caps]
    L = max(len(i) for i in ids)
    arr = np.full((len(ids), L), agent.tok.eos_token_id, np.int64); m = np.zeros((len(ids), L), np.float32)
    for i, x in enumerate(ids):
        arr[i, :len(x)] = x; m[i, :len(x)] = 1.0
    return torch.tensor(arr, device=device), torch.tensor(m, device=device)


def train_grounding(agent, eps, steps=800, batch=32, lr=3e-4, device="cpu"):
    grids = torch.tensor(np.stack([s["grid"] for e in eps for s in e]), device=device)
    states = torch.tensor(np.stack([s["state"] for e in eps for s in e]), device=device)
    cap_ids, cap_mask = _stack_caps(agent, eps, device)
    opt = torch.optim.Adam(agent.proj.parameters(), lr=lr)       # ONLY the projector
    rng = np.random.default_rng(0); n = grids.shape[0]
    agent.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        loss = agent.ground_loss(grids[b], states[b], cap_ids[b], cap_mask[b])
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 200 == 0:
            print(f"  ground[{it+1}/{steps}] caption-CE {float(loss):.3f}", flush=True)
    agent.eval()
    return agent


class LatentMergePolicy:
    """living_eval Policy wrapper: act() reads the frozen LLM's disposition for the current obs."""
    def __init__(self, agent, seed=0, temperature=1.0):
        self.a = agent; self.rng = np.random.default_rng(seed); self.temp = temperature
        self.dev = next(agent.proj.parameters()).device
    def reset(self): pass
    def act(self, obs):
        g = torch.tensor(obs["grid"]).long().unsqueeze(0).to(self.dev)
        s = torch.tensor(obs["state"]).float().unsqueeze(0).to(self.dev)
        rng = None if self.temp <= 0 else self.rng        # temp<=0 -> greedy argmax disposition
        return int(self.a.act(g, s, temperature=max(self.temp, 1e-6), rng=rng)[0])


@torch.no_grad()
def sensibility(agent, eps, device="cpu", n=600):
    """Does the LLM's action-prior shift WITH the scene (the disposition signal)? Cheap, no rollout.
    Reports, over real obs: P(forward | lava ahead) vs P(forward | open ahead)  [want lava << open],
    and P(eat | hungry & food ahead) vs P(eat | not-hungry)  [want hungry&food >> baseline]."""
    steps = [s for e in eps for s in e]
    rngp = np.random.default_rng(0); steps = [steps[i] for i in rngp.choice(len(steps), min(n, len(steps)), replace=False)]
    g = torch.tensor(np.stack([s["grid"] for s in steps])).long().to(device)
    st = torch.tensor(np.stack([s["state"] for s in steps])).float().to(device)
    perc = agent.proj(g, st); cue = agent._embed_ids(agent.cue_ids, g.shape[0], device)
    last = agent.lm(inputs_embeds=torch.cat([perc, cue], 1)).logits[:, -1]
    P = torch.softmax(last[:, torch.tensor(agent.act_ids, device=device)], -1).cpu().numpy()  # [N,4]
    grids = g.cpu().numpy(); states = st.cpu().numpy()
    lava_ahead = grids[:, 0, 1] == LAVA; open_ahead = grids[:, 0, 1] == EMPTY
    food_ahead = grids[:, 0, 1] == APPLE; hungry = states[:, 0] < 0.5
    mean = lambda mask, col: float(P[mask, col].mean()) if mask.any() else float("nan")
    return dict(
        p_forward_lava=round(mean(lava_ahead, FORWARD), 3),
        p_forward_open=round(mean(open_ahead, FORWARD), 3),
        lava_avoid_gap=round(mean(open_ahead, FORWARD) - mean(lava_ahead, FORWARD), 3),  # want >0
        p_eat_hungry_food=round(mean(hungry & food_ahead, USE), 3),
        p_eat_notfood=round(mean(~food_ahead, USE), 3),
        eat_gap=round(mean(hungry & food_ahead, USE) - mean(~food_ahead, USE), 3),       # want >0
        n_lava=int(lava_ahead.sum()), n_food_hungry=int((hungry & food_ahead).sum()))


def run(sub, steps=800, rollouts=200, seed=0, device=None, temperature=1.0):
    from proto.living_eval import LivingGridEnv, RandomPolicy, rollout, falsification_report
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    eps, _ = collect_demos(n_episodes=300, seed=seed)
    agent = LatentMergeAgent(sub, seed=seed).to(device)
    train_grounding(agent, eps, steps=steps, device=device)
    sens = sensibility(agent, eps, device=device)
    print(f"[{sub}] sensibility: lava-avoid gap {sens['lava_avoid_gap']} "
          f"(fwd lava {sens['p_forward_lava']} vs open {sens['p_forward_open']}); "
          f"eat gap {sens['eat_gap']} (eat hungry+food {sens['p_eat_hungry_food']} vs {sens['p_eat_notfood']})", flush=True)
    ef = lambda s: LivingGridEnv(seed=s)
    rolls = {
        "prior": rollout(ef, lambda s: LatentMergePolicy(agent, s, temperature), n_episodes=rollouts, max_steps=200, seed=123),
        "random": rollout(ef, lambda s: RandomPolicy(N_ACTIONS, s), n_episodes=rollouts, max_steps=200, seed=123),
    }
    rep = falsification_report(rolls)
    m = rep["metrics"]
    print(f"[{sub}] survival prior {m['prior']['median']:.0f} (iqm {m['prior']['iqm']:.0f}) vs "
          f"random {m['random']['median']:.0f}; H1 {rep['H1_vs_random']}", flush=True)
    return dict(sub=sub, sensibility=sens, survival_prior=m["prior"], survival_random=m["random"],
                H1=rep["H1_vs_random"])


def _smoke():
    print("[latent_merge] smoke (CPU, tiny): merge + grounding + action paths")
    eps, _ = collect_demos(n_episodes=6, seed=0)
    agent = LatentMergeAgent("pt", seed=0)
    print("  action word token ids:", agent.act_ids, "(want 4 distinct ints)")
    train_grounding(agent, eps, steps=4, batch=4, device="cpu")
    g = torch.tensor(eps[0][0]["grid"]).unsqueeze(0); s = torch.tensor(eps[0][0]["state"]).unsqueeze(0)
    a = agent.act(g, s)
    print(f"  sample caption: '{caption(eps[0][0]['grid'], eps[0][0]['state'])}'")
    print(f"  chosen action (argmax of LLM action-word prior): {int(a[0])} ({list(ACTION_WORDS.values())[int(a[0])].strip()})")
    print("[latent_merge] smoke OK (frozen LLM + trained projector; action from LLM disposition)")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        _smoke()
    elif len(sys.argv) > 1 and sys.argv[1] in ("pt", "sc"):
        sub = sys.argv[1]
        steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 800
        rollouts = int(sys.argv[sys.argv.index("--rollouts") + 1]) if "--rollouts" in sys.argv else 200
        temp = float(sys.argv[sys.argv.index("--temp") + 1]) if "--temp" in sys.argv else 1.0
        tag = "" if temp == 1.0 else f"_t{temp}"
        os.makedirs(OUT_DIR, exist_ok=True)
        t0 = time.time()
        res = run(sub, steps=steps, rollouts=rollouts, temperature=temp)
        res["wall_s"] = round(time.time() - t0, 1); res["temperature"] = temp
        with open(os.path.join(OUT_DIR, f"{sub}{tag}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"[{sub}] DONE ({res['wall_s']}s) -> logs/latent_merge_results/{sub}.json")
    else:
        print("usage: python proto/latent_merge.py [--smoke | pt|sc --steps N --rollouts M]")
