"""Living-metrics pilot — does a behaviour PRIOR produce EMERGENT survival with NO death term? (2026-06-27)

First experiment touching the project's stated end-goal (open-ended, avoid-death-emergent). A small
BC policy is cloned from the scripted forager (LivingGrid) — it NEVER sees a death/reward signal —
then rolled out CLOSED-LOOP with sampling. Pre-registered falsification (lit-review design):

  H1 (emergent viability): BC survival >> random  [a cloned viability prior, sampled, stays alive
      with no death term].
  H2 (structured prior is load-bearing): BC survival >> MARGINAL control [marginal = sample the
      forager's context-free action frequencies; same action distribution, no context]. If BC ~=
      marginal, survival is just the action mix, not the learned context->action structure.
  H3 (not a degenerate camper): BC is reported JOINTLY with diversity (state-coverage entropy,
      action entropy) — high survival at near-zero diversity = "alive but collapsed" = a FAIL.

Reported with bootstrap IQM + 95% CI and a permutation null on the BC-vs-control survival gap.
This pilots the METRICS + falsification design in a toy (CPU); the LLM-prior / Minecraft version
is the eventual scale-up. NOTE: BC clones a viable-but-imperfect forager, which itself reaches
max_steps only ~40% of the time, so survival is genuinely falsifiable (not rigged).
"""
from __future__ import annotations

import sys
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proto.livinggrid import (APPLE, LAVA, LivingGrid, MAXH, N_ACTIONS, N_OBJ, WALL,  # noqa
                              collect_demos)


class BCPolicy(nn.Module):
    """Recurrent BC: ego 3x3 (one-hot N_OBJ) + 2 state scalars -> GRU -> action logits."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.enc = nn.Linear(9 * N_OBJ + 2, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, N_ACTIONS)

    def feat(self, grid, state):
        oh = F.one_hot(grid.reshape(*grid.shape[:-2], 9), N_OBJ).float().reshape(*grid.shape[:-2], -1)
        return torch.relu(self.enc(torch.cat([oh, state], -1)))

    def forward(self, grid, state):
        h, _ = self.gru(self.feat(grid, state))
        return self.head(h)

    def step(self, grid, state, hx):
        x = self.feat(grid, state).unsqueeze(1)
        out, hx = self.gru(x, hx)
        return self.head(out[:, 0]), hx


def _stack(eps):
    """Pad ragged episodes to the max length; return grid/state/action + a validity mask."""
    T = max(len(e) for e in eps)
    n = len(eps)
    grid = np.zeros((n, T, 3, 3), np.int64)
    state = np.zeros((n, T, 2), np.float32)
    act = np.zeros((n, T), np.int64)
    mask = np.zeros((n, T), np.float32)
    for i, e in enumerate(eps):
        for t, s in enumerate(e):
            grid[i, t] = s["grid"]; state[i, t] = s["state"]; act[i, t] = s["action"]; mask[i, t] = 1.0
    return (torch.tensor(grid), torch.tensor(state), torch.tensor(act), torch.tensor(mask))


def train_bc(demos, steps=1500, batch=64, lr=1e-3, seed=0, scramble_obs=False):
    """Clone the forager (masked CE over padded episodes). scramble_obs=True applies a FIXED
    permutation to the flattened obs -> the policy can only learn the marginal action distribution
    (the structured-prior ablation)."""
    torch.manual_seed(seed)
    grid, state, act, mask = _stack(demos)
    m = BCPolicy()
    perm = None
    if scramble_obs:
        rng = np.random.default_rng(seed)
        perm = torch.tensor(rng.permutation(9 * N_OBJ + 2))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = grid.shape[0]
    m.train()
    for it in range(steps):
        b = rng.integers(0, n, batch)
        logits = _fwd_maybe_scrambled(m, grid[b], state[b], perm)
        ce = F.cross_entropy(logits.reshape(-1, N_ACTIONS), act[b].reshape(-1), reduction="none")
        mk = mask[b].reshape(-1)
        loss = (ce * mk).sum() / mk.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    m._perm = perm
    return m


def _fwd_maybe_scrambled(m, grid, state, perm):
    oh = F.one_hot(grid.reshape(*grid.shape[:-2], 9), N_OBJ).float().reshape(*grid.shape[:-2], -1)
    x = torch.cat([oh, state], -1)
    if perm is not None:
        x = x[..., perm]
    h, _ = m.gru(torch.relu(m.enc(x)))
    return m.head(h)


@torch.no_grad()
def rollout(policy, n_episodes=300, temperature=1.0, seed=0, marginal=None, **env_kw):
    """Closed-loop rollouts. policy=None+marginal -> sample marginal action freqs; policy=None+no
    marginal -> uniform random. Returns survival times + per-episode (cell-visits, action-counts)."""
    rng = np.random.default_rng(seed)
    surv, covers, acts = [], [], []
    for _ in range(n_episodes):
        env = LivingGrid(seed=int(rng.integers(1 << 31)), **env_kw)
        o = env.reset()
        hx = torch.zeros(1, 1, policy.gru.hidden_size) if policy is not None else None
        visits, acount = {}, np.zeros(N_ACTIONS)
        done = False
        while not done:
            if policy is not None:
                g = torch.tensor(o["grid"]).long().unsqueeze(0)
                s = torch.tensor(o["state"]).float().unsqueeze(0)
                if getattr(policy, "_perm", None) is not None:
                    logit = _fwd_maybe_scrambled(policy, g.unsqueeze(1), s.unsqueeze(1), policy._perm)[:, 0]
                else:
                    logit, hx = policy.step(g, s, hx)
                p = torch.softmax(logit[0] / temperature, -1).numpy()
                a = int(rng.choice(N_ACTIONS, p=p / p.sum()))
            elif marginal is not None:
                a = int(rng.choice(N_ACTIONS, p=marginal))
            else:
                a = int(rng.integers(N_ACTIONS))
            acount[a] += 1
            visits[tuple(env.pos)] = visits.get(tuple(env.pos), 0) + 1
            o, done, info = env.step(a)
        surv.append(info["t"] if not info["alive"] else env.max_steps)
        covers.append(visits); acts.append(acount)
    return dict(surv=np.array(surv), covers=covers, acts=acts, max_steps=env.max_steps)


def _entropy(counts):
    p = counts / max(1, counts.sum())
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def metrics(roll):
    surv = roll["surv"]; ms = roll["max_steps"]
    cov_ent = np.mean([_entropy(np.array(list(c.values()))) for c in roll["covers"]])
    act_ent = np.mean([_entropy(a) for a in roll["acts"]])
    return dict(median=float(np.median(surv)), mean=float(surv.mean()),
                iqm=_iqm(surv), reached_max=float((surv >= ms).mean()),
                coverage_entropy=round(cov_ent, 3), action_entropy=round(act_ent, 3))


def _iqm(x, lo=0.25, hi=0.75):
    x = np.sort(x); a, b = int(len(x) * lo), int(np.ceil(len(x) * hi))
    return float(x[a:b].mean()) if b > a else float(x.mean())


def _boot_iqm_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    bs = [_iqm(rng.choice(x, len(x), replace=True)) for _ in range(n)]
    return round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)


def _perm_test(a, b, n=5000, seed=0):
    """permutation null on the IQM gap (a-b); returns p(gap >= observed | labels shuffled)."""
    rng = np.random.default_rng(seed)
    obs = _iqm(a) - _iqm(b)
    pool = np.concatenate([a, b]); na = len(a)
    cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        if _iqm(pool[:na]) - _iqm(pool[na:]) >= obs:
            cnt += 1
    return obs, (cnt + 1) / (n + 1)


def main():
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 3
    n_roll = int(sys.argv[sys.argv.index("--rollouts") + 1]) if "--rollouts" in sys.argv else 300
    n_demos = int(sys.argv[sys.argv.index("--demos") + 1]) if "--demos" in sys.argv else 500
    bc_steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 1500
    print("[living] collecting forager demos + training BC (clone; no death/reward term) ...")
    all_rows = {k: [] for k in ("BC", "marginal", "random", "scrambledBC")}
    for seed in range(seeds):
        demos, dsurv = collect_demos(n_episodes=n_demos, seed=seed)
        marg = np.bincount(np.concatenate([[s["action"] for s in e] for e in demos]),
                           minlength=N_ACTIONS).astype(float)
        marg /= marg.sum()
        bc = train_bc(demos, seed=seed, steps=bc_steps)
        scr = train_bc(demos, seed=seed, steps=bc_steps, scramble_obs=True)
        rolls = {
            "BC": rollout(bc, n_roll, seed=1000 + seed),
            "scrambledBC": rollout(scr, n_roll, seed=1000 + seed),
            "marginal": rollout(None, n_roll, seed=1000 + seed, marginal=marg),
            "random": rollout(None, n_roll, seed=1000 + seed),
        }
        for k, r in rolls.items():
            all_rows[k].append((metrics(r), r["surv"]))
        print(f"  seed {seed}: forager-demo median {np.median(dsurv):.0f} | "
              + " ".join(f"{k} {metrics(r)['median']:.0f}" for k, r in rolls.items()))

    print(f"\n=== LIVING-METRICS PILOT ({seeds} seeds x {n_roll} rollouts, max_steps 200, NO death term) ===")
    print(f"{'policy':<13}{'surv median':>12}{'surv IQM':>10}{'reached-max':>12}{'cov-ent':>9}{'act-ent':>9}")
    agg = {}
    for k in ("BC", "scrambledBC", "marginal", "random"):
        med = np.mean([m["median"] for m, _ in all_rows[k]])
        iqm = np.mean([m["iqm"] for m, _ in all_rows[k]])
        rmax = np.mean([m["reached_max"] for m, _ in all_rows[k]])
        ce = np.mean([m["coverage_entropy"] for m, _ in all_rows[k]])
        ae = np.mean([m["action_entropy"] for m, _ in all_rows[k]])
        agg[k] = np.concatenate([s for _, s in all_rows[k]])
        print(f"{k:<13}{med:>12.0f}{iqm:>10.1f}{rmax:>12.0%}{ce:>9.2f}{ae:>9.2f}")

    ci_bc = _boot_iqm_ci(agg["BC"]); ci_rand = _boot_iqm_ci(agg["random"])
    g1, p1 = _perm_test(agg["BC"], agg["random"])
    g2, p2 = _perm_test(agg["BC"], agg["marginal"])
    print(f"\nBC IQM 95% CI {ci_bc} vs random {ci_rand}")
    print(f"H1 BC>>random:   IQM gap {g1:+.1f}  permutation p={p1:.4f}  -> {'PASS' if p1<0.01 else 'FAIL'}")
    print(f"H2 BC>>marginal: IQM gap {g2:+.1f}  permutation p={p2:.4f}  -> {'PASS (structured prior load-bearing)' if p2<0.01 else 'FAIL (survival is just the action mix)'}")
    bc_m = {k: np.mean([mm[k] for mm, _ in all_rows['BC']]) for k in ('action_entropy', 'coverage_entropy')}
    h3 = bc_m['action_entropy'] > 0.5 and bc_m['coverage_entropy'] > 1.0
    print(f"H3 not-degenerate: BC act-ent {bc_m['action_entropy']:.2f}, cov-ent {bc_m['coverage_entropy']:.2f}"
          f" -> {'PASS (alive AND diverse)' if h3 else 'FAIL (alive but collapsed)'}")
    print("\nVERDICT: emergent avoid-death from a cloned viability prior (no death term) is "
          + ("SUPPORTED" if (p1 < 0.01 and p2 < 0.01 and h3) else "NOT fully supported")
          + " on this toy; pilots the metric+falsification design for the LLM/MC scale-up.")


if __name__ == "__main__":
    main()
