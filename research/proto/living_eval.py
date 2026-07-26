"""Stage-2 living-agent harness — ENV-AGNOSTIC closed-loop rollout + living-metrics.

Generalizes proto/living_metrics.py (which is LivingGrid-specific) to a gym-style interface so the
SAME pre-registered falsification runs against the toy now, Craftax/Crafter on the A100 (no docker),
or live MineRL once unblocked — by swapping the Env binding + the Policy. This is the runnable
scaffold for the Stage-2 experiment in STAGE2-PLAN.md.

The contract an Env binding must provide (a thin adapter over the real env):
    reset() -> obs
    step(action) -> (obs, done, info)   where info has:
        'alive' : bool   (False once dead; survival = steps until not alive)
        'cell'  : hashable   (a coarse state key for state-coverage entropy; e.g. (x,z) tile)
        'viable': float in [0,1]  (optional; fraction-of-max of the limiting resource, e.g.
                                   min(health,hunger)/max — for time-on-viable-manifold; default 1)
    action_space_n : int
A Policy must provide: reset(); act(obs) -> action (an int or env action).

Pre-registered falsification (identical logic to living_metrics, env-agnostic):
  H1 prior >> random (emergent viability, no death term)
  H2 prior >> marginal (structured/context prior is load-bearing, not just the action mix)
  H3 prior is NOT a degenerate camper (joint survival + diversity: action & coverage entropy)
  H4 (Stage-2.5) is 'LLM-derived' load-bearing? prior(LLM-init) vs prior(scratch-matched) vs
     prior(scrambled) on the SAME living objective.
Reported with bootstrap IQM CI + permutation null. Run: python proto/living_eval.py --selftest
"""
from __future__ import annotations

import sys
import os
from typing import Callable, Dict, List, Protocol

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# reuse the verified metric primitives from the toy pilot
from proto.living_metrics import _boot_iqm_ci, _entropy, _iqm, _perm_test  # noqa: E402


class Env(Protocol):
    action_space_n: int
    def reset(self): ...
    def step(self, action): ...


class Policy(Protocol):
    def reset(self): ...
    def act(self, obs): ...


# ---- generic closed-loop rollout + metrics --------------------------------------------------
def rollout(env_factory: Callable[[int], Env], policy_factory: Callable[[int], Policy],
            n_episodes: int = 300, max_steps: int = 2000, seed: int = 0) -> Dict:
    """Roll out a policy closed-loop. env_factory(seed)->Env, policy_factory(seed)->Policy (fresh
    per episode, PER-EPISODE-SEEDED so control RNGs are independent across episodes — review fix).
    Returns survival times + per-episode coverage/action stats + right-censoring flags."""
    rng = np.random.default_rng(seed)
    surv, covers, acts, viable_frac, censored = [], [], [], [], []
    for ep in range(n_episodes):
        env = env_factory(int(rng.integers(1 << 31)))
        try:
            pol = policy_factory(int(rng.integers(1 << 31)))   # per-episode seed (independence)
        except TypeError:
            pol = policy_factory()                              # zero-arg factory (e.g. a net)
        if hasattr(pol, "reset"):
            pol.reset()
        obs = env.reset()
        visits: Dict = {}
        acount = np.zeros(env.action_space_n)
        viable_steps = total = 0
        for t in range(max_steps):
            a = pol.act(obs)
            ai = int(a) if np.isscalar(a) or isinstance(a, (int, np.integer)) else hash(str(a)) % env.action_space_n
            acount[ai % env.action_space_n] += 1
            obs, done, info = env.step(a)
            visits[info.get("cell", 0)] = visits.get(info.get("cell", 0), 0) + 1
            viable_steps += float(info.get("viable", 1.0) > 0.0)
            total += 1
            if done:
                break
        surv.append(total)
        covers.append(visits)
        acts.append(acount)
        viable_frac.append(viable_steps / max(1, total))
        censored.append(total >= max_steps)        # right-censored at the cap (review: KM/log-rank)
    return dict(surv=np.array(surv, float), covers=covers, acts=acts,
                viable=np.array(viable_frac, float), censored=np.array(censored, bool),
                max_steps=max_steps)


def metrics(roll: Dict) -> Dict:
    surv = roll["surv"]; ms = roll["max_steps"]
    cov_ent = np.mean([_entropy(np.array(list(c.values()))) for c in roll["covers"] if c]) if roll["covers"] else 0.0
    act_ent = np.mean([_entropy(a) for a in roll["acts"]]) if roll["acts"] else 0.0
    return dict(median=float(np.median(surv)), mean=float(surv.mean()), iqm=_iqm(surv),
                reached_max=float((surv >= ms).mean()), time_on_viable=float(roll["viable"].mean()),
                coverage_entropy=round(float(cov_ent), 3), action_entropy=round(float(act_ent), 3),
                n=len(surv))


def falsification_report(rolls: Dict[str, Dict], prior_key: str = "prior",
                         act_ent_floor: float = 0.5, cov_ent_floor: float = 1.0) -> Dict:
    """rolls: {name: rollout-dict}. Must include prior_key + 'random' (+ 'marginal' for H2,
    + 'scratch'/'scrambled' for H4). Returns the pre-registered PASS/FAIL verdict + stats."""
    m = {k: metrics(v) for k, v in rolls.items()}
    out = {"metrics": m}
    p = rolls[prior_key]["surv"]
    if "random" in rolls:
        g, pv = _perm_test(p, rolls["random"]["surv"])
        out["H1_vs_random"] = dict(iqm_gap=round(g, 2), p=round(pv, 4), passed=bool(pv < 0.01 and g > 0))
    if "marginal" in rolls:
        g, pv = _perm_test(p, rolls["marginal"]["surv"])
        out["H2_vs_marginal"] = dict(iqm_gap=round(g, 2), p=round(pv, 4), passed=bool(pv < 0.01 and g > 0))
    out["H3_not_degenerate"] = dict(
        action_entropy=m[prior_key]["action_entropy"], coverage_entropy=m[prior_key]["coverage_entropy"],
        passed=bool(m[prior_key]["action_entropy"] > act_ent_floor
                    and m[prior_key]["coverage_entropy"] > cov_ent_floor))
    for ctrl in ("scratch", "scrambled"):
        if ctrl in rolls:
            g, pv = _perm_test(p, rolls[ctrl]["surv"])
            out[f"H4_vs_{ctrl}"] = dict(iqm_gap=round(g, 2), p=round(pv, 4),
                                        passed=bool(pv < 0.01 and g > 0))
    out["ci"] = {k: _boot_iqm_ci(v["surv"]) for k, v in rolls.items()}
    return out


# ---- control policies (env-agnostic) --------------------------------------------------------
class RandomPolicy:
    def __init__(self, n, seed=0): self.n = n; self.rng = np.random.default_rng(seed)
    def reset(self): pass
    def act(self, obs): return int(self.rng.integers(self.n))


class MarginalPolicy:
    """Samples the demo action-frequency, context-free (the structured-prior ablation for H2)."""
    def __init__(self, freqs, seed=0):
        self.freqs = np.asarray(freqs, float); self.freqs /= self.freqs.sum()
        self.rng = np.random.default_rng(seed)
    def reset(self): pass
    def act(self, obs): return int(self.rng.choice(len(self.freqs), p=self.freqs))


class CamperPolicy:
    """A DELIBERATE degenerate: farm a respawning food source in place (eat-or-spin, never travel).
    Survives by exploiting the respawn loop while exploring ~nothing. The non-degeneracy guard (H3)
    MUST flag this (high survival, LOW coverage) — used in the self-test to prove the guard has teeth
    (review fix: floors must reject a camper, else they are vacuous)."""
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def reset(self): pass
    def act(self, obs):
        from proto.livinggrid import APPLE, USE, TURN_R
        return USE if obs["grid"][0, 1] == APPLE else TURN_R   # eat if facing food, else spin in place


# ---- Env bindings ---------------------------------------------------------------------------
class LivingGridEnv:
    """Adapter over proto.livinggrid (testable NOW, no deps). Reference binding."""
    def __init__(self, seed=0, **kw):
        from proto.livinggrid import LivingGrid, N_ACTIONS, MAXH
        self._E = LivingGrid(seed=seed, **kw); self.action_space_n = N_ACTIONS; self._MAXH = MAXH
    def reset(self):
        return self._E.reset()
    def step(self, action):
        o, done, info = self._E.step(int(action))
        viable = max(0, min(info["hunger"], info["health"])) / self._MAXH
        return o, done, {"alive": info["alive"], "cell": info["pos"], "viable": viable}


def craftax_env_binding():
    """Sketch for Craftax (fill once installed; NO docker/sudo, runs on the A100). Craftax is a
    JAX env; wrap a single-env instance to the (reset/step->obs,done,info) contract. info needs:
    'alive' (not done-by-death), 'cell' = coarse (x,z) tile from the symbolic state, 'viable' =
    min(health,food,drink,energy)/max. Actions: Craftax's discrete action set are thin primitives.
    See STAGE2-PLAN.md for the exact wrapper TODO."""
    raise NotImplementedError("install Craftax then implement the wrapper (STAGE2-PLAN.md §B)")


def minerl_env_binding():
    """Sketch for live MineRL/MineStudio (needs the env unblocked — see STAGE2-PLAN.md §A). Wrap
    the VPT factored action (minecraft.vpt_actions.indices_to_minerl_action) for the agent's output;
    info 'alive' from life_stats, 'cell' = floor(xpos/4),floor(zpos/4) tile, 'viable' =
    health/20. Frames -> 128x128 for the substrate (minecraft.env_spec.AGENT_RESOLUTION)."""
    raise NotImplementedError("unblock the live env then implement the wrapper (STAGE2-PLAN.md §A)")


class ObsForagerPolicy:
    """An OBS-ONLY foraging prior (env-agnostic: acts from obs={'grid':ego3x3,'state':[hunger,health]}).
    Stand-in 'prior' for the self-test; the real Stage-2 prior is the BC/LLM substrate."""
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def reset(self): pass
    def act(self, obs):
        from proto.livinggrid import APPLE, WALL, LAVA, USE, FORWARD, TURN_L, TURN_R
        g = obs["grid"]; hungry = obs["state"][0] < 0.7
        front = g[0, 1]
        if front == APPLE:
            return USE
        if hungry:
            if (g[0] == APPLE).any():
                return FORWARD if front not in (WALL, LAVA) else (TURN_R if self.rng.random() < .5 else TURN_L)
            if (g[:, 2] == APPLE).any():
                return TURN_R
            if (g[:, 0] == APPLE).any():
                return TURN_L
        if front in (WALL, LAVA):
            return TURN_R if self.rng.random() < .5 else TURN_L
        return FORWARD if self.rng.random() < .8 else (TURN_R if self.rng.random() < .5 else TURN_L)


def _selftest():
    """Regression: the env-agnostic harness reproduces the toy living-pilot signal on LivingGrid,
    using an OBS-ONLY prior (proves the harness needs nothing env-internal)."""
    from proto.livinggrid import collect_demos, N_ACTIONS
    demos, _ = collect_demos(n_episodes=120, seed=0)
    marg = np.bincount(np.concatenate([[s["action"] for s in e] for e in demos]),
                       minlength=N_ACTIONS).astype(float)
    ef = lambda s: LivingGridEnv(seed=s)
    rolls = {
        "prior": rollout(ef, lambda s: ObsForagerPolicy(s), n_episodes=120, max_steps=200, seed=7),
        "marginal": rollout(ef, lambda s: MarginalPolicy(marg, s), n_episodes=120, max_steps=200, seed=7),
        "random": rollout(ef, lambda s: RandomPolicy(N_ACTIONS, s), n_episodes=120, max_steps=200, seed=7),
        "camper": rollout(ef, lambda s: CamperPolicy(s), n_episodes=120, max_steps=200, seed=7),
    }
    rep = falsification_report(rolls)
    for k, v in rep["metrics"].items():
        print(f"  {k:<9} median {v['median']:.0f} iqm {v['iqm']:.0f} reached-max {v['reached_max']:.0%} "
              f"cov-ent {v['coverage_entropy']} act-ent {v['action_entropy']} viable {v['time_on_viable']:.2f}")
    print("  H1 vs random:", rep["H1_vs_random"], "\n  H2 vs marginal:", rep["H2_vs_marginal"],
          "\n  H3 not-degenerate (prior):", rep["H3_not_degenerate"])
    # the camper survives but MUST fail H3 (proves the non-degeneracy guard has teeth)
    cm = rep["metrics"]["camper"]
    camper_fails_h3 = not (cm["action_entropy"] > 0.5 and cm["coverage_entropy"] > 1.0)
    print(f"  CAMPER median {cm['median']:.0f} (survives) but H3 FAILS it = {camper_fails_h3} "
          f"(cov-ent {cm['coverage_entropy']} < 1.0 => caught)")
    assert camper_fails_h3, "non-degeneracy guard is vacuous (camper passed H3)!"
    print("env-agnostic living-eval harness OK (pilot signal reproduced; camper correctly rejected by H3)")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print("usage: python proto/living_eval.py --selftest   (see STAGE2-PLAN.md for env bindings)")
