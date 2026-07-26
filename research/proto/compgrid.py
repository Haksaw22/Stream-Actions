"""CompGrid -- a partially-observed gridworld whose hidden context is COMPOSITIONAL.

LatentGrid showed the substrate can infer a SINGLE hidden mode from history. The original thesis,
though, is compositional ("king-man+woman=queen" for actions): meaning should COMPOSE. CompGrid
tests exactly that, confound-free (the factors are inferred, never in the obs).

Two independent hidden factors per episode: f1 in {0,1,2} and f2 in {0,1,2} (9 combos). The thin
`use` primitive is polysemous by the OBSERVED object it faces AND the INFERRED factors:
  use on CUE1   -> reveals f1   (outcome[0:3]   = onehot(f1))
  use on CUE2   -> reveals f2   (outcome[3:6]   = onehot(f2))
  use on TARGET -> the COMPOSITION (outcome[6:15] = onehot(3*f1 + f2))
The object TYPE (cue1/cue2/target) is visible; the factor VALUES are hidden. So to predict a
TARGET outcome the model must have inferred BOTH factors from earlier cue-uses and COMPOSE them.

The test: hold out a set of (f1,f2) COMBINATIONS from training entirely. At test on a held-out
combo, can the model predict the TARGET outcome zero-shot -- by composing the separately-learned
factor representations -- at the first target-use (no target evidence yet, both cues seen)? That
is genuine compositional generalization, and it cannot be an obs readout (factors not in obs) or a
prev_outcome copy (the held-out combo's target outcome was never observed, in training or before
the first target-use).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

EMPTY, WALL, CUE1, CUE2, TARGET = 0, 1, 2, 3, 4
N_OBJ = 5
OBJ_NAMES = ["empty", "wall", "cue1", "cue2", "target"]

TURN_L, TURN_R, FORWARD, USE = 0, 1, 2, 3
N_ACTIONS = 4

N_F1 = N_F2 = 3
N_COMBO = N_F1 * N_F2                          # 9 (label only, for grouping/analogy)
# FACTORED outcome space [onehot(f1), onehot(f2)] so every output component is trained even for
# held-out COMBINATIONS (a 9-way joint code would never activate a held-out channel in training
# -> rigged to fail). The compositional test is whether the model jointly produces both inferred
# factors for an unseen combination (systematicity), not whether it can fire a never-trained unit.
OUT_DIM = N_F1 + N_F2                          # 6
F1_SLICE, F2_SLICE = slice(0, 3), slice(3, 6)

ALL_COMBOS = [(a, b) for a in range(N_F1) for b in range(N_F2)]
# default held-out set: a Latin-square diagonal -> every f1 and every f2 still appears in training
DEFAULT_HELDOUT = [(0, 2), (1, 0), (2, 1)]

DVEC = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])


class CompGrid:
    def __init__(self, allowed_combos: Sequence[Tuple[int, int]], size: int = 7,
                 view_radius: int = 1, max_steps: int = 60, n_each: int = 2, seed: int = 0):
        self.size = size
        self.R = view_radius
        self.max_steps = max_steps
        self.n_each = n_each
        self.allowed = list(allowed_combos)
        self.rng = np.random.default_rng(seed)

    def reset(self) -> Dict:
        self.f1, self.f2 = self.allowed[self.rng.integers(len(self.allowed))]   # hidden
        g = np.full((self.size, self.size), EMPTY, dtype=np.int64)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
        free = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)]
        self.rng.shuffle(free)
        it = iter(free)
        for obj in (CUE1, CUE2, TARGET):
            for _ in range(self.n_each):
                r, c = next(it); g[r, c] = obj
        self.grid = g
        self.pos = np.array(next(it))
        self.dir = int(self.rng.integers(4))
        self.t = 0
        return self._obs()

    def _front(self):
        return tuple(self.pos + DVEC[self.dir])

    def _ego_view(self) -> np.ndarray:
        R = self.R
        fwd, right = DVEC[self.dir], DVEC[(self.dir + 1) % 4]
        view = np.full((2 * R + 1, 2 * R + 1), WALL, dtype=np.int64)
        for vr in range(2 * R + 1):
            for vc in range(2 * R + 1):
                cell = self.pos + (R - vr) * fwd + (vc - R) * right
                if 0 <= cell[0] < self.size and 0 <= cell[1] < self.size:
                    view[vr, vc] = self.grid[cell[0], cell[1]]
        return view

    def _obs(self) -> Dict:
        # object TYPES are visible; factor VALUES (f1,f2) are hidden. state is a constant placeholder.
        return {"grid": self._ego_view(), "state": np.array([self.t / self.max_steps],
                                                            dtype=np.float32)}

    def _respawn(self, obj):
        spots = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)
                 if self.grid[r, c] == EMPTY and not np.array_equal(self.pos, (r, c))]
        if spots:
            r, c = spots[self.rng.integers(len(spots))]
            self.grid[r, c] = obj

    def step(self, action: int):
        self.t += 1
        outcome = np.zeros(OUT_DIM, dtype=np.float32)
        used = 0                                     # which object type was used (0=none/CUE1.. )
        if action == TURN_L:
            self.dir = (self.dir - 1) % 4
        elif action == TURN_R:
            self.dir = (self.dir + 1) % 4
        elif action == FORWARD:
            fr, fc = self._front()
            if self.grid[fr, fc] == EMPTY:
                self.pos = np.array([fr, fc])
        elif action == USE:
            fr, fc = self._front()
            obj = self.grid[fr, fc]
            if obj == CUE1:                          # reveals f1 only
                outcome[F1_SLICE.start + self.f1] = 1.0; used = CUE1
            elif obj == CUE2:                        # reveals f2 only
                outcome[F2_SLICE.start + self.f2] = 1.0; used = CUE2
            elif obj == TARGET:                      # the COMPOSITION: both factors jointly
                outcome[F1_SLICE.start + self.f1] = 1.0
                outcome[F2_SLICE.start + self.f2] = 1.0; used = TARGET
            if used:
                self.grid[fr, fc] = EMPTY; self._respawn(obj)
        done = self.t >= self.max_steps
        info = {"f1": self.f1, "f2": self.f2, "combo": 3 * self.f1 + self.f2,
                "outcome": outcome, "used": used, "action": action}
        return self._obs(), 0.0, done, info


def scripted_policy(env: CompGrid, rng: np.random.Generator, used_cues: set,
                    epsilon: float = 0.2) -> int:
    """Bias: reveal BOTH cues early, then use targets -> most first-target-uses occur with both
    factors already inferable (clean zero-shot composition samples)."""
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    fr, fc = env._front()
    front = env.grid[fr, fc]
    if front in (CUE1, CUE2):
        return USE                                   # always (re)reveal a faced cue
    if front == TARGET:
        return USE if {CUE1, CUE2} <= used_cues else (TURN_L if rng.random() < 0.5 else TURN_R)
    if front == EMPTY:
        return FORWARD if rng.random() < 0.7 else (TURN_L if rng.random() < 0.5 else TURN_R)
    return TURN_L if rng.random() < 0.5 else TURN_R


def collect_episodes(allowed_combos, n_episodes: int = 600, seed: int = 0, epsilon: float = 0.2,
                     **env_kw) -> List[List[Dict]]:
    """-> list of episodes of per-step dicts with history features + per-type prior-use counts."""
    rng = np.random.default_rng(seed)
    episodes: List[List[Dict]] = []
    for _ in range(n_episodes):
        env = CompGrid(allowed_combos, seed=int(rng.integers(1 << 31)), **env_kw)
        o = env.reset()
        steps: List[Dict] = []
        prev_action = N_ACTIONS
        prev_outcome = np.zeros(OUT_DIM, dtype=np.float32)
        n_c1 = n_c2 = n_tg = 0
        used_cues: set = set()
        done = False
        while not done:
            a = scripted_policy(env, rng, used_cues, epsilon)
            o2, _r, done, info = env.step(a)
            steps.append(dict(grid=o["grid"], state=o["state"], action=a,
                              outcome=info["outcome"], prev_action=prev_action,
                              prev_outcome=prev_outcome.copy(), f1=info["f1"], f2=info["f2"],
                              combo=info["combo"], used=info["used"],
                              n_prior_cue1=n_c1, n_prior_cue2=n_c2, n_prior_target=n_tg))
            prev_action = a
            prev_outcome = info["outcome"].copy()
            if info["used"] == CUE1:
                n_c1 += 1; used_cues.add(CUE1)
            elif info["used"] == CUE2:
                n_c2 += 1; used_cues.add(CUE2)
            elif info["used"] == TARGET:
                n_tg += 1
            o = o2
        episodes.append(steps)
    return episodes


if __name__ == "__main__":
    import collections
    seen = [c for c in ALL_COMBOS if c not in DEFAULT_HELDOUT]
    eps = collect_episodes(seen, n_episodes=120)
    tg = [s for e in eps for s in e if s["used"] == TARGET]
    # how many target-uses occur with BOTH cues already revealed (the composition regime)
    both = [s for s in tg if s["n_prior_cue1"] >= 1 and s["n_prior_cue2"] >= 1]
    first = [s for s in both if s["n_prior_target"] == 0]
    combos = collections.Counter((s["f1"], s["f2"]) for s in tg)
    print(f"compgrid OK: {len(eps)} eps, {len(tg)} target-uses, {len(both)} with both cues known, "
          f"{len(first)} FIRST-target-uses w/ both cues (zero-shot regime).")
    print("train combos covered:", sorted(combos.keys()))
    print("obs ids present:", sorted({int(v) for e in eps for s in e for v in s['grid'].ravel()}))
