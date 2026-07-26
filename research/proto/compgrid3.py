"""CompGrid3 — a THREE-factor CompGrid (2026-06-11).

The 2-factor CompGrid + disentangle ladder established: held-out compositional behavior needs the
CONJUNCTION of separate per-factor recurrent slots x a per-factor readout (hard_slots 0.845,
soft_slots 0.522; single/single_factored/slots_joint all ~chance). This generalizes that test to
THREE independent hidden factors — the lit-review's "replicate with 3+ factors" ask, which (a)
escapes the single-toy/2-factor objection and (b) sharpens the "does the substrate DISCOVER the
factor structure" question: with 3 factors a learned router must find a 3-way slot<->factor
assignment, and held-out combinations are novel 3-way conjunctions whose pairwise marginals are
all seen in training.

f1,f2,f3 in {0,1,2} (27 combos). use on CUE_k reveals f_k; use on TARGET reveals all three.
Factored outcome [onehot(f1),onehot(f2),onehot(f3)] (9-dim) so every channel trains even for
held-out combos. Held-out = {(a,b,c): c==(a+b)%3} (9 combos): every fi value and every (fi,fj)
PAIR still appears in training, so a held-out target-use is a genuinely novel 3-way conjunction.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

EMPTY, WALL, CUE1, CUE2, CUE3, TARGET = 0, 1, 2, 3, 4, 5
N_OBJ = 6
CUES = (CUE1, CUE2, CUE3)
OBJ_NAMES = ["empty", "wall", "cue1", "cue2", "cue3", "target"]

TURN_L, TURN_R, FORWARD, USE = 0, 1, 2, 3
N_ACTIONS = 4

N_FACTORS = 3
NF = 3                                            # values per factor
OUT_DIM = N_FACTORS * NF                          # 9
F_SLICES = [slice(k * NF, (k + 1) * NF) for k in range(N_FACTORS)]

ALL_COMBOS = [(a, b, c) for a in range(NF) for b in range(NF) for c in range(NF)]
N_COMBO = NF ** N_FACTORS                         # 27

# Held-out sets at different NOVELTY ORDERS (this is the key experimental variable):
#   "diag" : c==(a+b)%3  -> 9 triples; every value AND every PAIR still appears in training, so a
#            held-out triple is novel only at 3rd order (full pairwise scaffold). Prediction: even
#            a monolithic joint head composes (it can assemble the triple from seen pairs).
#   "pair" : all (0,0,*) -> the (f1=0,f2=0) OUTPUT pair NEVER appears in training (2nd-order novel,
#            like the 2-factor Latin-square's held-out pair). Prediction: a joint head fails (must
#            produce an unseen pair) while a per-factor readout still succeeds. Isolates held-out
#            ORDER from factor COUNT within one world.
HELDOUT_SETS = {
    "diag": [(a, b, c) for (a, b, c) in ALL_COMBOS if c == (a + b) % 3],
    "pair": [(0, 0, c) for c in range(NF)],
}
DEFAULT_HELDOUT = HELDOUT_SETS["diag"]

DVEC = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])


class CompGrid3:
    def __init__(self, allowed_combos: Sequence[Tuple[int, int, int]], size: int = 8,
                 view_radius: int = 1, max_steps: int = 80, n_each: int = 2, seed: int = 0):
        self.size = size
        self.R = view_radius
        self.max_steps = max_steps
        self.n_each = n_each
        self.allowed = list(allowed_combos)
        self.rng = np.random.default_rng(seed)

    def reset(self) -> Dict:
        self.f = list(self.allowed[self.rng.integers(len(self.allowed))])      # hidden (f1,f2,f3)
        g = np.full((self.size, self.size), EMPTY, dtype=np.int64)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
        free = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)]
        self.rng.shuffle(free)
        it = iter(free)
        for obj in (CUE1, CUE2, CUE3, TARGET):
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
        return {"grid": self._ego_view(),
                "state": np.array([self.t / self.max_steps], dtype=np.float32)}

    def _respawn(self, obj):
        spots = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)
                 if self.grid[r, c] == EMPTY and not np.array_equal(self.pos, (r, c))]
        if spots:
            r, c = spots[self.rng.integers(len(spots))]
            self.grid[r, c] = obj

    def step(self, action: int):
        self.t += 1
        outcome = np.zeros(OUT_DIM, dtype=np.float32)
        used = 0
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
            if obj in CUES:
                k = CUES.index(obj)
                outcome[F_SLICES[k].start + self.f[k]] = 1.0; used = obj
            elif obj == TARGET:
                for k in range(N_FACTORS):
                    outcome[F_SLICES[k].start + self.f[k]] = 1.0
                used = TARGET
            if used:
                self.grid[fr, fc] = EMPTY; self._respawn(obj)
        done = self.t >= self.max_steps
        info = {"f": tuple(self.f), "outcome": outcome, "used": used, "action": action}
        return self._obs(), 0.0, done, info


def scripted_policy(env: CompGrid3, rng, used_cues: set, epsilon: float = 0.2) -> int:
    """Reveal all CUES early, then use targets -> most first-target-uses have all 3 factors known."""
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    fr, fc = env._front()
    front = env.grid[fr, fc]
    if front in CUES:
        return USE
    if front == TARGET:
        return USE if set(CUES) <= used_cues else (TURN_L if rng.random() < 0.5 else TURN_R)
    if front == EMPTY:
        return FORWARD if rng.random() < 0.7 else (TURN_L if rng.random() < 0.5 else TURN_R)
    return TURN_L if rng.random() < 0.5 else TURN_R


def collect_episodes(allowed_combos, n_episodes: int = 800, seed: int = 0, epsilon: float = 0.2,
                     **env_kw) -> List[List[Dict]]:
    rng = np.random.default_rng(seed)
    episodes: List[List[Dict]] = []
    for _ in range(n_episodes):
        env = CompGrid3(allowed_combos, seed=int(rng.integers(1 << 31)), **env_kw)
        o = env.reset()
        steps: List[Dict] = []
        prev_action = N_ACTIONS
        prev_outcome = np.zeros(OUT_DIM, dtype=np.float32)
        n_cue = [0, 0, 0]; n_tg = 0
        used_cues: set = set()
        done = False
        while not done:
            a = scripted_policy(env, rng, used_cues, epsilon)
            o2, _r, done, info = env.step(a)
            steps.append(dict(grid=o["grid"], state=o["state"], action=a,
                              outcome=info["outcome"], prev_action=prev_action,
                              prev_outcome=prev_outcome.copy(),
                              f1=info["f"][0], f2=info["f"][1], f3=info["f"][2],
                              used=info["used"], n_prior_cue1=n_cue[0], n_prior_cue2=n_cue[1],
                              n_prior_cue3=n_cue[2], n_prior_target=n_tg))
            prev_action = a
            prev_outcome = info["outcome"].copy()
            if info["used"] in CUES:
                k = CUES.index(info["used"]); n_cue[k] += 1; used_cues.add(info["used"])
            elif info["used"] == TARGET:
                n_tg += 1
            o = o2
        episodes.append(steps)
    return episodes


if __name__ == "__main__":
    import collections
    seen = [c for c in ALL_COMBOS if c not in DEFAULT_HELDOUT]
    print(f"compgrid3: {len(ALL_COMBOS)} combos, {len(DEFAULT_HELDOUT)} held-out, {len(seen)} seen")
    # verify every value and every pair is covered in training
    for k in range(N_FACTORS):
        vals = {c[k] for c in seen}
        assert vals == {0, 1, 2}, (k, vals)
    for (i, j) in ((0, 1), (0, 2), (1, 2)):
        pairs = {(c[i], c[j]) for c in seen}
        assert len(pairs) == 9, (i, j, len(pairs))
    print("coverage OK: all values + all pairs appear in training (held-out = novel 3-way combos)")
    eps = collect_episodes(seen, n_episodes=120)
    tg = [s for e in eps for s in e if s["used"] == TARGET]
    first = [s for s in tg if s["n_prior_target"] == 0 and s["n_prior_cue1"] >= 1
             and s["n_prior_cue2"] >= 1 and s["n_prior_cue3"] >= 1]
    print(f"{len(eps)} eps, {len(tg)} target-uses, {len(first)} first-target-uses w/ all 3 cues "
          f"(zero-shot regime); joint chance = {1/N_COMBO:.3f}")
    print("obs ids:", sorted({int(v) for e in eps for s in e for v in s['grid'].ravel()}))
