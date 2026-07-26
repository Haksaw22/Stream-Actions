"""LivingGrid — a minimal CLOSED-LOOP survival world for piloting "living / freedom" metrics.

The project's stated end-goal (open-ended, no-objective, avoid-death-EMERGENT behaviour) has had
zero experiments. This is the smallest world that lets us pilot the falsification design the lit
review recommended: roll out a behaviour PRIOR with NO death/objective term and ask whether it
nonetheless stays alive and behaves diversely — and whether a STRUCTURED prior is load-bearing
(vs random / scrambled controls). Closed-loop (the policy acts; the env responds), unlike the
forward-model toys.

Dynamics (thin primitives, no reward anywhere):
  - agent has pos, dir, hunger (start 20, -1/step), health (start 10).
  - APPLE cells: USE while facing one -> hunger = min(MAXH, hunger+8); apple respawns elsewhere.
  - LAVA cells: stepping onto one -> health -= 5.
  - death when hunger<=0 OR health<=0; episode also ends at max_steps (survived).
  - actions: TURN_L, TURN_R, FORWARD, USE (4 thin primitives).
  - obs: ego 3x3 view of cell types + scalar (hunger/MAXH, health/MAXH).

The SCRIPTED FORAGER (for BC demos) is the "viable" behaviour to clone: eat when facing food,
seek food when hungry, wander otherwise, step away from lava. It is NOT optimal and dies sometimes
— so cloning it and surviving is a genuine (falsifiable) emergence test, not a rigged one.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

EMPTY, WALL, APPLE, LAVA = 0, 1, 2, 3
N_OBJ = 4
TURN_L, TURN_R, FORWARD, USE = 0, 1, 2, 3
N_ACTIONS = 4
MAXH = 20
DVEC = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])


class LivingGrid:
    def __init__(self, size: int = 7, n_apple: int = 6, n_lava: int = 2, max_steps: int = 200,
                 seed: int = 0):
        self.size = size
        self.n_apple = n_apple
        self.n_lava = n_lava
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

    def reset(self) -> Dict:
        g = np.full((self.size, self.size), EMPTY, dtype=np.int64)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
        free = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)]
        self.rng.shuffle(free)
        it = iter(free)
        for _ in range(self.n_lava):
            r, c = next(it); g[r, c] = LAVA
        for _ in range(self.n_apple):
            r, c = next(it); g[r, c] = APPLE
        self.grid = g
        self.pos = np.array(next(it))
        self.dir = int(self.rng.integers(4))
        self.hunger = 20
        self.health = 10
        self.t = 0
        self.alive = True
        return self._obs()

    def _front(self):
        return tuple(self.pos + DVEC[self.dir])

    def _ego(self) -> np.ndarray:
        R = 1
        fwd, right = DVEC[self.dir], DVEC[(self.dir + 1) % 4]
        view = np.full((3, 3), WALL, dtype=np.int64)
        for vr in range(3):
            for vc in range(3):
                cell = self.pos + (R - vr) * fwd + (vc - R) * right
                if 0 <= cell[0] < self.size and 0 <= cell[1] < self.size:
                    view[vr, vc] = self.grid[cell[0], cell[1]]
        return view

    def _obs(self) -> Dict:
        return {"grid": self._ego(),
                "state": np.array([self.hunger / MAXH, self.health / MAXH], dtype=np.float32)}

    def _respawn(self, obj):
        spots = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)
                 if self.grid[r, c] == EMPTY and not np.array_equal(self.pos, (r, c))]
        if spots:
            r, c = spots[self.rng.integers(len(spots))]
            self.grid[r, c] = obj

    def step(self, action: int):
        self.t += 1
        self.hunger -= 1
        if action == TURN_L:
            self.dir = (self.dir - 1) % 4
        elif action == TURN_R:
            self.dir = (self.dir + 1) % 4
        elif action == FORWARD:
            fr, fc = self._front()
            cell = self.grid[fr, fc]
            if cell != WALL:
                self.pos = np.array([fr, fc])
                if cell == LAVA:
                    self.health -= 5
        elif action == USE:
            fr, fc = self._front()
            if self.grid[fr, fc] == APPLE:
                self.hunger = min(MAXH, self.hunger + 10)
                self.grid[fr, fc] = EMPTY
                self._respawn(APPLE)
        if self.hunger <= 0 or self.health <= 0:
            self.alive = False
        done = (not self.alive) or self.t >= self.max_steps
        return self._obs(), done, {"alive": self.alive, "t": self.t,
                                   "hunger": self.hunger, "health": self.health,
                                   "pos": tuple(self.pos)}


def forager_policy(env: LivingGrid, rng: np.random.Generator, epsilon: float = 0.1) -> int:
    """Viable-but-imperfect scripted behaviour to clone. Eat facing food; if hungry, turn toward
    visible food; avoid stepping into lava; else wander forward. NOT optimal (dies sometimes)."""
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    view = env._ego()
    front = view[1, 1] if False else env.grid[env._front()[0], env._front()[1]]
    if front == APPLE:
        return USE
    # if hungry and an apple is visible in the ego view, steer toward it
    if env.hunger < 14:
        # apple to the front row?
        if (view[0] == APPLE).any():
            return FORWARD if front != WALL and front != LAVA else (TURN_L if rng.random() < .5 else TURN_R)
        if (view[:, 2] == APPLE).any():   # to the right
            return TURN_R
        if (view[:, 0] == APPLE).any():   # to the left
            return TURN_L
    if front == LAVA or front == WALL:
        return TURN_L if rng.random() < 0.5 else TURN_R
    return FORWARD if rng.random() < 0.8 else (TURN_L if rng.random() < 0.5 else TURN_R)


def collect_demos(n_episodes: int = 400, seed: int = 0, epsilon: float = 0.1, **env_kw):
    """Forager rollouts -> list of episodes of per-step dicts (obs + action). For BC."""
    rng = np.random.default_rng(seed)
    eps: List[List[Dict]] = []
    surv = []
    for _ in range(n_episodes):
        env = LivingGrid(seed=int(rng.integers(1 << 31)), **env_kw)
        o = env.reset()
        steps, done = [], False
        while not done:
            a = forager_policy(env, rng, epsilon)
            steps.append(dict(grid=o["grid"], state=o["state"], action=a))
            o, done, info = env.step(a)
        eps.append(steps); surv.append(info["t"] if not info["alive"] else env.max_steps)
        for s in steps:  # mark survived-to-end flag per episode (for diagnostics)
            s["ep_survived"] = info["alive"]
    return eps, np.array(surv)


if __name__ == "__main__":
    # sanity: forager should outlive a random policy (the falsification must be non-trivial)
    eps, surv = collect_demos(n_episodes=200, seed=0)
    rng = np.random.default_rng(1)
    rnd = []
    for _ in range(200):
        env = LivingGrid(seed=int(rng.integers(1 << 31)))
        env.reset(); done = False
        while not done:
            _o, done, info = env.step(int(rng.integers(N_ACTIONS)))
        rnd.append(info["t"])
    rnd = np.array(rnd)
    print(f"LivingGrid OK: forager survival median {np.median(surv):.0f} (mean {surv.mean():.1f}, "
          f"reached-max {(surv>=200).mean():.0%}) vs RANDOM median {np.median(rnd):.0f} "
          f"(mean {rnd.mean():.1f}, reached-max {(rnd>=200).mean():.0%}); max_steps 200")
    print("  -> forager must clearly outlive random for the BC emergence test to be meaningful.")
