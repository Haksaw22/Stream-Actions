"""LatentGrid -- a PARTIALLY-OBSERVED gridworld for the corrected emergence test.

The single-step UseGrid let the meaning of `use` be read straight off the observed front cell,
so the "analogy" was solved equally well by a zero-action obs token (see proto/run_control.py).
That toy cannot distinguish emergent action meaning from an obs readout.

LatentGrid removes that escape hatch. Every target looks IDENTICAL, and what `use` *does* is set
by a hidden per-episode `mode` in {EAT, OPEN, ATTACK, LOOT} that is NEVER in the observation. The
only way to know what `use` means this episode is to remember what `use` *did* earlier -- i.e. to
INFER the mode from the history of (action, outcome) pairs. So `use`'s context-dependent meaning
must emerge in a RECURRENT state, not be copied from the current obs. This matches the real thesis
(meaning = thin primitive x inferred context) and Minecraft's partial-observability regime.

Per step the agent observes: the ego grid view (targets indistinguishable), a mode-independent
survival state, and -- as the channel that carries history -- the PREVIOUS action and the PREVIOUS
outcome (the 4-d mode-counter delta it just caused). The current outcome is the prediction target,
never an input at its own step. Before the first `use`, the mode is genuinely unknowable.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

EMPTY, WALL, TARGET = 0, 1, 2
N_OBJ = 3
OBJ_NAMES = ["empty", "wall", "target"]

TURN_L, TURN_R, FORWARD, USE = 0, 1, 2, 3
N_ACTIONS = 4
ACTION_NAMES = ["turn_left", "turn_right", "forward", "use"]

# hidden per-episode mode -> which latent counter `use` ticks (the polysemy of `use`)
MODES = ["eat", "open", "attack", "loot"]
N_MODES = 4

DVEC = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])  # N,E,S,W


class LatentGrid:
    def __init__(self, size: int = 7, view_radius: int = 1, max_steps: int = 40,
                 n_target: int = 5, seed: int = 0):
        self.size = size
        self.R = view_radius
        self.max_steps = max_steps
        self.n_target = n_target
        self.rng = np.random.default_rng(seed)

    def reset(self) -> Dict:
        self.mode = int(self.rng.integers(N_MODES))      # hidden, NOT observable
        g = np.full((self.size, self.size), EMPTY, dtype=np.int64)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
        self._free = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)]
        self.rng.shuffle(self._free)
        it = iter(self._free)
        for _ in range(self.n_target):
            r, c = next(it)
            g[r, c] = TARGET
        self.grid = g
        self.pos = np.array(next(it))
        self.dir = int(self.rng.integers(4))
        self.food_level = 9
        self.hp = 9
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
                ahead, side = R - vr, vc - R
                cell = self.pos + ahead * fwd + side * right
                if 0 <= cell[0] < self.size and 0 <= cell[1] < self.size:
                    view[vr, vc] = self.grid[cell[0], cell[1]]
        return view

    def _obs(self) -> Dict:
        # survival state is mode-INDEPENDENT (EAT mode does NOT refill food); no mode leak.
        state = np.array([self.food_level / 9.0, self.hp / 9.0], dtype=np.float32)
        return {"grid": self._ego_view(), "state": state}

    def _respawn_target(self):
        spots = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)
                 if self.grid[r, c] == EMPTY and not np.array_equal(self.pos, (r, c))]
        if spots:
            r, c = spots[self.rng.integers(len(spots))]
            self.grid[r, c] = TARGET

    def step(self, action: int):
        self.t += 1
        outcome = np.zeros(N_MODES, dtype=np.float32)   # the 4-d mode-counter delta (target)
        used_target = False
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
            if self.grid[fr, fc] == TARGET:
                outcome[self.mode] = 1.0                # `use`'s meaning = hidden mode
                self.grid[fr, fc] = EMPTY
                self._respawn_target()
                used_target = True
        # mode-independent survival decay (flavor only; never reveals the mode)
        if self.t % 6 == 0:
            self.food_level = max(0, self.food_level - 1)
        if self.food_level == 0:
            self.hp = max(0, self.hp - 1)
        done = self.t >= self.max_steps                 # fixed-length episodes (no early death)
        info = {"mode": self.mode, "outcome": outcome, "used_target": used_target, "action": action}
        return self._obs(), 0.0, done, info


def scripted_policy(env: LatentGrid, rng: np.random.Generator, epsilon: float = 0.25) -> int:
    """Seek targets and `use` them (revealing the mode), with exploration for coverage. The policy
    does NOT need to know the mode -- it just exercises `use` on targets so the history is
    informative; the forward model is what must infer the mode."""
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    fr, fc = env._front()
    front = env.grid[fr, fc]
    if front == TARGET:
        return USE
    if front == EMPTY:
        return FORWARD if rng.random() < 0.7 else (TURN_L if rng.random() < 0.5 else TURN_R)
    return TURN_L if rng.random() < 0.5 else TURN_R     # blocked by wall


def collect_episodes(n_episodes: int = 400, seed: int = 0, epsilon: float = 0.25,
                     **env_kw) -> List[List[Dict]]:
    """-> list of episodes; each is a list of per-step dicts with the history features the
    recurrent model consumes: grid, state, action, outcome(4d), prev_action, prev_outcome(4d),
    mode, n_prior_uses (how many target-uses happened earlier this episode)."""
    rng = np.random.default_rng(seed)
    episodes: List[List[Dict]] = []
    for _ in range(n_episodes):
        env = LatentGrid(seed=int(rng.integers(1 << 31)), **env_kw)
        o = env.reset()
        steps: List[Dict] = []
        prev_action = N_ACTIONS                          # = "start" sentinel (one beyond real acts)
        prev_outcome = np.zeros(N_MODES, dtype=np.float32)
        n_prior_uses = 0
        done = False
        while not done:
            a = scripted_policy(env, rng, epsilon)
            o2, _r, done, info = env.step(a)
            steps.append(dict(grid=o["grid"], state=o["state"], action=a,
                              outcome=info["outcome"], prev_action=prev_action,
                              prev_outcome=prev_outcome.copy(), mode=info["mode"],
                              n_prior_uses=n_prior_uses))
            prev_action = a
            prev_outcome = info["outcome"].copy()
            n_prior_uses += int(info["used_target"])
            o = o2
        episodes.append(steps)
    return episodes


if __name__ == "__main__":
    import collections
    eps = collect_episodes(n_episodes=80)
    uses = [s for e in eps for s in e if s["action"] == USE and s["outcome"].sum() > 0]
    modes = collections.Counter(MODES[s["mode"]] for s in uses)
    lens = [len(e) for e in eps]
    print(f"latentgrid OK: {len(eps)} eps, mean len {np.mean(lens):.0f}, "
          f"{len(uses)} target-uses, mode dist={dict(modes)}")
    # sanity: the obs (grid+state) must NOT reveal mode -- targets all look identical (id=2)
    print("obs object ids present:", sorted({int(v) for e in eps for s in e for v in s['grid'].ravel()}))
