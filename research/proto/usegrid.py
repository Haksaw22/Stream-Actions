"""UseGrid -- a tiny gridworld whose single `use` primitive is POLYSEMOUS.

Thin primitives: turn_left, turn_right, forward, use. All context-dependence lives in `use`:
  use facing FOOD  -> eat   (food_level up, cell cleared)
  use facing ENEMY -> attack(cell cleared)
  use facing DOOR  -> open  (cell becomes passable)
  use facing CHEST -> loot  (has_item set, cell cleared)
  use facing else  -> noop
Observation is an egocentric, facing-rotated KxK view (so "the cell in front" is always at a
fixed obs position) + agent state. The env exposes the `use` EFFECT in info purely as a probe
label -- the model never sees it.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

EMPTY, WALL, FOOD, DOOR, ENEMY, CHEST = 0, 1, 2, 3, 4, 5
N_OBJ = 6
OBJ_NAMES = ["empty", "wall", "food", "door", "enemy", "chest"]

# actions (thin primitives)
TURN_L, TURN_R, FORWARD, USE = 0, 1, 2, 3
N_ACTIONS = 4
ACTION_NAMES = ["turn_left", "turn_right", "forward", "use"]

# dir: 0=N,1=E,2=S,3=W
DVEC = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])

# use effect labels (probe only)
EFFECTS = ["none", "eat", "open", "attack", "loot"]
EFF_NONE, EFF_EAT, EFF_OPEN, EFF_ATTACK, EFF_LOOT = 0, 1, 2, 3, 4


class UseGrid:
    def __init__(self, size: int = 7, view_radius: int = 1, max_steps: int = 200,
                 n_food: int = 4, n_enemy: int = 2, n_door: int = 2, n_chest: int = 1,
                 seed: int = 0):
        self.size = size
        self.R = view_radius
        self.max_steps = max_steps
        self.counts = dict(food=n_food, enemy=n_enemy, door=n_door, chest=n_chest)
        self.rng = np.random.default_rng(seed)

    # -- world ------------------------------------------------------------- #
    def reset(self) -> Dict:
        g = np.full((self.size, self.size), EMPTY, dtype=np.int64)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
        free = [(r, c) for r in range(1, self.size - 1) for c in range(1, self.size - 1)]
        self.rng.shuffle(free)
        it = iter(free)
        for obj, n in ((FOOD, self.counts["food"]), (ENEMY, self.counts["enemy"]),
                       (DOOR, self.counts["door"]), (CHEST, self.counts["chest"])):
            for _ in range(n):
                r, c = next(it)
                g[r, c] = obj
        self.grid = g
        self.pos = np.array(next(it))
        self.dir = int(self.rng.integers(4))
        self.food_level = 9
        self.hp = 9
        self.items = 0      # loot a chest
        self.opened = 0     # open a door
        self.defeated = 0   # attack an enemy
        self.t = 0
        self._last_effect = EFF_NONE
        return self._obs()

    def _front(self) -> Tuple[int, int]:
        return tuple(self.pos + DVEC[self.dir])

    def _ego_view(self) -> np.ndarray:
        """facing-rotated (2R+1)^2 view of object ids; front cell at fixed [R-1, R]."""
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
        state = np.array([self.food_level / 9.0, self.hp / 9.0, self.items / 9.0,
                          self.opened / 9.0, self.defeated / 9.0], dtype=np.float32)
        return {"grid": self._ego_view(), "state": state}

    # -- dynamics ---------------------------------------------------------- #
    def step(self, action: int):
        self.t += 1
        self._last_effect = EFF_NONE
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
            cell = self.grid[fr, fc]
            if cell == FOOD:        # eat -> restore hunger
                self.food_level = min(9, self.food_level + 4); self.grid[fr, fc] = EMPTY
                self._last_effect = EFF_EAT
            elif cell == DOOR:      # open -> progress counter (distinct dynamics)
                self.opened = min(9, self.opened + 1); self.grid[fr, fc] = EMPTY
                self._last_effect = EFF_OPEN
            elif cell == ENEMY:     # attack -> defeated counter
                self.defeated = min(9, self.defeated + 1); self.grid[fr, fc] = EMPTY
                self._last_effect = EFF_ATTACK
            elif cell == CHEST:     # loot -> inventory
                self.items = min(9, self.items + 1); self.grid[fr, fc] = EMPTY
                self._last_effect = EFF_LOOT

        self.food_level = max(0, self.food_level - (1 if self.t % 6 == 0 else 0))
        if self.food_level == 0:
            self.hp -= 1
        done = self.hp <= 0 or self.t >= self.max_steps
        info = {"effect": self._last_effect, "action": action}
        return self._obs(), 0.0, done, info


def scripted_policy(env: UseGrid, rng: np.random.Generator, epsilon: float = 0.0) -> int:
    """Context-appropriate use of the polysemous primitive + simple navigation.
    epsilon>0 mixes in random actions -> coverage of every (action x context) combo (for probes)."""
    if epsilon > 0 and rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    fr, fc = env._front()
    front = env.grid[fr, fc]
    if front == FOOD and env.food_level < 8:
        return USE
    if front == ENEMY:
        return USE
    if front == CHEST:
        return USE
    if front == DOOR:
        return USE
    if front == EMPTY:
        return FORWARD if rng.random() < 0.7 else (TURN_L if rng.random() < 0.5 else TURN_R)
    return TURN_L if rng.random() < 0.5 else TURN_R   # blocked by wall/object


def collect_transitions(n_episodes: int = 300, seed: int = 0, epsilon: float = 0.0,
                        **env_kw) -> List[Dict]:
    """-> list of transitions {grid_t,state_t, grid_tp1,state_tp1, action, effect}."""
    rng = np.random.default_rng(seed)
    trans: List[Dict] = []
    for ep in range(n_episodes):
        env = UseGrid(seed=int(rng.integers(1 << 31)), **env_kw)
        o = env.reset()
        done = False
        while not done:
            a = scripted_policy(env, rng, epsilon)
            o2, _r, done, info = env.step(a)
            trans.append(dict(grid_t=o["grid"], state_t=o["state"],
                              grid_tp1=o2["grid"], state_tp1=o2["state"],
                              action=a, effect=info["effect"]))
            o = o2
    return trans


if __name__ == "__main__":
    tr = collect_transitions(n_episodes=50)
    import collections
    use = [t for t in tr if t["action"] == USE]
    eff = collections.Counter(EFFECTS[t["effect"]] for t in use)
    print(f"usegrid OK: {len(tr)} transitions, {len(use)} use-actions, effects={dict(eff)}")
