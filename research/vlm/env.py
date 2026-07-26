"""Crafter wrapper exposing both the image observation and a ground-truth
symbolic state vector.

The symbolic state is the "privileged" grounding used in the Step-1 experiment
and is the substrate the scaffold-then-fade curriculum will later strip. We keep
the wrapper deliberately thin and defensive about Crafter version differences.

Crafter API (>=1.8), standalone (no gym). Real signature (keyword-only safe):
    crafter.Env(area=(64,64), view=(9,9), size=(64,64), reward=True,
                length=10000, seed=None)
    obs = env.reset()                      # image only (H, W, 3) uint8
    obs, reward, done, info = env.step(a)  # 4-tuple
    info keys: 'inventory' (dict), 'achievements' (dict), 'player_pos' (xy),
               'semantic' (2D map), 'discount' (0.0 iff the player just died),
               'reward'
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .config import (
    ACHIEVEMENTS,
    ACTIONS,
    CrafterConfig,
    INITIAL_VITALS,
    INVENTORY_KEYS,
    NUM_ACTIONS,
    SYMBOLIC_STATE_DIM,
)


def _inventory_vec(inventory: Dict) -> np.ndarray:
    return np.array([float(inventory.get(k, 0)) for k in INVENTORY_KEYS], dtype=np.float32)


def achievements_from_info(info: Dict) -> np.ndarray:
    return np.array([int(info.get("achievements", {}).get(k, 0)) for k in ACHIEVEMENTS],
                    dtype=np.int32)


def died_from_info(info: Dict) -> bool:
    """Crafter sets info['discount'] == 0.0 exactly when the player just died
    (vs length-truncation, which keeps discount == 1.0)."""
    return float(info.get("discount", 1.0)) == 0.0


class CrafterEnv:
    """Thin wrapper. Returns dicts: {'image': HxWx3 uint8, 'symbolic': (18,) f32}.

    player_pos (last 2 dims of symbolic) is normalized by `area` so it lives in
    ~[0, 1] and does not dominate the z-scored state.
    """

    ACTIONS = ACTIONS
    NUM_ACTIONS = NUM_ACTIONS
    SYMBOLIC_STATE_DIM = SYMBOLIC_STATE_DIM

    def __init__(self, cfg: CrafterConfig | None = None):
        import crafter  # imported lazily so non-env code (model/probe) needs no crafter

        self.cfg = cfg or CrafterConfig()
        self._area = np.asarray(self.cfg.area, dtype=np.float32)
        self._env = crafter.Env(
            area=self.cfg.area,
            view=self.cfg.view,
            size=self.cfg.size,
            reward=True,
            length=self.cfg.length,
            seed=self.cfg.seed,
        )
        self._last_info: Dict = {}

    # -- helpers ----------------------------------------------------------- #
    def _norm_pos(self, pos) -> np.ndarray:
        p = np.asarray(pos, dtype=np.float32).reshape(-1)[:2]
        if p.shape[0] < 2:
            p = np.zeros(2, dtype=np.float32)
        return (p / self._area).astype(np.float32)

    def _symbolic_from_info(self, info: Dict) -> np.ndarray:
        inv = _inventory_vec(info.get("inventory", {}))
        pos = self._norm_pos(info.get("player_pos", (0, 0)))
        return np.concatenate([inv, pos]).astype(np.float32)

    def _initial_symbolic(self) -> np.ndarray:
        """t=0 state. Crafter gives no info on reset; seed vitals from known
        defaults and read player position if the internal object is available."""
        inv = {k: 0 for k in INVENTORY_KEYS}
        inv.update(INITIAL_VITALS)
        vec = _inventory_vec(inv)
        pos = np.zeros(2, dtype=np.float32)
        player = getattr(self._env, "_player", None)
        if player is not None and getattr(player, "pos", None) is not None:
            pos = self._norm_pos(player.pos)
        return np.concatenate([vec, pos]).astype(np.float32)

    @staticmethod
    def _unpack_reset(out):
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
            return out[0]  # gymnasium (obs, info)
        return out

    @staticmethod
    def _unpack_step(out):
        if len(out) == 5:  # gymnasium: obs, reward, terminated, truncated, info
            obs, reward, terminated, truncated, info = out
            return obs, reward, bool(terminated or truncated), info
        obs, reward, done, info = out  # crafter / classic gym
        return obs, reward, bool(done), info

    # -- API --------------------------------------------------------------- #
    def reset(self) -> Dict[str, np.ndarray]:
        obs = self._unpack_reset(self._env.reset())
        self._last_info = {}
        return {"image": np.asarray(obs, dtype=np.uint8), "symbolic": self._initial_symbolic()}

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        obs, reward, done, info = self._unpack_step(self._env.step(int(action)))
        self._last_info = info
        out = {
            "image": np.asarray(obs, dtype=np.uint8),
            "symbolic": self._symbolic_from_info(info),
            "achievements": achievements_from_info(info),
        }
        return out, float(reward), bool(done), info

    @property
    def action_space_n(self) -> int:
        return NUM_ACTIONS
