"""Minecraft env wrapper — mirrors the Step-1 CrafterEnv dict-state contract so the
rest of the pipeline (dataset/model/eval) sees the same interface.

SKELETON: the MineStudio/minerl calls marked `# TODO[MC-0]` must be confirmed against
the installed MineStudio API on the cluster (I cannot run minerl on the Windows dev box).
Lazy imports keep this file importable anywhere; only `reset()` touches minerl.

Returns per step:
  {
    "image":            uint8 [128,128,3]  (AGENT_RESOLUTION, downsampled from 360x640)
    "privileged_raw":   dict               (PRIVILEGED_FIELDS — encode to a fixed vector in ingest)
  }
plus reward, done, info.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .env_spec import AGENT_RESOLUTION, PRIVILEGED_FIELDS


def _downsample(pov: np.ndarray) -> np.ndarray:
    """360x640x3 -> 128x128x3. Replace with VPT's exact resize (cv2.INTER_AREA) at MC-0
    so policy inputs match pretrained weights."""
    try:
        import cv2  # noqa
        return cv2.resize(pov, AGENT_RESOLUTION, interpolation=cv2.INTER_AREA)
    except ImportError:
        h, w = pov.shape[:2]
        ys = (np.linspace(0, h - 1, AGENT_RESOLUTION[1])).astype(int)
        xs = (np.linspace(0, w - 1, AGENT_RESOLUTION[0])).astype(int)
        return pov[ys][:, xs]


class MinecraftEnv:
    """Thin wrapper over MineStudio/minerl HumanSurvival."""

    def __init__(self, env_kwargs: Dict | None = None):
        # ENV_KWARGS: resolution=[640,360], fov_range=[70,70], frameskip=1, 20 FPS
        self.env_kwargs = env_kwargs or dict(resolution=[640, 360], fov_range=[70, 70], frameskip=1)
        self._env = None

    def _lazy_make(self):
        if self._env is not None:
            return
        # TODO[MC-0]: confirm the exact constructor. Two candidates:
        #   from minerl.herobraine.env_specs.human_survival_specs import HumanSurvival
        #   self._env = HumanSurvival(**self.env_kwargs).make()
        # or via MineStudio's simulator wrapper (preferred — handles obs/action plumbing):
        #   from minestudio.simulator import MinecraftSim
        #   self._env = MinecraftSim(obs_size=(128,128), **self.env_kwargs)
        raise NotImplementedError("wire MineStudio/minerl HumanSurvival here (MC-0)")

    @staticmethod
    def action_from_indices(buttons_index: int, camera_index: int) -> Dict:
        """Our (buttons_index, camera_index) -> a minerl action dict (binary flags + hotbar.i
        + camera degrees). Camera mu-law params to be confirmed vs VPT at MC-0."""
        from .vpt_actions import indices_to_minerl_action
        return indices_to_minerl_action(buttons_index, camera_index)

    def _obs(self, raw_obs: Dict) -> Dict:
        pov = np.asarray(raw_obs["pov"], dtype=np.uint8)  # 360x640x3
        priv = {k: raw_obs.get(k) for k in PRIVILEGED_FIELDS if k in raw_obs}
        return {"image": _downsample(pov), "privileged_raw": priv}

    def reset(self) -> Dict:
        self._lazy_make()
        raw = self._env.reset()  # minerl: 4-tuple gym -> reset returns obs
        return self._obs(raw)

    def step(self, buttons_index: int, camera_index: int) -> Tuple[Dict, float, bool, Dict]:
        act = self.action_from_indices(buttons_index, camera_index)
        raw, reward, done, info = self._env.step(act)  # minerl legacy 4-tuple
        return self._obs(raw), float(reward), bool(done), info
