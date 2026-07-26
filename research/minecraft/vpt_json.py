"""Vendored VPT contractor-JSON -> env-action conversion.

Faithfully copied from openai/Video-Pre-Training `run_inverse_dynamics_model.py`
(KEYBOARD_BUTTON_MAPPING, NOOP_ACTION, CAMERA_SCALER, json_action_to_env_action) so ingest is
self-contained — VPT's `lib/` imports `minerl`, which we don't install for the data path. The
camera DEGREES this produces are quantized by `vpt_actions.quantize_camera_axis`, which is verified
bit-for-bit against VPT's CameraQuantizer (mu_law, mu=10, maxval=10, binsize=2 — VPT's
ACTION_TRANSFORMER_KWARGS). The output dict's keys are exactly what `vpt_actions.minerl_action_to_indices`
consumes (forward/back/left/right/sprint/sneak/use/drop/attack/jump/inventory/hotbar.N/camera).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

KEYBOARD_BUTTON_MAPPING = {
    "key.keyboard.escape": "ESC", "key.keyboard.s": "back", "key.keyboard.q": "drop",
    "key.keyboard.w": "forward",
    "key.keyboard.1": "hotbar.1", "key.keyboard.2": "hotbar.2", "key.keyboard.3": "hotbar.3",
    "key.keyboard.4": "hotbar.4", "key.keyboard.5": "hotbar.5", "key.keyboard.6": "hotbar.6",
    "key.keyboard.7": "hotbar.7", "key.keyboard.8": "hotbar.8", "key.keyboard.9": "hotbar.9",
    "key.keyboard.e": "inventory", "key.keyboard.space": "jump", "key.keyboard.a": "left",
    "key.keyboard.d": "right", "key.keyboard.left.shift": "sneak",
    "key.keyboard.left.control": "sprint", "key.keyboard.f": "swapHands",
}

NOOP_ACTION = {
    "ESC": 0, "back": 0, "drop": 0, "forward": 0,
    "hotbar.1": 0, "hotbar.2": 0, "hotbar.3": 0, "hotbar.4": 0, "hotbar.5": 0,
    "hotbar.6": 0, "hotbar.7": 0, "hotbar.8": 0, "hotbar.9": 0,
    "inventory": 0, "jump": 0, "left": 0, "right": 0, "sneak": 0, "sprint": 0,
    "swapHands": 0, "camera": np.array([0, 0]), "attack": 0, "use": 0, "pickItem": 0,
}

CAMERA_SCALER = 360.0 / 2400.0   # degrees per recorded mouse-delta pixel (VPT)


def json_action_to_env_action(json_action: Dict) -> Tuple[Dict, bool]:
    """VPT contractor json frame -> (env_action dict, is_null_action). Camera is in DEGREES.

    FAITHFULNESS NOTE (fixed 2026-06-27): VPT's reference loader (run_inverse_dynamics_model.py +
    data_loader.py) accumulates camera into an INT64 array (NOOP_ACTION['camera'] = np.array([0,0])),
    so `camera_action[0] = dy * CAMERA_SCALER` TRUNCATES toward zero on assignment. We replicate that
    exactly (a fresh int64 array) so our ingested camera labels equal VPT's bit-for-bit — required for
    reusing pretrained VPT weights and for apples-to-apples comparison. Consequence (VPT's, not ours):
    sub-~6px mouse moves (|deg| < 1) round to 0 -> treated as no camera movement. A float (un-truncated)
    accumulator was used previously and diverged from VPT on ~57% of integer mouse-deltas."""
    env_action = NOOP_ACTION.copy()
    env_action["camera"] = np.array([0, 0])         # fresh int64 (copy() is shallow); matches VPT
    is_null_action = True
    for key in json_action["keyboard"]["keys"]:
        if key in KEYBOARD_BUTTON_MAPPING:
            env_action[KEYBOARD_BUTTON_MAPPING[key]] = 1
            is_null_action = False
    mouse = json_action["mouse"]
    ca = env_action["camera"]
    ca[0] = mouse["dy"] * CAMERA_SCALER             # pitch
    ca[1] = mouse["dx"] * CAMERA_SCALER             # yaw
    if mouse["dx"] != 0 or mouse["dy"] != 0:
        is_null_action = False
    else:
        if abs(ca[0]) > 180:
            ca[0] = 0
        if abs(ca[1]) > 180:
            ca[1] = 0
    btns = mouse["buttons"]
    if 0 in btns:
        env_action["attack"] = 1; is_null_action = False
    if 1 in btns:
        env_action["use"] = 1; is_null_action = False
    if 2 in btns:
        env_action["pickItem"] = 1; is_null_action = False
    return env_action, is_null_action
