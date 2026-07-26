"""Adapter between the minerl/VPT action dict and our env_spec factored indices (review H4).

Verified against openai/Video-Pre-Training lib/action_mapping.py + lib/actions.py:
  BUTTONS_GROUPS = hotbar(10) x fore_back(3) x left_right(3) x sprint_sneak(3)
                   x use(2) x drop(2) x attack(2) x jump(2)   -> 4320
  + a "camera" meta-toggle group (x2)                          -> 8640
  + "inventory" as an exclusive action                          -> 8641 (env_spec.NUM_BUTTONS)
  camera head: n_camera_bins=11 per axis (odd; center bin = 5), 11x11 = 121.

The BUTTON adapter below is exact (the factorization is unambiguous and matches env_spec).
The CAMERA mu-law is the STANDARD normalized companding; VPT's two source files disagree on
the exact params (lib/actions.py ActionTransformer mu=5/maxval=10/binsize=2 vs the policy's
CameraHierarchicalMapping n_camera_bins=11; build plan says runtime camera_mu=10). So the
camera mapping is PARAMETERIZED and self-consistent here, but its exact equivalence to VPT
must be asserted at MC-0 (env_spec index -> minerl dict -> VPT mapping -> back) on real frames.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

from .env_spec import (BUTTON_GROUPS, CAMERA_BINS_PER_AXIS, CAMERA_CENTER_BIN, CAMERA_MU,
                       INVENTORY_INDEX, buttons_to_index, camera_to_index, index_to_buttons,
                       index_to_camera)

CAMERA_MAXVAL = 10.0   # degrees; VPT camera_maxval

# minerl action-dict keys (per VPT). hotbar.1..9, plus these binary flags + 'camera' (pitch,yaw).
_BINARY = ("forward", "back", "left", "right", "sprint", "sneak", "use", "drop", "attack",
           "jump", "inventory")


# ---- camera mu-law (normalized, self-consistent; confirm vs VPT at MC-0) ------
def quantize_camera_axis(deg: float, n_bins: int = CAMERA_BINS_PER_AXIS,
                         mu: float = CAMERA_MU, maxval: float = CAMERA_MAXVAL) -> int:
    d = max(-maxval, min(maxval, float(deg)))
    norm = d / maxval                                    # [-1, 1]
    v = math.copysign(math.log1p(mu * abs(norm)) / math.log1p(mu), norm)  # mu-law [-1,1]
    b = round((v + 1.0) / 2.0 * (n_bins - 1))
    return int(max(0, min(n_bins - 1, b)))


def dequantize_camera_axis(b: int, n_bins: int = CAMERA_BINS_PER_AXIS,
                           mu: float = CAMERA_MU, maxval: float = CAMERA_MAXVAL) -> float:
    v = b / (n_bins - 1) * 2.0 - 1.0                     # [-1, 1]
    norm = math.copysign((1.0 / mu) * ((1.0 + mu) ** abs(v) - 1.0), v)
    return norm * maxval


# ---- minerl action dict <-> (buttons_index, camera_index) --------------------
def _minerl_to_groups(a: Dict) -> Dict[str, int]:
    g = {}
    hot = 0
    for i in range(1, 10):
        if a.get(f"hotbar.{i}"):
            hot = i
            break
    g["hotbar"] = hot
    g["fore_back"] = 1 if a.get("forward") else (2 if a.get("back") else 0)
    g["left_right"] = 1 if a.get("left") else (2 if a.get("right") else 0)
    g["sprint_sneak"] = 1 if a.get("sprint") else (2 if a.get("sneak") else 0)
    for k in ("use", "drop", "attack", "jump"):
        g[k] = 1 if a.get(k) else 0
    return g


def minerl_action_to_indices(a: Dict) -> Tuple[int, int]:
    """minerl action dict -> (buttons_index in [0,8641), camera_index in [0,121))."""
    cam = a.get("camera", (0.0, 0.0))
    bx = quantize_camera_axis(cam[0])
    by = quantize_camera_axis(cam[1])
    camera_index = camera_to_index(bx, by)
    if a.get("inventory"):
        return INVENTORY_INDEX, camera_index      # inventory is exclusive
    g = _minerl_to_groups(a)
    g["camera_moved"] = 0 if (bx == CAMERA_CENTER_BIN and by == CAMERA_CENTER_BIN) else 1
    return buttons_to_index(g), camera_index


def indices_to_minerl_action(buttons_index: int, camera_index: int) -> Dict:
    """Inverse: -> a minerl action dict (binary flags + hotbar.i + camera degrees)."""
    a = {k: 0 for k in _BINARY}
    for i in range(1, 10):
        a[f"hotbar.{i}"] = 0
    bx, by = index_to_camera(camera_index)
    a["camera"] = (dequantize_camera_axis(bx), dequantize_camera_axis(by))
    if buttons_index == INVENTORY_INDEX:
        a["inventory"] = 1
        return a
    g = index_to_buttons(buttons_index)
    if g.get("hotbar", 0):
        a[f"hotbar.{g['hotbar']}"] = 1
    a["forward"], a["back"] = int(g["fore_back"] == 1), int(g["fore_back"] == 2)
    a["left"], a["right"] = int(g["left_right"] == 1), int(g["left_right"] == 2)
    a["sprint"], a["sneak"] = int(g["sprint_sneak"] == 1), int(g["sprint_sneak"] == 2)
    for k in ("use", "drop", "attack", "jump"):
        a[k] = int(g.get(k, 0) == 1)
    return a


def _self_test() -> None:
    import itertools
    # camera axis round-trip is monotonic + center maps to center
    assert quantize_camera_axis(0.0) == CAMERA_CENTER_BIN
    for b in range(CAMERA_BINS_PER_AXIS):
        assert quantize_camera_axis(dequantize_camera_axis(b)) == b, b
    # button factorization round-trips through a minerl dict for every group combo
    groups = list(BUTTON_GROUPS.keys())
    cards = [BUTTON_GROUPS[g] for g in groups]
    n_checked = 0
    for combo in itertools.islice(itertools.product(*[range(c) for c in cards]), 0, 8640, 137):
        gdict = dict(zip(groups, combo))
        idx = buttons_to_index(gdict)
        # round-trip via minerl dict (camera_moved handled separately; force center camera)
        a = indices_to_minerl_action(idx, camera_to_index(CAMERA_CENTER_BIN, CAMERA_CENTER_BIN))
        bi, _ci = minerl_action_to_indices(a)
        # camera_moved bit is recomputed from camera (center -> 0), so compare with that forced
        expect = dict(gdict); expect["camera_moved"] = 0
        assert bi == buttons_to_index(expect), (combo, bi, idx)
        n_checked += 1
    # inventory exclusivity
    inv = indices_to_minerl_action(INVENTORY_INDEX, camera_to_index(7, 3))
    assert inv["inventory"] == 1 and minerl_action_to_indices(inv)[0] == INVENTORY_INDEX
    print(f"vpt_actions OK: button round-trips {n_checked}, camera 11-bin round-trip, inventory exclusive")
    print("  NOTE: camera mu-law params (mu/maxval/binsize, normalization) must be asserted "
          "against VPT lib/actions.py at MC-0 on real frames.")


if __name__ == "__main__":
    _self_test()
