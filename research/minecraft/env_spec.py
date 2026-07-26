"""The VPT observation/action interface contract — pure python, importable anywhere
(no minerl/torch needed), so model/probe/ingest code on the Windows dev box builds
against the same spec the Linux env uses.

Verified against VPT (openai/Video-Pre-Training) on 2026-06-07:
  - obs POV from env is 360x640x3; the VPT *agent* downsamples to 128x128.
  - factored "buttons" head = 8640 group-combinations + 1 inventory = 8641.
    8640 = 10(hotbar) x 3(fore_back) x 3(left_right) x 3(sprint_sneak)
           x 2(use) x 2(drop) x 2(attack) x 2(jump) x 2(camera-moved flag).
  - "camera" head = 11 bins/axis = 121, mu-law foveated, no-move = center bin 5,
    runtime camera_mu = 10 (agent.py), NOT the lib/actions.py default of 5.

THIS IS OUR CANONICAL INTERNAL CONTRACT. The exact mapping to the *pretrained VPT
weights* lives in VPT's lib/action_mapping.py + lib/actions.py; wire that adapter in
during MC-0 and assert round-trip equality against it before trusting decoded actions.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

# ---- observation -------------------------------------------------------------
ENV_RESOLUTION: Tuple[int, int] = (640, 360)   # (width, height) the env renders
AGENT_RESOLUTION: Tuple[int, int] = (128, 128)  # the VPT policy input
FPS: int = 20                                    # 50 ms per step

# privileged per-frame fields from contractor .jsonl (scaffold-then-fade grounding)
PRIVILEGED_FIELDS: List[str] = [
    "xpos", "ypos", "zpos", "yaw", "pitch", "inventory", "isGuiOpen", "hotbar", "tick",
]

# ---- buttons head ------------------------------------------------------------
# Ordered group cardinalities (mixed-radix). Order is part of the contract.
BUTTON_GROUPS: "OrderedDict[str, int]" = OrderedDict([
    ("hotbar", 10),        # slot 1..9 + none
    ("fore_back", 3),      # forward / none / back
    ("left_right", 3),     # left / none / right
    ("sprint_sneak", 3),   # sprint / none / sneak
    ("use", 2),            # right-click  (context-polysemous: place/eat/use/attack-with)
    ("drop", 2),
    ("attack", 2),         # left-click
    ("jump", 2),
    ("camera_moved", 2),   # meta-flag: did the camera move this step
])
NUM_BUTTON_COMBOS: int = 1
for _c in BUTTON_GROUPS.values():
    NUM_BUTTON_COMBOS *= _c            # 8640
INVENTORY_INDEX: int = NUM_BUTTON_COMBOS  # 8640 -> the single "inventory toggle" action
NUM_BUTTONS: int = NUM_BUTTON_COMBOS + 1  # 8641

# ---- camera head -------------------------------------------------------------
CAMERA_BINS_PER_AXIS: int = 11
CAMERA_CENTER_BIN: int = CAMERA_BINS_PER_AXIS // 2  # 5 = no movement
NUM_CAMERA: int = CAMERA_BINS_PER_AXIS ** 2          # 121
CAMERA_MU: float = 10.0                               # VPT runtime value (NOT lib default 5)

_GROUP_NAMES = list(BUTTON_GROUPS.keys())
_GROUP_CARDS = list(BUTTON_GROUPS.values())


def buttons_to_index(groups: Dict[str, int]) -> int:
    """Mixed-radix encode a dict of {group_name: choice} into [0, 8640), or INVENTORY_INDEX (8640)
    for the exclusive inventory action. Missing groups default to 0. This is the exact inverse of
    index_to_buttons (which returns {'inventory': 1} for INVENTORY_INDEX), so the inventory action
    round-trips both ways — a raw mixed-radix encode would silently map it to 0 (noop)."""
    if groups.get("inventory"):
        return INVENTORY_INDEX
    idx = 0
    for name, card in BUTTON_GROUPS.items():
        v = int(groups.get(name, 0))
        if not (0 <= v < card):
            raise ValueError(f"{name}={v} out of range [0,{card})")
        idx = idx * card + v
    return idx


def index_to_buttons(index: int) -> Dict[str, int]:
    """Inverse of buttons_to_index over [0, 8640)."""
    if index == INVENTORY_INDEX:
        return {"inventory": 1}
    if not (0 <= index < NUM_BUTTON_COMBOS):
        raise ValueError(f"button index {index} out of range [0,{NUM_BUTTON_COMBOS}]")
    out: Dict[str, int] = {}
    for name, card in reversed(list(BUTTON_GROUPS.items())):
        out[name] = index % card
        index //= card
    return {k: out[k] for k in _GROUP_NAMES}  # restore canonical order


def camera_to_index(pitch_bin: int, yaw_bin: int) -> int:
    """Joint camera index = pitch_bin*11 + yaw_bin, matching VPT's CameraHierarchicalMapping
    (itertools.product(camera_x=pitch, camera_y=yaw); camera[0]=pitch=dy, camera[1]=yaw=dx).
    NOTE (fixed 2026-06-27): previously this was yaw*11+pitch (transposed vs VPT, 110/121 indices
    differed) — internally consistent but wrong for any pretrained-VPT-weight reuse or index-level
    comparison with VPT data. First arg = pitch bin (from camera[0]/dy), second = yaw bin (camera[1]/dx)."""
    for b in (pitch_bin, yaw_bin):
        if not (0 <= b < CAMERA_BINS_PER_AXIS):
            raise ValueError(f"camera bin {b} out of range [0,{CAMERA_BINS_PER_AXIS})")
    return pitch_bin * CAMERA_BINS_PER_AXIS + yaw_bin


def index_to_camera(index: int) -> Tuple[int, int]:
    """Inverse: -> (pitch_bin, yaw_bin)."""
    if not (0 <= index < NUM_CAMERA):
        raise ValueError(f"camera index {index} out of range [0,{NUM_CAMERA})")
    return index // CAMERA_BINS_PER_AXIS, index % CAMERA_BINS_PER_AXIS  # (pitch_bin, yaw_bin)


def _self_test() -> None:
    assert NUM_BUTTON_COMBOS == 8640, NUM_BUTTON_COMBOS
    assert NUM_BUTTONS == 8641
    assert NUM_CAMERA == 121
    # buttons round-trip over the full combinatorial space AND the inventory action (index 8640)
    for i in range(NUM_BUTTONS):                       # NOTE: NUM_BUTTONS includes INVENTORY_INDEX
        assert buttons_to_index(index_to_buttons(i)) == i, i
    assert index_to_buttons(INVENTORY_INDEX) == {"inventory": 1}
    assert buttons_to_index({"inventory": 1}) == INVENTORY_INDEX  # the asymmetry that was the P2 bug
    # camera round-trip
    for i in range(NUM_CAMERA):
        dx, dy = index_to_camera(i)
        assert camera_to_index(dx, dy) == i
    assert camera_to_index(CAMERA_CENTER_BIN, CAMERA_CENTER_BIN) == 60  # no-move center
    print(f"env_spec OK: buttons={NUM_BUTTONS} (combos={NUM_BUTTON_COMBOS}+inv), "
          f"camera={NUM_CAMERA}, obs={ENV_RESOLUTION}->{AGENT_RESOLUTION}@{FPS}fps")


if __name__ == "__main__":
    _self_test()
