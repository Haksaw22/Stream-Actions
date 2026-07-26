"""Ingest VPT contractor demos (or VPT-policy rollouts) -> our training shards.

SKELETON. Two ingest sources (decide in MC-0):
  (1) MineStudio's HuggingFace-hosted converted contractor data (preferred if license/format OK).
  (2) Raw VPT contractor data: per-clip .mp4 (video) + .jsonl (per-frame actions + privileged
      state). For web video with no actions, label with the 4x IDM first.

Each output shard (one episode) mirrors the Step-1 schema, scaled up:
  image            uint8 [T,128,128,3]   (or store video-encoded; per-step npz explodes at 20Hz)
  buttons_index    int64 [T]             (env_spec: [0, 8641))
  camera_index     int64 [T]             (env_spec: [0, 121))
  privileged       float32 [T, P]        (fixed-vocab encoding of PRIVILEGED_FIELDS)
  reward / stats   ...

OPEN DESIGN (MC-0): the privileged inventory is high-dimensional in MC (many item types),
unlike Crafter's 16. Fix an item vocabulary (e.g. VPT's recipe-relevant set, or top-N by
frequency) and encode inventory as counts over it. Decide before writing shards.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from .env_spec import AGENT_RESOLUTION, NUM_BUTTONS, NUM_CAMERA, PRIVILEGED_FIELDS

# Item vocabulary for the privileged inventory channel. Default = the wood->diamond tech-tree
# progression that VPT contractor data + the MineRL milestones cover (canonical short names).
# MC-0 RECONCILE: confirm these exact strings against the contractor .jsonl inventory keys; _canon
# below strips the 'minecraft:' namespace and folds wood-variant aliases, but a vocab/key mismatch
# would silently zero items — assert coverage on a real slice (see ingest()).
ITEM_VOCAB: List[str] = [
    "log", "planks", "stick", "crafting_table",                       # wood tier
    "cobblestone", "wooden_pickaxe", "stone_pickaxe", "furnace", "torch",  # stone tier
    "coal", "iron_ore", "iron_ingot", "iron_pickaxe", "bucket",       # iron tier
    "diamond", "diamond_pickaxe",                                     # diamond
    "wooden_axe", "stone_axe", "iron_axe",                            # axes
    "wooden_sword", "stone_sword", "iron_sword",                      # swords
    "dirt", "sand", "gravel", "sapling",                             # terrain
    "apple", "wheat", "bread", "wheat_seeds",                        # food
    "wool", "string",                                                # misc
]
_ITEM_INDEX = {name: i for i, name in enumerate(ITEM_VOCAB)}
_ALIASES = {  # fold common variants onto the canonical vocab entry
    **{f"{w}_log": "log" for w in ("oak", "birch", "spruce", "jungle", "acacia", "dark_oak")},
    **{f"{w}_planks": "planks" for w in ("oak", "birch", "spruce", "jungle", "acacia", "dark_oak")},
    "log2": "log", "planks2": "planks", "cobblestone_stairs": "cobblestone",
}
N_PRIV_SCALARS = 8   # xpos,ypos,zpos,yaw,pitch,isGuiOpen,hotbar,tick


def _canon(item: str) -> str:
    """Normalize a contractor inventory key to an ITEM_VOCAB entry (or '' if out of vocab)."""
    s = str(item).split(":")[-1].lower()          # drop 'minecraft:' namespace
    s = _ALIASES.get(s, s)
    return s if s in _ITEM_INDEX else ""


def encode_privileged(frame: Dict) -> np.ndarray:
    """PRIVILEGED_FIELDS (+ inventory counts over ITEM_VOCAB) -> fixed float32 vector of length
    N_PRIV_SCALARS + len(ITEM_VOCAB). Inventory counts are log1p-compressed (heavy-tailed)."""
    scalars = [float(frame.get(k, 0.0)) for k in ("xpos", "ypos", "zpos", "yaw", "pitch")]
    scalars.append(1.0 if frame.get("isGuiOpen") else 0.0)
    scalars.append(float(frame.get("hotbar", 0)))
    scalars.append(float(frame.get("tick", 0)))
    inv = frame.get("inventory", {}) or {}
    # contractor format is a LIST of {"type","quantity"}; our toy/synthetic format is a {item:count} dict
    items = ([(e.get("type"), e.get("quantity", 0)) for e in inv] if isinstance(inv, list)
             else list(inv.items()))
    inv_vec = [0.0] * len(ITEM_VOCAB)
    for item, count in items:
        c = _canon(item or "")
        if c:
            inv_vec[_ITEM_INDEX[c]] += float(count)
    inv_vec = np.log1p(np.asarray(inv_vec, dtype=np.float32))
    return np.concatenate([np.asarray(scalars, np.float32), inv_vec]).astype(np.float32)


PRIVILEGED_DIM = N_PRIV_SCALARS + len(ITEM_VOCAB)   # 8 + 32 = 40


def action_to_indices(frame_action: Dict) -> "tuple[int,int]":
    """VPT/minerl per-frame action dict -> (buttons_index, camera_index) in env_spec space.
    Button factorization is exact (vpt_actions); camera mu-law params must be asserted vs
    VPT's lib/actions.py at MC-0 on real frames (round-trip)."""
    from .vpt_actions import minerl_action_to_indices
    return minerl_action_to_indices(frame_action)


def write_shard(out_dir: str, ep_id: int, images, buttons, cameras, privileged, rewards) -> str:
    os.makedirs(out_dir, exist_ok=True)
    b = np.asarray(buttons, np.int64)
    c = np.asarray(cameras, np.int64)
    assert b.min(initial=0) >= 0 and b.max(initial=0) < NUM_BUTTONS, "buttons_index out of range"
    assert c.min(initial=0) >= 0 and c.max(initial=0) < NUM_CAMERA, "camera_index out of range"
    path = os.path.join(out_dir, f"ep_{ep_id:06d}.npz")
    np.savez_compressed(
        path,
        images=np.asarray(images, np.uint8),         # consider video-encoding instead at scale
        buttons_index=b, camera_index=c,
        privileged=np.asarray(privileged, np.float32),
        rewards=np.asarray(rewards, np.float32),
    )
    return path


def write_meta(out_dir: str, **meta) -> None:
    meta.update(num_buttons=NUM_BUTTONS, num_camera=NUM_CAMERA,
                privileged_fields=PRIVILEGED_FIELDS, item_vocab=ITEM_VOCAB)
    with open(os.path.join(out_dir, "dataset_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def ingest_contractor(index_path: str, out_dir: str, max_clips: int = 5, tmp_dir: str = None,
                      skip_first_video_frame: bool = True) -> dict:
    """Ingest VPT contractor clips (raw .mp4 + .jsonl) -> training shards. Streams each clip to a
    temp file, decodes/resizes frames (INTER_LINEAR, per VPT agent.py), converts the raw
    keyboard/mouse json to env actions (vendored VPT mapping) -> our factored indices, encodes
    privileged state, writes a shard, deletes the temp. Applies VPT's data_loader.py corrections:
    attack-stuck filter, scroll-wheel hotbar reconstruction (on change), and null-action dropping.
    Logs ITEM_VOCAB inventory coverage. `skip_first_video_frame` handles the observed one-frame
    mp4/jsonl lead-frame offset; VPT's own loader pairs frame i with json i (no skip), so this
    alignment must be re-verified on real clips at MC-0 (toggle the flag if frames look shifted)."""
    import tempfile
    import urllib.request

    import cv2

    from .vpt_actions import minerl_action_to_indices
    from .vpt_json import json_action_to_env_action

    idx = json.load(open(index_path))
    basedir, relpaths = idx["basedir"].rstrip("/"), idx["relpaths"][:max_clips]
    tmp_dir = tmp_dir or tempfile.gettempdir()
    os.makedirs(out_dir, exist_ok=True)
    inv_total = inv_oov = 0.0
    n_written = n_frames = 0
    for ci, rel in enumerate(relpaths):
        mp4_url = f"{basedir}/{rel}"
        mp4, jl = os.path.join(tmp_dir, f"_clip{ci}.mp4"), os.path.join(tmp_dir, f"_clip{ci}.jsonl")
        try:
            urllib.request.urlretrieve(mp4_url, mp4)
            urllib.request.urlretrieve(mp4_url[:-4] + ".jsonl", jl)
        except Exception as e:                      # tolerate missing/410'd clips
            print(f"  [skip clip {ci}] download failed: {e}")
            continue
        frames = [json.loads(x) for x in open(jl) if x.strip()]
        cap = cv2.VideoCapture(mp4)
        if skip_first_video_frame:
            cap.read()
        images, buttons, cameras, priv = [], [], [], []
        last_hotbar, attack_is_stuck = 0, False      # VPT data_loader.py state, per clip (VPT inits 0)
        for i, fa in enumerate(frames):
            ok, fr = cap.read()
            if not ok:
                break
            # (a) attack-stuck filter (VPT data_loader.py): a clip that begins with attack already
            # held is a UI artifact; drop attack until it is genuinely re-pressed (newButtons has 0).
            nb = fa.get("mouse", {}).get("newButtons", [])
            if i == 0 and nb == [0]:
                attack_is_stuck = True
            elif attack_is_stuck and 0 in nb:
                attack_is_stuck = False
            if attack_is_stuck and "mouse" in fa:
                fa["mouse"]["buttons"] = [b for b in fa["mouse"].get("buttons", []) if b != 0]
            env_a, is_null = json_action_to_env_action(fa)
            # (b) hotbar reconstruction on CHANGE (VPT): scroll-based slot switches aren't keyboard
            # 1-9, so derive them from the per-frame 'hotbar' field; fire only when it changes.
            cur_hb = int(fa.get("hotbar", 0))
            if cur_hb != last_hotbar and 0 <= cur_hb <= 8:
                env_a[f"hotbar.{cur_hb + 1}"] = 1
            last_hotbar = cur_hb
            # (c) drop null-action frames (VPT paper), keeping image<->action alignment (skip both)
            if is_null:
                continue
            # (d) GUI cursor compositing — TODO[MC-0, needs real GUI frames to verify]: VPT composites
            # cursors/mouse_cursor_white_16x16.png at the mouse x,y on isGuiOpen frames so the policy
            # can see the cursor. Omitted here (the mouse-xy->frame scaling can't be verified without
            # contractor GUI frames on the cluster; shipping it blind risks mangling observations).
            # (e) resize with INTER_LINEAR (VPT agent.py mandates it; INTER_AREA was wrong)
            images.append(cv2.resize(fr, AGENT_RESOLUTION, interpolation=cv2.INTER_LINEAR)[:, :, ::-1])
            bi, cci = minerl_action_to_indices(env_a)
            buttons.append(bi); cameras.append(cci); priv.append(encode_privileged(fa))
            for e in (fa.get("inventory") or []):
                q = float(e.get("quantity", 0)); inv_total += q
                if not _canon(e.get("type", "")):
                    inv_oov += q
        cap.release()
        if images:
            write_shard(out_dir, ci, images, buttons, cameras, priv, [0.0] * len(images))
            n_written += 1; n_frames += len(images)
            print(f"  [clip {ci}] {len(images)} frames -> shard")
        for f in (mp4, jl):
            try:
                os.remove(f)
            except OSError:
                pass
    coverage = (1.0 - inv_oov / inv_total) if inv_total else float("nan")
    write_meta(out_dir, source=index_path, n_clips=n_written, n_frames=n_frames,
               item_vocab_coverage=round(coverage, 4))
    print(f"ingest_contractor: {n_written} shards, {n_frames} frames, "
          f"ITEM_VOCAB inventory coverage {coverage:.1%} (extend ITEM_VOCAB/_ALIASES if low).")
    return dict(n_clips=n_written, n_frames=n_frames, item_vocab_coverage=coverage)


def _self_test() -> None:
    """Local (no-minerl) check of the full ingest transform on synthetic frames."""
    import tempfile
    from .vpt_actions import indices_to_minerl_action
    # privileged encoding: vocab hit (oak_log alias), namespace strip, and an out-of-vocab item
    frame = dict(xpos=1.0, ypos=64.0, zpos=-3.0, yaw=90.0, pitch=10.0, isGuiOpen=True, hotbar=2,
                 tick=400, inventory={"minecraft:oak_log": 5, "diamond": 2, "bedrock": 99})
    p = encode_privileged(frame)
    assert p.shape == (PRIVILEGED_DIM,), p.shape
    assert abs(p[_ITEM_INDEX["log"] + N_PRIV_SCALARS] - np.log1p(5)) < 1e-5      # oak_log -> log
    assert abs(p[_ITEM_INDEX["diamond"] + N_PRIV_SCALARS] - np.log1p(2)) < 1e-5
    assert _canon("bedrock") == "" and _canon("minecraft:birch_planks") == "planks"
    # action transform on a CONTRACTOR-style action dict (the real ingest path: dict -> indices).
    # camera_moved is DERIVED from the camera, so start from a dict (an arbitrary index+camera pair
    # can be inconsistent — index's camera_moved bit vs the camera's actual movement).
    act = {"forward": 1, "attack": 1, "hotbar.3": 1, "camera": (0.0, 0.0)}      # no camera move
    bi, ci = action_to_indices(act)
    assert 0 <= bi < NUM_BUTTONS and 0 <= ci < NUM_CAMERA, (bi, ci)
    bi2, ci2 = action_to_indices(indices_to_minerl_action(bi, ci))              # idempotent re-encode
    assert (bi2, ci2) == (bi, ci), (bi, ci, bi2, ci2)
    assert ci == 60, ci                                                          # (0,0) deg -> center
    moved = action_to_indices({"camera": (8.0, -3.0)})[1]                        # a real camera move
    assert moved != 60, moved
    assert action_to_indices({"inventory": 1})[0] == 8640                        # inventory exclusive
    # write + reload a 3-frame shard; indices in range
    T = 3
    with tempfile.TemporaryDirectory() as d:
        path = write_shard(d, 0, images=np.zeros((T, 128, 128, 3), np.uint8),
                           buttons=[0, 123, 8640], cameras=[60, 60, 7],
                           privileged=[p, p, p], rewards=[0.0, 1.0, 0.0])
        with np.load(path) as z:                      # close the handle (Windows: can't rm if open)
            assert z["buttons_index"].tolist() == [0, 123, 8640]
            assert z["privileged"].shape == (T, PRIVILEGED_DIM)
    print(f"ingest OK: privileged_dim={PRIVILEGED_DIM} ({N_PRIV_SCALARS} scalars + "
          f"{len(ITEM_VOCAB)} items), action+inventory round-trip, shard write/reload.")
    print("  NOTE[MC-0]: reconcile ITEM_VOCAB strings vs real contractor .jsonl keys (assert coverage).")


if __name__ == "__main__":
    _self_test()
