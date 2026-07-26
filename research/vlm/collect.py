"""Collect Crafter trajectories into standardized .npz shards (one per episode).

Each episode shard stores, for t in [0, T):
    states       float32 [T, 18]   symbolic state BEFORE action_t
    actions      int64   [T]
    rewards      float32 [T]
    dones        bool    [T]
    achievements int32   [T, 22]   cumulative achievement counts AFTER action_t
    images       uint8   [T,64,64,3]  (only if save_images)
    died         bool    scalar     True iff the player died (vs length-truncation)

Policies:
    random     uniform over the 17 actions (i.i.d. -> the probe will read PPMI as
               noise; the permutation-null guard in probe.py reports inconclusive).
    heuristic  fixed marginal biased to locomotion + interact (still i.i.d.).
    scripted   STATE-CONDITIONED tech-tree agent: gates make_*/place_* on the
               inventory read from the observation, so the action stream carries
               genuine action-action dependence for the geometry probe.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Optional

import numpy as np
from tqdm import tqdm

from .config import (
    ACHIEVEMENTS,
    ACTIONS,
    CrafterConfig,
    DataConfig,
    INVENTORY_KEYS,
    NUM_ACTIONS,
)
from .env import CrafterEnv, died_from_info
from .utils import ensure_dir, set_seed

_AIDX = {a: i for i, a in enumerate(ACTIONS)}
_IINV = {k: i for i, k in enumerate(INVENTORY_KEYS)}


def _heuristic_weights() -> np.ndarray:
    w = np.ones(NUM_ACTIONS, dtype=np.float64)
    w[_AIDX["noop"]] = 0.3
    for a in ("move_left", "move_right", "move_up", "move_down"):
        w[_AIDX[a]] = 3.0
    w[_AIDX["do"]] = 4.0
    w[_AIDX["sleep"]] = 0.3
    for a in ("place_stone", "place_table", "place_furnace", "place_plant"):
        w[_AIDX[a]] = 0.8
    for a in ("make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe",
              "make_wood_sword", "make_stone_sword", "make_iron_sword"):
        w[_AIDX[a]] = 0.6
    return w / w.sum()


def _scripted(obs, rng: np.random.Generator) -> int:
    inv = obs["symbolic"][: len(INVENTORY_KEYS)]
    wood, stone, coal, iron = (inv[_IINV["wood"]], inv[_IINV["stone"]],
                               inv[_IINV["coal"]], inv[_IINV["iron"]])
    wpick = inv[_IINV["wood_pickaxe"]]
    spick = inv[_IINV["stone_pickaxe"]]
    r = rng.random()
    # state-conditioned crafting/placing opportunities
    if iron >= 1 and spick >= 1 and coal >= 1 and r < 0.15:
        return _AIDX["make_iron_pickaxe"]
    if stone >= 1 and wpick >= 1 and r < 0.25:
        return _AIDX["make_stone_pickaxe"] if r < 0.18 else _AIDX["make_stone_sword"]
    if stone >= 1 and r < 0.33:
        return _AIDX["place_furnace"] if r < 0.29 else _AIDX["place_stone"]
    if wood >= 1 and r < 0.50:
        if r < 0.30:
            return _AIDX["place_table"]
        return _AIDX["make_wood_pickaxe"] if r < 0.40 else _AIDX["make_wood_sword"]
    # otherwise explore + interact
    base = np.array([_AIDX["do"], _AIDX["move_up"], _AIDX["move_down"],
                     _AIDX["move_left"], _AIDX["move_right"], _AIDX["sleep"]])
    p = np.array([0.40, 0.14, 0.14, 0.14, 0.14, 0.04])
    return int(rng.choice(base, p=p))


def _make_policy(name: str, rng: np.random.Generator) -> Callable:
    if name == "random":
        return lambda obs: int(rng.integers(NUM_ACTIONS))
    if name == "heuristic":
        probs = _heuristic_weights()
        return lambda obs: int(rng.choice(NUM_ACTIONS, p=probs))
    if name == "scripted":
        return lambda obs: _scripted(obs, rng)
    raise ValueError(f"unknown policy: {name!r}")


def collect(
    data_cfg: Optional[DataConfig] = None,
    crafter_cfg: Optional[CrafterConfig] = None,
    smoke: bool = False,
) -> str:
    data_cfg = data_cfg or DataConfig()
    crafter_cfg = crafter_cfg or CrafterConfig()
    if smoke:
        data_cfg.num_episodes = min(data_cfg.num_episodes, 3)
        data_cfg.max_steps = min(data_cfg.max_steps, 60)

    set_seed(data_cfg.seed)
    rng = np.random.default_rng(data_cfg.seed)
    ensure_dir(data_cfg.data_dir)

    env = CrafterEnv(crafter_cfg)
    policy = _make_policy(data_cfg.policy, rng)

    n_steps_total, n_deaths = 0, 0
    for ep in tqdm(range(data_cfg.num_episodes), desc="collect"):
        obs = env.reset()
        states, actions, rewards, dones, achs, images = [], [], [], [], [], []
        died = False
        for _t in range(data_cfg.max_steps):
            a = policy(obs)
            states.append(obs["symbolic"].copy())
            if data_cfg.save_images:
                images.append(obs["image"].copy())
            actions.append(a)
            obs, r, done, info = env.step(a)
            rewards.append(r)
            dones.append(done)
            achs.append(obs["achievements"].copy())
            if done:
                died = died_from_info(info)
                break

        if len(actions) == 0:
            continue
        rec = dict(
            states=np.asarray(states, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
            dones=np.asarray(dones, dtype=bool),
            achievements=np.asarray(achs, dtype=np.int32),
            died=np.asarray(died, dtype=bool),
        )
        if data_cfg.save_images:
            rec["images"] = np.asarray(images, dtype=np.uint8)
        np.savez_compressed(os.path.join(data_cfg.data_dir, f"ep_{ep:05d}.npz"), **rec)
        n_steps_total += len(actions)
        n_deaths += int(died)

    meta = dict(
        actions=ACTIONS,
        inventory_keys=INVENTORY_KEYS,
        achievements=ACHIEVEMENTS,
        num_actions=NUM_ACTIONS,
        state_encoding="symbolic+image" if data_cfg.save_images else "symbolic",
        policy=data_cfg.policy,
        num_episodes=data_cfg.num_episodes,
        max_steps=data_cfg.max_steps,
        seed=data_cfg.seed,
        total_steps=n_steps_total,
        deaths=n_deaths,
        crafter=dict(area=crafter_cfg.area, view=crafter_cfg.view,
                     size=crafter_cfg.size, length=crafter_cfg.length),
    )
    with open(os.path.join(data_cfg.data_dir, "dataset_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[collect] {data_cfg.num_episodes} eps, {n_steps_total} steps, "
          f"{n_deaths} deaths, policy={data_cfg.policy} -> {data_cfg.data_dir}")
    return data_cfg.data_dir


def filter_top(src_dir: str, out_dir: str, frac: float = 0.3) -> str:
    """Keep the top-`frac` episodes by return -> a stronger demonstrator subset.

    Return per episode = sum of rewards (~ distinct achievements unlocked). BC-ing the best
    runs of a weak policy raises the demonstrator ceiling without training an agent."""
    import glob
    import shutil
    ensure_dir(out_dir)
    files = sorted(glob.glob(os.path.join(src_dir, "ep_*.npz")))
    if not files:
        raise FileNotFoundError(f"no shards in {src_dir!r}")
    rets = [(fp, float(np.load(fp)["rewards"].sum())) for fp in files]
    rets.sort(key=lambda x: -x[1])
    keep = rets[: max(1, int(round(frac * len(rets))))]
    for i, (fp, _r) in enumerate(keep):
        shutil.copy(fp, os.path.join(out_dir, f"ep_{i:05d}.npz"))
    meta = os.path.join(src_dir, "dataset_meta.json")
    if os.path.exists(meta):
        shutil.copy(meta, os.path.join(out_dir, "dataset_meta.json"))
    kept_r = [r for _f, r in keep]
    print(f"[filter_top] kept {len(keep)}/{len(files)} (top {frac:.0%}) -> {out_dir} | "
          f"return mean {np.mean(kept_r):.2f} (vs pool {np.mean([r for _f, r in rets]):.2f}), "
          f"max {np.max(kept_r):.2f}")
    return out_dir
