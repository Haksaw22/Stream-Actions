"""Configuration + Crafter constants for the Step-1 scaffold.

All configs are plain dataclasses so they can be constructed in code or from a
small CLI without a yaml dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

# --------------------------------------------------------------------------- #
# Crafter constants (crafter >= 1.8), cross-checked against danijar/crafter's
# data.yaml. Keep these orderings FIXED — the data format, the symbolic state
# vector and the probe all depend on them.
# --------------------------------------------------------------------------- #

# 17 discrete actions, in Crafter's native index order (action id == list index).
ACTIONS: List[str] = [
    "noop",
    "move_left",
    "move_right",
    "move_up",
    "move_down",
    "do",
    "sleep",
    "place_stone",
    "place_table",
    "place_furnace",
    "place_plant",
    "make_wood_pickaxe",
    "make_stone_pickaxe",
    "make_iron_pickaxe",
    "make_wood_sword",
    "make_stone_sword",
    "make_iron_sword",
]
NUM_ACTIONS = len(ACTIONS)  # 17

# 16 inventory keys, in a fixed order (counts, incl. vitals health/food/drink/energy).
INVENTORY_KEYS: List[str] = [
    "health",
    "food",
    "drink",
    "energy",
    "sapling",
    "wood",
    "stone",
    "coal",
    "iron",
    "diamond",
    "wood_pickaxe",
    "stone_pickaxe",
    "iron_pickaxe",
    "wood_sword",
    "stone_sword",
    "iron_sword",
]

# 22 achievements (the Crafter Score basis), alphabetical to match crafter's dict.
ACHIEVEMENTS: List[str] = [
    "collect_coal",
    "collect_diamond",
    "collect_drink",
    "collect_iron",
    "collect_sapling",
    "collect_stone",
    "collect_wood",
    "defeat_skeleton",
    "defeat_zombie",
    "eat_cow",
    "eat_plant",
    "make_iron_pickaxe",
    "make_iron_sword",
    "make_stone_pickaxe",
    "make_stone_sword",
    "make_wood_pickaxe",
    "make_wood_sword",
    "place_furnace",
    "place_plant",
    "place_stone",
    "place_table",
    "wake_up",
]
NUM_ACHIEVEMENTS = len(ACHIEVEMENTS)  # 22

# Crafter starts the player with these vital levels (used to seed the t=0 state).
INITIAL_VITALS = {"health": 9, "food": 9, "drink": 9, "energy": 9}

# Symbolic ground-truth state = inventory (16) + player_pos (2, normalized by area).
SYMBOLIC_STATE_DIM = len(INVENTORY_KEYS) + 2  # 18

# Backbone capacity presets. The SAME preset is applied to every arm of the
# experiment (scratch / gpt2 / matched_stats / scrambled) so the comparison is
# matched-capacity. "dev" is for smoke/debug only — too small for a real claim.
CAPACITY_PRESETS: Dict[str, dict] = {
    "dev": dict(n_embd=256, n_layer=4, n_head=4, gpt2_name="gpt2"),       # ~smoke only
    "distilgpt2": dict(n_embd=768, n_layer=6, n_head=12, gpt2_name="distilgpt2"),
    "gpt2": dict(n_embd=768, n_layer=12, n_head=12, gpt2_name="gpt2"),
}


# --------------------------------------------------------------------------- #
# Configs
# --------------------------------------------------------------------------- #
@dataclass
class CrafterConfig:
    area: tuple = (64, 64)
    view: tuple = (9, 9)
    size: tuple = (64, 64)   # rendered observation resolution (H, W)
    length: int = 10000      # max episode length (Crafter default)
    seed: Optional[int] = None


@dataclass
class DataConfig:
    data_dir: str = "data/crafter"
    num_episodes: int = 200
    max_episodes: Optional[int] = None  # cap episodes USED for training (data-budget sweep)
    max_steps: int = 10000          # per-episode cap during collection
    policy: str = "scripted"        # "random" | "heuristic" | "scripted"
    save_images: bool = True        # store the 64x64x3 frames (large) for image-state mode
    state_encoding: str = "symbolic"  # "symbolic" | "image"
    seed: int = 0

    # dataset/training-time knobs (threaded into TrajectoryDataset)
    gamma: float = 1.0
    normalize: bool = True
    scramble_state: bool = False    # Step-2 control (see model.freeze_state_embed)
    scramble_seed: int = 0
    fade_fraction: float = 0.0      # symbolic feature-dropout (graded scaffold->fade)


@dataclass
class DTConfig:
    # Backbone size. Use CAPACITY_PRESETS to keep arms matched; "dev" default.
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    context_len: int = 20           # K timesteps -> 3K tokens
    dropout: float = 0.1
    max_ep_len: int = 10000

    state_encoding: str = "symbolic"  # must match DataConfig
    act_dim: int = NUM_ACTIONS

    # Initialization mode (all arms share capacity; only init differs).
    #   "scratch"        -> standard random init (baseline)
    #   "gpt2"           -> load HF GPT-2 transformer blocks (dims must match preset)
    #   "matched_stats"  -> random init matched to GPT-2 per-tensor mean/std (FPT control)
    init: str = "scratch"
    gpt2_name: str = "gpt2"

    # Step-2 scrambled-input control only tests anything if the state embedding is
    # frozen (otherwise a trainable Linear absorbs the permutation for free).
    freeze_state_embed: bool = False


@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 6e-4
    weight_decay: float = 1e-4
    warmup_iters: int = 1000
    max_iters: int = 20000
    grad_clip: float = 0.25

    # DT conditioning target. None -> derive from the data (quantile of episode
    # returns) so it is in-distribution, then persist it in the checkpoint.
    target_return: Optional[float] = None
    target_quantile: float = 0.9
    eval_every: int = 2000
    eval_episodes: int = 20
    eval_seed: int = 123            # fixed for reproducible Crafter Score
    sample_actions: bool = False    # argmax (False) vs sample (True) at eval

    device: str = "auto"            # "auto" | "cpu" | "cuda"
    seed: int = 0
    ckpt_dir: str = "checkpoints"
    log_path: str = "logs/train.csv"
    skip_eval: bool = False         # set True for env-free smoke tests


@dataclass
class ProbeConfig:
    data_dir: str = "data/crafter"
    window: int = 5                 # co-occurrence window (timesteps)
    embed_dim: int = 8              # SVD factorization dim for action vectors
    whiten: bool = True             # causal-inner-product whitening before 3CosAdd
    n_null: int = 200               # permutation-null shuffles for significance
    alpha: float = 0.05
    out_path: str = "logs/probe_report.json"
    make_plot: bool = False         # requires matplotlib
    seed: int = 0


@dataclass
class Step1Config:
    crafter: CrafterConfig = field(default_factory=CrafterConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: DTConfig = field(default_factory=DTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def apply_capacity(model_cfg: DTConfig, name: str) -> DTConfig:
    """Set n_embd/n_layer/n_head/gpt2_name on a DTConfig from a preset."""
    if name not in CAPACITY_PRESETS:
        raise ValueError(f"unknown capacity {name!r}; choose from {list(CAPACITY_PRESETS)}")
    p = CAPACITY_PRESETS[name]
    model_cfg.n_embd = p["n_embd"]
    model_cfg.n_layer = p["n_layer"]
    model_cfg.n_head = p["n_head"]
    model_cfg.gpt2_name = p["gpt2_name"]
    return model_cfg


def state_dim_for(encoding: str) -> int:
    """Input state dimensionality for the DT's state encoder."""
    if encoding == "symbolic":
        return SYMBOLIC_STATE_DIM
    if encoding == "image":
        return -1  # handled by a CNN encoder; not a flat dim
    raise ValueError(f"unknown state_encoding: {encoding!r}")
