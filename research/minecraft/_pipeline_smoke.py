"""Local end-to-end MC pipeline smoke (no minerl, no GPU, Windows-safe): synthetic Minecraft-shaped
shards -> MCSequenceDataset -> MCRecurrentSubstrate BC training -> (Arm B) whitening fit -> save.

This exercises everything in the real MC-1 path EXCEPT the Minecraft env itself (which is
cluster-only). Green here means the data contract, the dataset, the substrate, both arms, the
scaffold-fade availability channel, and the trainer all agree on the dims and run.

  python -m minecraft._pipeline_smoke
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .env_spec import NUM_BUTTONS, NUM_CAMERA
from .ingest import PRIVILEGED_DIM, encode_privileged, write_meta, write_shard
from .substrate import MCConfig
from .train_mc import MCTrainConfig, train_mc


def _synthetic_shards(data_dir: str, n_ep: int = 4, T: int = 20, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for ep in range(n_ep):
        frames = [dict(xpos=float(rng.normal()), ypos=64.0, zpos=float(rng.normal()),
                       yaw=float(rng.uniform(-180, 180)), pitch=float(rng.uniform(-90, 90)),
                       isGuiOpen=bool(rng.random() < 0.1), hotbar=int(rng.integers(0, 9)),
                       tick=t * 50, inventory={"log": int(rng.integers(0, 6)),
                                               "minecraft:cobblestone": int(rng.integers(0, 30))})
                  for t in range(T)]
        priv = np.stack([encode_privileged(f) for f in frames])
        assert priv.shape == (T, PRIVILEGED_DIM)
        write_shard(data_dir, ep,
                    images=rng.integers(0, 256, (T, 128, 128, 3), np.uint8),
                    buttons=rng.integers(0, NUM_BUTTONS, T),
                    cameras=rng.integers(0, NUM_CAMERA, T),
                    privileged=priv, rewards=rng.random(T).astype(np.float32))
    write_meta(data_dir, source="synthetic-smoke", n_episodes=n_ep)


def main() -> None:
    with tempfile.TemporaryDirectory() as root:
        data = os.path.join(root, "data")
        _synthetic_shards(data)
        for arm in ("A", "B"):
            cfg = MCConfig(n_embd=128, n_layer=2, n_head=4, n_triggers=16, arm=arm,
                           freeze_backbone=True, freeze_state_proj=True)
            tcfg = MCTrainConfig(data_dir=data, context_len=8, state_dim=64,
                                 ckpt_dir=os.path.join(root, f"ckpt_{arm}"),
                                 log_path=os.path.join(root, f"log_{arm}.csv"))
            m = train_mc(cfg, tcfg, smoke=True)
            if arm == "B":
                assert float(m.head.whitened) == 1.0, "Arm-B whitening not fit by train_mc"
            assert m.cfg.privileged_dim == PRIVILEGED_DIM + 1, m.cfg.privileged_dim  # +avail channel
        print(f"MC local pipeline smoke OK: ingest(priv_dim={PRIVILEGED_DIM}) -> dataset -> "
              f"recurrent substrate (Arm A+B, whitening fit) -> train+save. Env is the only "
              f"cluster-only piece left for MC-0.")


if __name__ == "__main__":
    main()
