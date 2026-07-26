"""Offline behaviour-cloning trainer for the recurrent MC substrate.

Mirrors vlm/train.py but for image+factored-action sequences. Threads the same
falsification controls (init scratch/gpt2/matched_stats, freeze_backbone) and the
scaffold->fade knob. Closed-loop eval needs the env (MC-2 / cluster) and is omitted here.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import DataLoader

from vlm.model import (_assert_gpt2_compatible, _copy_gpt2_blocks, _load_gpt2,
                       _matched_statistics_from_gpt2)
from vlm.utils import CSVLogger, count_params, ensure_dir, get_device, set_seed
from .dataset import MCSequenceDataset
from .recurrent import MCRecurrentSubstrate, SlottedMCRecurrentSubstrate
from .substrate import MCConfig


@dataclass
class MCTrainConfig:
    data_dir: str = "data/mc"
    context_len: int = 16
    state_dim: int = 512
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_iters: int = 500
    max_iters: int = 20000
    grad_clip: float = 1.0
    fade_fraction: float = 0.0
    use_slots: bool = False      # use SlottedMCRecurrentSubstrate (modular state, composition-capable)
    device: str = "auto"
    seed: int = 0
    ckpt_dir: str = "checkpoints/mc"
    log_path: str = "logs/mc_train.csv"


def _apply_init(model: MCRecurrentSubstrate, cfg: MCConfig) -> None:
    if cfg.init == "scratch":
        return
    gpt2 = _load_gpt2(cfg.gpt2_name)
    _assert_gpt2_compatible(model, gpt2)
    (_copy_gpt2_blocks if cfg.init == "gpt2" else _matched_statistics_from_gpt2)(model, gpt2)


def _cycle(loader):
    while True:
        for b in loader:
            yield b


def train_mc(mc_cfg: MCConfig, tcfg: Optional[MCTrainConfig] = None, smoke: bool = False):
    tcfg = tcfg or MCTrainConfig()
    if smoke:
        tcfg.max_iters, tcfg.warmup_iters, tcfg.batch_size = 10, 2, 2

    set_seed(tcfg.seed)
    device = get_device(tcfg.device)
    ensure_dir(tcfg.ckpt_dir)
    logger = CSVLogger(tcfg.log_path)

    ds = MCSequenceDataset(tcfg.data_dir, context_len=tcfg.context_len,
                           fade_fraction=tcfg.fade_fraction,
                           scramble=mc_cfg.scramble, scramble_seed=mc_cfg.scramble_seed)
    mc_cfg.privileged_dim = ds.privileged_dim   # match the data (incl. availability channel)
    loader = DataLoader(ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=False)
    batches = _cycle(loader)

    Substrate = SlottedMCRecurrentSubstrate if tcfg.use_slots else MCRecurrentSubstrate
    model = Substrate(mc_cfg, state_dim=tcfg.state_dim).to(device)
    _apply_init(model, mc_cfg)
    print(f"[mc-train] params={count_params(model):,} device={device} arm={mc_cfg.arm} "
          f"init={mc_cfg.init} frozen_backbone={mc_cfg.freeze_backbone} "
          f"backbone={'slotted x'+str(mc_cfg.n_slots) if tcfg.use_slots else 'single-GRU'}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=tcfg.lr, weight_decay=tcfg.weight_decay)

    def lr_factor(it):
        if it < tcfg.warmup_iters:
            return (it + 1) / max(1, tcfg.warmup_iters)
        prog = (it - tcfg.warmup_iters) / max(1, tcfg.max_iters - tcfg.warmup_iters)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    # P0 (fixed 2026-06-27): Arm-B whitening must be ACTIVE while the decoders train, else fitting it
    # post-hoc mutates the saved policy (the decoders were trained against the un-whitened metric ->
    # installing whitening flips ~all argmax actions). Fit it ONCE after a short warmup (the trunk
    # hiddens have stabilized) and train the remaining iters in whitened space, so the checkpoint
    # computes exactly the function its loss was measured on.
    whiten_fit_iter = max(tcfg.warmup_iters, tcfg.max_iters // 10) if mc_cfg.arm == "B" else -1

    model.train()
    for it in range(tcfg.max_iters):
        if it == whiten_fit_iter:
            model.eval()
            hi, hp = [], []
            for _ in range(8):
                wimgs, wpriv, _b, _c = [b.to(device) for b in next(batches)]
                hi.append(wimgs); hp.append(wpriv)
            model.fit_whitening_(torch.cat(hi), torch.cat(hp))
            print(f"[mc-train] fit Arm-B whitening at it {it} on "
                  f"{sum(x.shape[0]*x.shape[1] for x in hi)} hiddens "
                  f"(head.whitened={float(model.head.whitened):.0f}); decoders train whitened from here")
            model.train()
        imgs, priv, bt, ct = [b.to(device) for b in next(batches)]
        loss = model.loss(imgs, priv, bt, ct)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, tcfg.grad_clip)
        opt.step()
        sched.step()
        if (it + 1) % 100 == 0 or it == 0:
            print(f"  it {it+1}/{tcfg.max_iters} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}")
            logger.log(dict(iter=it + 1, loss=round(loss.item(), 5), lr=sched.get_last_lr()[0]))

    if mc_cfg.arm == "B":
        assert float(model.head.whitened) == 1.0, "Arm-B whitening was not fit during training"

    mean, std, perm = ds.normalizer()
    torch.save(dict(state_dict=model.state_dict(), cfg=mc_cfg, state_dim=tcfg.state_dim,
                    priv_mean=mean, priv_std=std, perm=perm),
               os.path.join(tcfg.ckpt_dir, "last.pt"))
    print("[mc-train] done")
    return model
