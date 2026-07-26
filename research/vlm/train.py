"""Offline Decision-Transformer training loop."""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Optional

import torch
from torch.utils.data import DataLoader

from .config import CrafterConfig, DataConfig, DTConfig, TrainConfig
from .dataset import TrajectoryDataset
from .model import DecisionTransformer
from .utils import CSVLogger, count_params, ensure_dir, get_device, set_seed


def _lr_factor(it: int, warmup: int, total: int) -> float:
    if it < warmup:
        return (it + 1) / max(1, warmup)
    progress = (it - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _cycle(loader):
    while True:
        for b in loader:
            yield b


def train(
    data_cfg: Optional[DataConfig] = None,
    model_cfg: Optional[DTConfig] = None,
    train_cfg: Optional[TrainConfig] = None,
    crafter_cfg: Optional[CrafterConfig] = None,
    smoke: bool = False,
):
    data_cfg = data_cfg or DataConfig()
    model_cfg = model_cfg or DTConfig()
    train_cfg = train_cfg or TrainConfig()
    crafter_cfg = crafter_cfg or CrafterConfig()
    if smoke:
        train_cfg.max_iters = 20
        train_cfg.warmup_iters = 5
        train_cfg.batch_size = 8
        train_cfg.skip_eval = True

    set_seed(train_cfg.seed)
    device = get_device(train_cfg.device)
    ensure_dir(train_cfg.ckpt_dir)
    logger = CSVLogger(train_cfg.log_path)

    ds = TrajectoryDataset(
        data_dir=data_cfg.data_dir,
        context_len=model_cfg.context_len,
        gamma=data_cfg.gamma,
        state_encoding=model_cfg.state_encoding,
        scramble_state=data_cfg.scramble_state,
        scramble_seed=data_cfg.scramble_seed,
        fade_fraction=data_cfg.fade_fraction,
        normalize=data_cfg.normalize,
        max_episodes=data_cfg.max_episodes,
    )
    if len(ds) == 0:
        raise ValueError(f"empty dataset at {data_cfg.data_dir!r}")
    model_cfg.max_ep_len = max(model_cfg.max_ep_len, ds.max_ep_len)

    # derive an in-distribution DT conditioning target if not given, then freeze it
    if train_cfg.target_return is None:
        train_cfg.target_return = ds.target_return_suggestion(train_cfg.target_quantile)
    mean, std, perm, return_scale = ds.normalizer()
    print(f"[train] target_return={train_cfg.target_return:.2f} return_scale={return_scale:.2f} "
          f"episodes={len(ds.episodes)}")

    # drop_last=False so a small/sparse collect cannot yield 0 batches (-> hang)
    loader = DataLoader(ds, batch_size=train_cfg.batch_size, shuffle=True,
                        num_workers=0, drop_last=False)
    batches = _cycle(loader)

    model = DecisionTransformer.from_config(model_cfg).to(device)
    print(f"[train] DT params: {count_params(model):,} | device={device} | init={model_cfg.init} "
          f"| frozen_state_embed={model_cfg.freeze_state_embed}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: _lr_factor(it, train_cfg.warmup_iters, train_cfg.max_iters))

    norm = (mean, std, perm, return_scale)
    best_score = -1.0
    model.train()
    for it in range(train_cfg.max_iters):
        batch = [b.to(device) for b in next(batches)]
        loss = model.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, train_cfg.grad_clip)
        opt.step()
        sched.step()

        if (it + 1) % 100 == 0 or it == 0:
            print(f"  it {it+1:>6}/{train_cfg.max_iters}  loss {loss.item():.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}")
            logger.log(dict(iter=it + 1, loss=round(loss.item(), 5), lr=sched.get_last_lr()[0]))

        if not train_cfg.skip_eval and (it + 1) % train_cfg.eval_every == 0:
            from .evaluate import evaluate
            eval_cfg = dataclasses.replace(crafter_cfg, seed=train_cfg.eval_seed)
            model.eval()
            metrics = evaluate(model, eval_cfg, train_cfg, state_norm=norm,
                               num_episodes=train_cfg.eval_episodes)
            model.train()
            print(f"  [eval @ {it+1}] crafter_score={metrics['crafter_score']:.3f} "
                  f"len={metrics['mean_length']:.0f} ret={metrics['mean_return']:.2f}")
            logger.log(dict(iter=it + 1, eval_seed=train_cfg.eval_seed,
                            **{f"eval_{k}": v for k, v in metrics.items()
                               if not isinstance(v, (dict, list))}))
            if metrics["crafter_score"] > best_score:
                best_score = metrics["crafter_score"]
                _save(model, model_cfg, train_cfg, norm, train_cfg.ckpt_dir, "best.pt")

    _save(model, model_cfg, train_cfg, norm, train_cfg.ckpt_dir, "last.pt")
    print(f"[train] done. best crafter_score={best_score:.3f}")
    return model


def _save(model, model_cfg, train_cfg, norm, ckpt_dir, name):
    mean, std, perm, return_scale = norm
    torch.save(dict(state_dict=model.state_dict(), cfg=model_cfg,
                    state_mean=mean, state_std=std, perm=perm,
                    return_scale=return_scale, target_return=train_cfg.target_return),
               os.path.join(ckpt_dir, name))
