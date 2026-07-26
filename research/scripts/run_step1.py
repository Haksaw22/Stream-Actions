#!/usr/bin/env python
"""Step-1 CLI: collect -> probe -> train -> eval.

All experiment arms share a --capacity preset so the comparison is matched-capacity:
  scratch:        python scripts/run_step1.py train --capacity gpt2 --init scratch
  gpt2 transfer:  python scripts/run_step1.py train --capacity gpt2 --init gpt2
  FPT control:    python scripts/run_step1.py train --capacity gpt2 --init matched_stats
  scramble ctrl:  python scripts/run_step1.py train --capacity gpt2 --init gpt2 --scramble --freeze-state-embed

Examples
--------
  python scripts/run_step1.py collect --episodes 500 --policy scripted
  python scripts/run_step1.py probe   --window 5
  python scripts/run_step1.py train   --capacity gpt2 --init scratch --iters 20000
  python scripts/run_step1.py eval    --ckpt checkpoints/best.pt --episodes 100
  python scripts/run_step1.py smoke --no-env   # model+probe only, no crafter
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm.config import (  # noqa: E402
    CrafterConfig, DataConfig, DTConfig, ProbeConfig, TrainConfig, apply_capacity,
)


def cmd_collect(args):
    from vlm.collect import collect
    dc = DataConfig(data_dir=args.data_dir, num_episodes=args.episodes,
                    policy=args.policy, seed=args.seed, save_images=not args.no_images)
    collect(dc, CrafterConfig(seed=args.seed))


def cmd_probe(args):
    from vlm.probe import run_probe
    run_probe(ProbeConfig(data_dir=args.data_dir, window=args.window, embed_dim=args.dim,
                          whiten=not args.no_whiten, n_null=args.n_null,
                          out_path=args.out, make_plot=args.plot, seed=args.seed))


def cmd_train(args):
    from vlm.train import train
    mcfg = DTConfig(context_len=args.context, init=args.init,
                    freeze_state_embed=args.freeze_state_embed)
    apply_capacity(mcfg, args.capacity)
    dcfg = DataConfig(data_dir=args.data_dir, scramble_state=args.scramble,
                      scramble_seed=args.scramble_seed, fade_fraction=args.fade)
    tcfg = TrainConfig(max_iters=args.iters, seed=args.seed, device=args.device,
                       eval_seed=args.eval_seed, skip_eval=args.no_eval,
                       target_return=args.target_return)
    train(dcfg, mcfg, tcfg, CrafterConfig())


def cmd_eval(args):
    from vlm.evaluate import load_and_evaluate
    tcfg = TrainConfig(eval_seed=args.eval_seed, sample_actions=args.sample,
                       target_return=args.target_return)
    m = load_and_evaluate(args.ckpt, CrafterConfig(seed=args.eval_seed), tcfg,
                          num_episodes=args.episodes, device=args.device)
    print({k: v for k, v in m.items() if not isinstance(v, dict)})


def _synth_data(d, episodes=6, seed=0):
    rng = np.random.default_rng(seed)
    for ep in range(episodes):
        T = int(rng.integers(30, 80))
        np.savez_compressed(os.path.join(d, f"ep_{ep:05d}.npz"),
            states=rng.standard_normal((T, 18)).astype(np.float32),
            actions=rng.integers(0, 17, size=T).astype(np.int64),
            rewards=(rng.random(T) < 0.1).astype(np.float32),
            dones=np.zeros(T, bool),
            achievements=rng.integers(0, 2, size=(T, 22)).astype(np.int32),
            died=np.asarray(False, dtype=bool))


def cmd_smoke(args):
    from vlm.probe import run_probe
    from vlm.train import train
    if args.no_env:
        d = tempfile.mkdtemp(prefix="vlm_smoke_")
        _synth_data(d)
        run_probe(ProbeConfig(data_dir=d, n_null=20, out_path=os.path.join(d, "probe.json")))
        train(DataConfig(data_dir=d), DTConfig(n_layer=2, n_head=2, n_embd=64, context_len=8),
              TrainConfig(log_path="logs/smoke_train.csv"), CrafterConfig(), smoke=True)
    else:
        from vlm.collect import collect
        collect(DataConfig(data_dir="data/smoke", num_episodes=3), CrafterConfig(), smoke=True)
        run_probe(ProbeConfig(data_dir="data/smoke", n_null=20, out_path="logs/smoke_probe.json"))
        train(DataConfig(data_dir="data/smoke"),
              DTConfig(n_layer=2, n_head=2, n_embd=64, context_len=8),
              TrainConfig(log_path="logs/smoke_train.csv"), CrafterConfig(), smoke=True)
    print("\nSMOKE OK")


def main():
    p = argparse.ArgumentParser(description="VLM Step-1 harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect"); c.set_defaults(fn=cmd_collect)
    c.add_argument("--data-dir", default="data/crafter")
    c.add_argument("--episodes", type=int, default=200)
    c.add_argument("--policy", choices=["random", "heuristic", "scripted"], default="scripted")
    c.add_argument("--no-images", action="store_true")
    c.add_argument("--seed", type=int, default=0)

    pr = sub.add_parser("probe"); pr.set_defaults(fn=cmd_probe)
    pr.add_argument("--data-dir", default="data/crafter")
    pr.add_argument("--window", type=int, default=5)
    pr.add_argument("--dim", type=int, default=8)
    pr.add_argument("--no-whiten", action="store_true")
    pr.add_argument("--n-null", type=int, default=200)
    pr.add_argument("--out", default="logs/probe_report.json")
    pr.add_argument("--plot", action="store_true")
    pr.add_argument("--seed", type=int, default=0)

    t = sub.add_parser("train"); t.set_defaults(fn=cmd_train)
    t.add_argument("--data-dir", default="data/crafter")
    t.add_argument("--capacity", choices=["dev", "distilgpt2", "gpt2"], default="dev")
    t.add_argument("--init", choices=["scratch", "gpt2", "matched_stats"], default="scratch")
    t.add_argument("--iters", type=int, default=20000)
    t.add_argument("--context", type=int, default=20)
    t.add_argument("--scramble", action="store_true")
    t.add_argument("--scramble-seed", type=int, default=0)
    t.add_argument("--freeze-state-embed", action="store_true")
    t.add_argument("--fade", type=float, default=0.0)
    t.add_argument("--target-return", type=float, default=None)
    t.add_argument("--device", default="auto")
    t.add_argument("--eval-seed", type=int, default=123)
    t.add_argument("--no-eval", action="store_true")
    t.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("eval"); e.set_defaults(fn=cmd_eval)
    e.add_argument("--ckpt", default="checkpoints/best.pt")
    e.add_argument("--episodes", type=int, default=100)
    e.add_argument("--eval-seed", type=int, default=123)
    e.add_argument("--device", default="auto")
    e.add_argument("--target-return", type=float, default=None)
    e.add_argument("--sample", action="store_true")

    s = sub.add_parser("smoke"); s.set_defaults(fn=cmd_smoke)
    s.add_argument("--no-env", action="store_true", help="skip crafter; synth data + model + probe")

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
