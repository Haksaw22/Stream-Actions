# VLM — pretrained-LLM-as-action-substrate

> **Snapshot of the project's early framing; corrected findings are in the top-level
> [ARTICLE.md](../ARTICLE.md) and [REVALIDATION.md](../REVALIDATION.md).**

Repurposing a pretrained LLM as an autoregressive **dynamical prior** that streams
*behaviour* (not verbal plans) for a game character — ultimately in Minecraft.
See [research-findings.md](research-findings.md) for the literature positioning and the
experiment design this code implements.

## The one falsifiable claim

> Pretrained-LLM geometry gives positive transfer to free-form embodied behaviour —
> measurable as sample-efficiency and generalization over an equal-size from-scratch
> sequence model — and a scaffold-then-fade curriculum can grow a compositional
> "action-language" inside that geometry without ever using the model as a verbal planner.

The research pass flagged the key risk: the transfer benefit may be a generic
**sequence-modeling prior**, not word semantics ([LID, Li et al. 2022](https://arxiv.org/abs/2202.01771)).
So Step 1 is built to *measure* that, with the controls that make the result honest.

## Step 1 (this repo): the falsifying-experiment harness on Crafter

[Crafter](https://github.com/danijar/crafter) is the cheap Minecraft mirror
(survival, crafting tech-tree, hazards, exploration; 17 discrete actions, 22
achievements). Step 1 stands up the env + data + a from-scratch Decision-Transformer
baseline + the near-zero-cost geometry probe. Steps 2–3 (LLM-init variants + the
matched-statistics / scrambled-input controls; Architecture A-vs-B) build on the
same harness — the swap-points are already stubbed in [vlm/model.py](vlm/model.py).

```
vlm/
  config.py    constants (actions/inventory/achievements) + dataclass configs
  env.py       Crafter wrapper -> image + 18-d symbolic ground-truth state
  collect.py   trajectory collection -> data/<run>/ep_*.npz + dataset_meta.json
  dataset.py   shards -> DT windows (returns-to-go); scramble-state control hook
  model.py     Decision Transformer (+ matched_statistics_init, load_gpt2_blocks)
  train.py     offline training loop
  evaluate.py  closed-loop Crafter rollout -> Crafter Score, survival, entropy
  probe.py     action co-occurrence -> PPMI+SVD -> analogy test vs Linzen baselines
scripts/run_step1.py   CLI
```

## Quickstart (cloud/GPU)

```bash
pip install -r requirements.txt

# 1. collect a dataset (heuristic policy: locomotion + interact-biased)
python scripts/run_step1.py collect --episodes 500 --policy heuristic

# 2. geometry precondition probe (no model, seconds) — the Architecture-B go/no-go
python scripts/run_step1.py probe --window 5

# 3. from-scratch DT baseline
python scripts/run_step1.py train --iters 20000

# 4. closed-loop evaluation
python scripts/run_step1.py eval --ckpt checkpoints/best.pt --episodes 100
```

### Smoke tests
```bash
python scripts/run_step1.py smoke            # tiny end-to-end (needs crafter)
python scripts/run_step1.py smoke --no-env   # model + probe only, no crafter install
```

## What Step 1 deliberately does NOT do yet
- No LLM initialization (that's Step 2 — `--init gpt2`, plus the matched-statistics
  and scrambled-input controls that decide whether any benefit is semantics or just
  a sequence prior).
- No Architecture B (proximity/attractor action firing) — gated on the probe verdict.
- Symbolic ground-truth state only (the "scaffold"); the **fade** to image-only
  observation is a later stage. `state_encoding="image"` is stubbed, not implemented.

## Notes
- Crafter Score = `exp(mean_i ln(1 + success%_i)) - 1` over the 22 achievements
  ([Hafner 2021](https://arxiv.org/abs/2109.06780)).
- Report **sample-efficiency curves and survival/diversity**, not ObtainDiamond —
  the project's framing is freedom/living behaviour, not task control.
- Constant orderings in `config.py` (actions/inventory/achievements) are load-bearing
  for the data format and the probe; do not reorder.
