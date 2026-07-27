# Stream Actions, Not Thoughts - an LLM as an action substrate

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Haksaw22/Stream-Actions/blob/main/playground.ipynb)
**Start here:** [`playground.ipynb`](playground.ipynb) (pre-executed) · [the article](https://app.notion.com/p/Stream-Actions-Not-Thoughts-3a735890b98b81a8ae55f3adc54d44d4)

A research record: can a pretrained LLM serve as the *body* of an embodied agent - thin
keyboard-level primitives streamed from its sequence machinery, meaning left to emerge
from context - rather than as a verbal planner? Target: open-ended "living" behaviour in
Minecraft; venue so far: partially-observed gridworlds + a real-VPT-data pipeline.

**Read the story:** [ARTICLE.md](ARTICLE.md) - the status article (opens with a
synopsis so you know what you're getting).

> ⚠️ Naming note: "VLM" was this project's working folder name; it is **not** a
> vision-language model.

## Honest status, in one table

| Claim | Status | Number that carries it |
|---|---|---|
| A thin primitive's meaning is inferred from interaction history (belief state) | **validated** (small scale; meta-RL canon, confound-free) | mode decode 0.998 vs 0.235 pre / 0.228 obs-only; p < 0.0022 |
| Word-anchoring new action tokens helps | **validated, reframed**: structured prior at small norm, *not* word semantics | correct 0.96 vs shuffled 0.88 (within noise); norm-matched random 0.72 |
| Pretrained substrate beats scratch | **validated, conditional**: only via its own LM head at low data | held-out composition 0.61–0.83 vs exactly 0.00 (six runs each) |
| Compositional behaviour emerges | **refuted**: representation composes, behaviour doesn't; needs imposed structure | 0.23 behaviour vs 0.94 seen; slots × factored readout → 0.52 discovered / 0.85 imposed |
| "Emergent foraging" (streamed frozen-LM agent) | **RETRACTED** - winning cell had no learned component | metrics bit-identical across disposition-inverted projectors; median 30 ≈ one apple, one seed |
| The LLM does real work in closed-loop survival (H4) | **untested** - pre-registered, wrapper unimplemented | [`research/proto/living_eval.py:175`](research/proto/living_eval.py#L175) |
| Scaffold-then-*fade* | **untested at scale** - fade ≈ keep at small scale | fade 0.96 vs keep 0.98 (language-free eval) |

Figures: [figures/](figures/) · every number sourced to a committed artifact in
[REVALIDATION.md](REVALIDATION.md) · parsed verified numbers in [data/](data/).

![the composition ladder](figures/f_ladder.png)

## Map

```
ARTICLE.md            the status article (start here)
REVALIDATION.md       intent check + spot-check of every quoted number
figures/              article figures + make_figures.py (rebuilds them)
data/                 verified_numbers.json + SUMMARY.md - numbers parsed from the
                      committed result JSONs/CSVs, with per-file provenance
revalidation/         fresh re-run logs (item-3 control, item-6 belief test)
playground.ipynb      pre-executed: rebuilds the figures from data/ and reproduces
                      the retraction's decisive bit-identity check from raw JSONs
research/             the vendored project record, lightly edited for publication
                      (tooling references and working-notes vocabulary removed; all
                      numbers and findings unchanged): code (proto/, vlm/, minecraft/),
                      committed logs/results incl. the audit outputs
                      (logs/review_results*/), REVIEW-2026-06-10.md, and STAGE2-PLAN.md
```

The working notes that carried the project's running state are not shipped; the record
here is the raw material - code, committed logs and result files, and the audit outputs
under `research/logs/review_results/` (first audit pass) and
`research/logs/review_results_s49/` (second pass, which produced the retraction).
`REVIEW-2026-06-10.md` (the first correction cycle's write-up) is included because some
probe outputs recorded there are the only committed source for numbers quoted above.
Beyond the light edits noted above (tooling references, working-notes vocabulary,
repointed cross-references), no numbers or findings were edited retroactively.

## Reproduce

The small-scale experiments are CPU-only and run in minutes each:

```bash
pip install torch transformers numpy matplotlib
cd research
python proto/run_control.py       # the item-3 confound control
python proto/run_latent.py        # the belief-state test (3 seeds)
python proto/run_discriminate.py  # anchoring vs shuffled/GloVe controls
```

`playground.ipynb` needs only `numpy`/`matplotlib`/stdlib - it rebuilds every figure
from `data/` and re-verifies the retraction's bit-identity finding from the vendored
JSONs without training anything.

## Status & what's next

Status release (article + record); the experiments continue. The pre-registered decisive experiment - H4,
LLM-init vs scratch vs scrambled on closed-loop Craftax survival, ≥5 seeds,
Kaplan–Meier + log-rank, null pre-committed as a finding - is specified in
[`research/STAGE2-PLAN.md`](research/STAGE2-PLAN.md) and is the single next step if this
project resumes.

*License: [MIT](LICENSE).*
