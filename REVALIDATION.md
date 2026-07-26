# Intent check + revalidation of the article's numbers

Before repeating any claim from this project's own documentation publicly, I checked the
article against the original intent for the project, then spot-checked the specific
numbers the article quotes against committed artifacts and, where cheap, fresh re-runs.
This project had already had two full internal audit passes before this check; their raw
outputs ship with the vendored record (`research/logs/review_results/`,
`research/logs/review_results_s49/`), along with the first pass's write-up
(`research/REVIEW-2026-06-10.md`). The running working notes themselves are not shipped —
the raw outputs, code, and logs are.

## Intent check (drafted from the original design notes)

1. Use a **pretrained LLM as the base** for embodied behaviour: project the world into
   its space and stream actions from its sequence machinery — never verbal planning
   ("stream actions, not thoughts").
2. Actions are **thin human-style primitives** whose meaning emerges from context, like
   word polysemy, and should **compose**.
3. New action/env tokens start **anchored at their word embeddings**; a descriptive
   scaffold grounds them early **then fades**, leaving env-specific meaning.
4. Training follows **freeze → projector → LoRA → fine-tune** — explicitly *not* "find
   one magic projection and get behaviour for free".
5. Goal: **"living" behaviour** in Minecraft — survival and variety with no task reward;
   avoid-death emergent, not a rule.

**Fidelity verdict: PASS with documented deviations.** Sessions 1–7 track the intent
(with one big early gap — no experiment ran the *conjunction* until 2026-06-11, a drift
the first review caught). Sessions 8–9 deviated in mechanism (frozen-everything hardening
contradicting intent line 4; the retracted headline) — caught and corrected in the audit
pass I ran on 2026-07-19. The article presents the deviations as part of the story
rather than smoothing them over, which is the honest thing this record supports.

## Spot-checks of every number the article quotes

Legend: ✅ = verified against the named committed artifact (and/or re-run live this
session). All paths relative to `research/`.

| # | Article claim | Source artifact | Check |
|---|---|---|---|
| 1 | Item-3 confound: action token 0.70 beaten by obs/state tokens at 1.00 (act-dep 0.084) | `logs/repro_control.log` (independent repro) | ✅ exact; **re-run live this session** → `revalidation/rerun_control.log` |
| 2 | Anchoring table 0.700 / 0.956 / 0.878 / 0.822 / 0.844 | `logs/discriminate.log` (full stdout, 3 seeds, per-seed lists) | ✅ exact |
| 3 | Norm 2×2: 0.722 norm-matched random, 0.755 up-scaled GPT-2, anchor norms 1.9 vs default 10.2 | `logs/anchor_matched.log` | ✅ exact |
| 4 | Belief state: 0.998±0.002 post / 0.235 pre / 0.228 obs-only / 0.991 use / retained 0.998 / p<0.0022; no-outcome control ≈ chance | `logs/item6_repro.log` (committed independent repro) | ✅ exact; **re-run live this session** → `revalidation/rerun_latent.log` |
| 5 | Composition: held-out joint 0.23 vs seen 0.94; cross-decode 0.73/0.74; obs-only ≈ chance; 63% of errors land on seen combos | REVIEW-2026-06-10 §1 (original claim + independent repro 0.247±0.090 / 0.945) + `logs/audit_comp_diag_s0.log` (0.630 seen-set rate, φ=−0.460) | ✅ (see stats caveat below) |
| 6 | Ladder: 0.116 / 0.062 / 0.074 / 0.082 / 0.018 / 0.319 / 0.471 / 0.522 / 0.845 | `logs/disent_results/*.json` (27 files) + `logs/disent_ext.log`; parsed in `data/verified_numbers.json` | ✅ exact (see deviation note 1) |
| 7 | Hard-slots ≈0.85 partly by-construction; honest number = discovered 0.52 | REVIEW-2026-06-10 §2 (adversarially verified reinterpretation) | ✅ (interpretive, sourced) |
| 8 | Held-out-order law: single 0.888 diag → 0.276 pair; slots_joint 0.951 → 0.229; broken factors ≈0.6 vs covered ≈0.97; hard_slots order-robust | `logs/compgrid3_results/*.json`; parsed in `data/` | ✅ exact (see deviation note 2) |
| 9 | Transformer ≠ slots: sc-factored seen 0.997 → held 0.002 (2-factor); diag 0.626 / pair 0.099 (3-factor) | REVIEW §6d tables; `logs/lang_compgrid_results/`, `logs/lang_compgrid3_results/` | ✅ |
| 10 | LangLatentGrid low-data: pt cells 0.89–0.98 final vs sc 0.22–0.27; pt-rand-none unstable (0.95/0.43/0.30 per seed); anchor 0.94; shuffled 0.89; fade ≈ keep | `logs/langgrid_results/*_low.json`; parsed in `data/` | ✅ exact (see deviation note 3) |
| 11 | LM-head fair test: pt-diag held 0.61–0.83 over six runs (mean 0.76); pt-pair 0.41; sc exactly 0.00 in all six; high-data scratch 0.42/0.27 (n=1) | `logs/lang_compgrid3_lmhead_results/*.json`; parsed in `data/` | ✅ exact (see deviation note 4) |
| 12 | Retraction: bit-identical rollout metrics across disposition-inverted projectors; lava gap +0.092 vs −0.498; median 30; forager 65 with 79.5% censored; carry-inert KL 1.97 vs 0.05 (96% vs 3%) | `logs/latent_merge_stream_results/pt_text_noaf_rep1.0.json` vs `pt_text_pred_noaf_rep1.0.json` + the sc files | ✅ **verified bit-for-bit this session**: the streamed-agent (`prior`) metrics blocks are identical incl. `time_on_viable=0.9659224567901346` (the single-frame *control* arm differs slightly between the files — only the celebrated streamed arm never consults the learned component); reproduced in `playground.ipynb` |
| 13 | Copy loop: P(repeat)=0.000 with zero occurrences → 0.918 after one; pins 0.92–0.99 | REVIEW §6h mechanism-critic probe (recorded) | ✅ sourced (probe stdout recorded in §6h; not re-run — needs the A100 rollout stack) |
| 14 | H4 never run; wrapper is a stub | `proto/living_eval.py:175` (`raise NotImplementedError`) | ✅ verified this session |
| 15 | Item-2 gate: no LLM advantage; CSVs partially recovered | `logs/gate_recovered/` — `gate_results.csv` intact (4 arms × 2 seeds, 2.59–3.10); `gate2_strong.csv` has the n=7 rows at budgets 10 & 50 (gpt2 2.80/2.61 vs scratch 2.88/2.81), truncated at other budgets | ✅ (partial recovery; nulls supported by surviving rows) |

### Deviations & disclosures (nothing here changes a conclusion; all are disclosed)

1. **Two runs of the disentangle ladder exist.** The working notes (items 11–12; the
   numbers are also recorded in REVIEW-2026-06-10 §1) quote the original stdout run
   (soft 0.557, hard 0.873, single 0.142, joint 0.152, compete 0.012,
   h192 0.280); the review's independent reproduction — the set committed as JSONs and
   used by the article and figures — gives 0.522 / 0.845 / 0.116 / 0.082 / 0.018 / 0.319.
   Same ordering, same conclusions; per-number differences up to ±0.07 are seed/protocol
   noise in this family (the review itself flagged sd ≈0.15 for the noisiest anchors).
   The article quotes the committed-JSON set.
2. **The §6c "pair" collapse hides high per-seed variance** (single pair per-seed
   0.407/0.013/0.407; slots_joint pair 0.000/0.582/0.105). The qualitative contrast is
   seed-robust (every seed: diag ≥0.83 vs pair ≤0.41 for `single`), and that contrast is
   all the article uses.
3. **The §6b table reports AUC over training; the committed JSONs persist final values +
   curves.** The article quotes the JSON-backed final accuracies, so every printed number
   is on-disk checkable. Patterns agree.
4. **The lmhead "0.78/0.76, 3 seeds" headline pooled 3 seeds × 2 loss-weightings** (found
   in the 2026-07-19 audit pass). The article reports the per-run range instead
   (0.61–0.83, six runs) with the pooling disclosed. One `bal` seed (0.611) sits below the
   audit's own "0.77–0.83" phrasing — the article's range is widened to cover it.
5. **`run_discriminate.py` prints a hard-coded interpretation key** ("gpt2≫shuffled ⇒
   semantics; glove>gpt2 ⇒ masking") after its table — it is a legend of what patterns
   *would* mean, not a verdict about the data above it (which show neither pattern).
   The recorded conclusions read the data correctly; noting this so nobody is confused
   by the raw log.
6. **Item-7 statistics at n=3** (review finding): held-out 0.229±0.154 is not
   statistically separable from chance/one-factor references; the solid claim is
   "held-out ≪ seen in every seed," which is what the article leans on.
7. **Not re-verified here:** the sessions 4–7 claims were re-audited in the 2026-07-19
   audit pass ("no fabrication found; unusual precision" for sessions 4–5,
   `logs/review_results_s49/audit_sessions4_5.json`) — this pass
   takes that audit as the verification layer for those items rather than re-running
   A100-scale work. The MC pipeline's label-fidelity issues (camera int-truncation etc.)
   are documented in REVIEW §2 and don't touch any article number.

### Live re-runs this session (2026-07-23)

Two of the cheapest decisive results were re-run from scratch on CPU (full logs in
`revalidation/`):

- **Item-3 confound control** (`rerun_control.log`): action token 0.700, state token
  1.000, front-cell token 1.000 at action-dependence 0.084 — **identical** to the
  committed repro (`research/logs/repro_control.log`).
- **Item-6 belief-state test** (`rerun_latent.log`, 3 seeds): POST 0.998±0.002,
  pre 0.235±0.028, obs-only 0.228±0.059, retained 0.998±0.002, use-correct 0.991±0.006,
  p < 0.0022 — **identical** to the committed repro (`research/logs/item6_repro.log`)
  on every headline number (one control-arm chance-level value differs in the third
  decimal: retained 0.231 vs 0.232).
