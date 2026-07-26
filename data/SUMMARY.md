# VLM committed results -- verified numbers

Mechanical extraction from `VLM\logs\*`. Every number below is copied as-is from the source JSON/CSV file named in its row. The only computed values are per-condition **mean** and **sample standard deviation across seeds** (ddof=1); nothing else is derived or inferred. Missing fields are marked `absent`.

Full machine-readable version: `verified_numbers.json` (same directory as this file).

## 1. `disent_results` (27 files)

Grouped by (mode, hidden). Per-seed `seen_joint` / `held_joint`, plus mean +/- sd across the 3 seeds.

| mode | hidden | seed | file | seen_joint | held_joint | cross1 | cross2 |
|---|---|---|---|---|---|---|---|
| hard_slots | 96 | 0 | hard_slots_s0_h96.json | 0.7980 | 0.8410 | 0.9880 | 0.9860 |
| hard_slots | 96 | 1 | hard_slots_s1_h96.json | 0.8280 | 0.8670 | 0.9940 | 0.9960 |
| hard_slots | 96 | 2 | hard_slots_s2_h96.json | 0.8720 | 0.8280 | 0.9920 | 0.9930 |
| single | 192 | 0 | single_s0_h192.json | 0.9540 | 0.2750 | 0.7820 | 0.6930 |
| single | 192 | 1 | single_s1_h192.json | 0.9610 | 0.3040 | 0.7180 | 0.7370 |
| single | 192 | 2 | single_s2_h192.json | 0.9910 | 0.3770 | 0.8330 | 0.7430 |
| single | 96 | 0 | single_s0_h96.json | 0.9630 | 0.1010 | 0.7220 | 0.6400 |
| single | 96 | 1 | single_s1_h96.json | 0.9220 | 0.1560 | 0.7130 | 0.6840 |
| single | 96 | 2 | single_s2_h96.json | 0.9570 | 0.0900 | 0.7310 | 0.6350 |
| single_factored | 96 | 0 | single_factored_s0_h96.json | 0.8720 | 0.0580 | 0.7040 | 0.6950 |
| single_factored | 96 | 1 | single_factored_s1_h96.json | 0.7970 | 0.0670 | 0.8480 | 0.8310 |
| single_factored | 96 | 2 | single_factored_s2_h96.json | 0.9150 | 0.0980 | 0.5660 | 0.7840 |
| slots_compete | 96 | 0 | slots_compete_s0_h96.json | 0.8620 | 0.0140 | 0.5650 | 0.5550 |
| slots_compete | 96 | 1 | slots_compete_s1_h96.json | 0.8590 | 0.0150 | 0.6140 | 0.5940 |
| slots_compete | 96 | 2 | slots_compete_s2_h96.json | 0.9570 | 0.0250 | 0.6280 | 0.5900 |
| slots_joint | 96 | 0 | slots_joint_s0_h96.json | 0.8620 | 0.1670 | 0.6460 | 0.7810 |
| slots_joint | 96 | 1 | slots_joint_s1_h96.json | 0.9380 | 0.0300 | 0.8060 | 0.6310 |
| slots_joint | 96 | 2 | slots_joint_s2_h96.json | 0.9490 | 0.0490 | 0.7140 | 0.6360 |
| slots_norouter | 96 | 0 | slots_norouter_s0_h96.json | 0.7160 | 0.5360 | 0.8310 | 0.7820 |
| slots_norouter | 96 | 1 | slots_norouter_s1_h96.json | 0.8120 | 0.4740 | 0.8700 | 0.9090 |
| slots_norouter | 96 | 2 | slots_norouter_s2_h96.json | 0.8290 | 0.4020 | 0.8170 | 0.7540 |
| soft_slots | 96 | 0 | soft_slots_s0_h96.json | 0.7800 | 0.4780 | 0.8610 | 0.8780 |
| soft_slots | 96 | 1 | soft_slots_s1_h96.json | 0.8360 | 0.4890 | 0.8090 | 0.8700 |
| soft_slots | 96 | 2 | soft_slots_s2_h96.json | 0.7780 | 0.5980 | 0.9010 | 0.8330 |
| split_readout | 96 | 0 | split_readout_s0_h96.json | 0.7710 | 0.0650 | 0.8820 | 0.8190 |
| split_readout | 96 | 1 | split_readout_s1_h96.json | 0.7810 | 0.0070 | 0.8650 | 0.9300 |
| split_readout | 96 | 2 | split_readout_s2_h96.json | 0.8720 | 0.1150 | 0.8310 | 0.9300 |

**Mean +/- sd across seeds, per (mode, hidden):**

| mode | hidden | n seeds | seen_joint mean | seen_joint sd | held_joint mean | held_joint sd |
|---|---|---|---|---|---|---|
| hard_slots | 96 | 3 | 0.8327 | 0.0372 | 0.8453 | 0.0199 |
| single | 192 | 3 | 0.9687 | 0.0197 | 0.3187 | 0.0526 |
| single | 96 | 3 | 0.9473 | 0.0221 | 0.1157 | 0.0354 |
| single_factored | 96 | 3 | 0.8613 | 0.0597 | 0.0743 | 0.0210 |
| slots_compete | 96 | 3 | 0.8927 | 0.0557 | 0.0180 | 0.0061 |
| slots_joint | 96 | 3 | 0.9163 | 0.0474 | 0.0820 | 0.0742 |
| slots_norouter | 96 | 3 | 0.7857 | 0.0609 | 0.4707 | 0.0671 |
| soft_slots | 96 | 3 | 0.7980 | 0.0329 | 0.5217 | 0.0663 |
| split_readout | 96 | 3 | 0.8080 | 0.0557 | 0.0623 | 0.0540 |

## 2. `langgrid_results` low-data cells (`*_low.json`, 30 files)

*Note:* the task description estimated ~36 low-data files; the directory actually contains exactly 30 `*_low.json` files across 10 distinct cells (3 seeds each). There is no `AUC` field anywhere in this schema. The closest analogues to a held-out use-outcome accuracy are `use_post` (post-cue use rate, final value) and `use_pre` (pre-cue baseline use rate); `belief_post`/`belief_pre` are a secondary belief-tracking accuracy. The top-level `use_pre`/`use_post` already equal the last entry of the `curve` array, so no extra computation was needed to get a 'final value' -- it is reported as given, and the curve length is noted separately.

| cell | seed | file | use_pre | use_post | belief_pre | belief_post | n_pre | n_post | curve_length |
|---|---|---|---|---|---|---|---|---|---|
| pt-anchor-fade | 0 | pt-anchor-fade_s0_low.json | 0.2393 | 0.9570 | 0.2907 | 0.8254 | 117 | 302 | 12 |
| pt-anchor-fade | 1 | pt-anchor-fade_s1_low.json | 0.2773 | 0.9917 | 0.2588 | 0.7164 | 119 | 360 | 12 |
| pt-anchor-fade | 2 | pt-anchor-fade_s2_low.json | 0.1765 | 0.9327 | 0.2637 | 0.7096 | 119 | 312 | 12 |
| pt-anchor-keep | 0 | pt-anchor-keep_s0_low.json | 0.2564 | 0.9801 | 0.3440 | 0.8814 | 117 | 302 | 12 |
| pt-anchor-keep | 1 | pt-anchor-keep_s1_low.json | 0.3277 | 0.9528 | 0.2325 | 0.6331 | 119 | 360 | 12 |
| pt-anchor-keep | 2 | pt-anchor-keep_s2_low.json | 0.1849 | 1.0000 | 0.2381 | 0.8217 | 119 | 312 | 12 |
| pt-anchor-none | 0 | pt-anchor-none_s0_low.json | 0.2393 | 0.9503 | 0.2987 | 0.6106 | 117 | 302 | 12 |
| pt-anchor-none | 1 | pt-anchor-none_s1_low.json | 0.2689 | 0.9667 | 0.2851 | 0.8595 | 119 | 360 | 12 |
| pt-anchor-none | 2 | pt-anchor-none_s2_low.json | 0.1765 | 0.9135 | 0.2344 | 0.5596 | 119 | 312 | 12 |
| pt-rand-fade | 0 | pt-rand-fade_s0_low.json | 0.2222 | 0.9470 | 0.2587 | 0.8067 | 117 | 302 | 12 |
| pt-rand-fade | 1 | pt-rand-fade_s1_low.json | 0.2857 | 0.8389 | 0.2412 | 0.7918 | 119 | 360 | 12 |
| pt-rand-fade | 2 | pt-rand-fade_s2_low.json | 0.1933 | 0.8750 | 0.2051 | 0.8385 | 119 | 312 | 12 |
| pt-rand-keep | 0 | pt-rand-keep_s0_low.json | 0.2393 | 0.9768 | 0.3173 | 0.8207 | 117 | 302 | 12 |
| pt-rand-keep | 1 | pt-rand-keep_s1_low.json | 0.2605 | 0.9722 | 0.2325 | 0.7736 | 119 | 360 | 12 |
| pt-rand-keep | 2 | pt-rand-keep_s2_low.json | 0.2101 | 0.9936 | 0.2418 | 0.9312 | 119 | 312 | 12 |
| pt-rand-none | 0 | pt-rand-none_s0_low.json | 0.2479 | 0.9536 | 0.2800 | 0.7628 | 117 | 302 | 12 |
| pt-rand-none | 1 | pt-rand-none_s1_low.json | 0.2605 | 0.4306 | 0.2237 | 0.9384 | 119 | 360 | 12 |
| pt-rand-none | 2 | pt-rand-none_s2_low.json | 0.1849 | 0.2981 | 0.2418 | 0.8438 | 119 | 312 | 12 |
| pt-shuf-fade | 0 | pt-shuf-fade_s0_low.json | 0.2051 | 0.9106 | 0.3387 | 0.7218 | 117 | 302 | 12 |
| pt-shuf-fade | 1 | pt-shuf-fade_s1_low.json | 0.2353 | 0.9861 | 0.2456 | 0.7467 | 119 | 360 | 12 |
| pt-shuf-fade | 2 | pt-shuf-fade_s2_low.json | 0.2017 | 0.8910 | 0.2637 | 0.8120 | 119 | 312 | 12 |
| pt-shuf-none | 0 | pt-shuf-none_s0_low.json | 0.2222 | 0.9338 | 0.3760 | 0.5154 | 117 | 302 | 12 |
| pt-shuf-none | 1 | pt-shuf-none_s1_low.json | 0.2269 | 0.8583 | 0.2632 | 0.6114 | 119 | 360 | 12 |
| pt-shuf-none | 2 | pt-shuf-none_s2_low.json | 0.2437 | 0.8718 | 0.1795 | 0.6099 | 119 | 312 | 12 |
| sc-anchor-fade | 0 | sc-anchor-fade_s0_low.json | 0.1795 | 0.2881 | 0.2560 | 0.6975 | 117 | 302 | 12 |
| sc-anchor-fade | 1 | sc-anchor-fade_s1_low.json | 0.2353 | 0.3056 | 0.1842 | 0.8144 | 119 | 360 | 12 |
| sc-anchor-fade | 2 | sc-anchor-fade_s2_low.json | 0.1261 | 0.2244 | 0.2125 | 0.6964 | 119 | 312 | 12 |
| sc-rand-none | 0 | sc-rand-none_s0_low.json | 0.1880 | 0.1887 | 0.3813 | 0.2456 | 117 | 302 | 12 |
| sc-rand-none | 1 | sc-rand-none_s1_low.json | 0.2101 | 0.2750 | 0.2588 | 0.2767 | 119 | 360 | 12 |
| sc-rand-none | 2 | sc-rand-none_s2_low.json | 0.1849 | 0.1859 | 0.2088 | 0.4475 | 119 | 312 | 12 |

**Mean across seeds (n=3 for every cell), `use_pre` / `use_post` / `belief_pre` / `belief_post`:**

| cell | use_pre mean | use_pre sd | use_post mean | use_post sd | belief_pre mean | belief_post mean |
|---|---|---|---|---|---|---|
| pt-anchor-fade | 0.2310 | 0.0509 | 0.9604 | 0.0296 | 0.2711 | 0.7505 |
| pt-anchor-keep | 0.2563 | 0.0714 | 0.9776 | 0.0237 | 0.2715 | 0.7788 |
| pt-anchor-none | 0.2282 | 0.0472 | 0.9435 | 0.0273 | 0.2727 | 0.6766 |
| pt-rand-fade | 0.2337 | 0.0473 | 0.8870 | 0.0551 | 0.2350 | 0.8124 |
| pt-rand-keep | 0.2366 | 0.0253 | 0.9809 | 0.0112 | 0.2638 | 0.8418 |
| pt-rand-none | 0.2311 | 0.0405 | 0.5608 | 0.3466 | 0.2485 | 0.8483 |
| pt-shuf-fade | 0.2140 | 0.0185 | 0.9292 | 0.0502 | 0.2827 | 0.7602 |
| pt-shuf-none | 0.2309 | 0.0113 | 0.8880 | 0.0402 | 0.2729 | 0.5789 |
| sc-anchor-fade | 0.1803 | 0.0546 | 0.2727 | 0.0427 | 0.2176 | 0.7361 |
| sc-rand-none | 0.1943 | 0.0137 | 0.2165 | 0.0506 | 0.2830 | 0.3232 |

## 3. `lang_compgrid3_lmhead_results` (45 files)

Cells are (sub, heldset) = {pt, sc} x {diag, pair}, as expected, plus two extra filename variants not mentioned in the task: `_bal` (present for pt-diag and sc-diag, 3 seeds each) and `_hi` (present only for `sc-diag_s0_hi.json`, a single file / n=1). `variant=base` denotes the plain filename with no `_bal`/`_hi` suffix.

| sub | heldset | variant | seed | file | seen_joint | held_joint |
|---|---|---|---|---|---|---|
| pt | diag | bal | 0 | pt-diag_s0_bal.json | 0.8000 | 0.7692 |
| pt | diag | bal | 1 | pt-diag_s1_bal.json | 0.8235 | 0.8000 |
| pt | diag | bal | 2 | pt-diag_s2_bal.json | 0.7500 | 0.6111 |
| pt | diag | base | 0 | pt-diag_s0.json | 0.5333 | 0.7692 |
| pt | diag | base | 1 | pt-diag_s1.json | 0.8235 | 0.8000 |
| pt | diag | base | 2 | pt-diag_s2.json | 0.9500 | 0.8333 |
| pt | pair | base | 0 | pt-pair_s0.json | 0.5333 | 0.3846 |
| pt | pair | base | 1 | pt-pair_s1.json | 0.5294 | 0.3000 |
| pt | pair | base | 2 | pt-pair_s2.json | 0.9000 | 0.5556 |
| sc | diag | bal | 0 | sc-diag_s0_bal.json | 0.0000 | 0.0000 |
| sc | diag | bal | 1 | sc-diag_s1_bal.json | 0.0000 | 0.0000 |
| sc | diag | bal | 2 | sc-diag_s2_bal.json | 0.0000 | 0.0000 |
| sc | diag | base | 0 | sc-diag_s0.json | 0.0000 | 0.0000 |
| sc | diag | base | 1 | sc-diag_s1.json | 0.0000 | 0.0000 |
| sc | diag | base | 2 | sc-diag_s2.json | 0.0000 | 0.0000 |
| sc | diag | hi | 0 | sc-diag_s0_hi.json | 0.4153 | 0.2713 |
| sc | pair | base | 0 | sc-pair_s0.json | 0.0000 | 0.0000 |
| sc | pair | base | 1 | sc-pair_s1.json | 0.0000 | 0.0000 |
| sc | pair | base | 2 | sc-pair_s2.json | 0.0000 | 0.0000 |

**Mean +/- sd across seeds:**

| sub | heldset | variant | n seeds | seen_joint mean | seen_joint sd | held_joint mean | held_joint sd |
|---|---|---|---|---|---|---|---|
| pt | diag | bal | 3 | 0.7912 | 0.0376 | 0.7268 | 0.1013 |
| pt | diag | base | 3 | 0.7690 | 0.2136 | 0.8009 | 0.0321 |
| pt | pair | base | 3 | 0.6542 | 0.2128 | 0.4134 | 0.1302 |
| sc | diag | bal | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| sc | diag | base | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| sc | diag | hi | 1 | 0.4153 | absent (n=1) | 0.2713 | absent (n=1) |
| sc | pair | base | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Notable: `sc-diag` (both `base` and `bal` variants, n=3 seeds each) and `sc-pair` (`base`, n=3) all report `held_joint = 0.0` for **every** seed -- exact zero, not near-zero. This looks worth a second look upstream (it is reported here exactly as found, not adjusted).

## 4. `latent_merge_stream_results`

*Note:* the task description said 13 files; the directory actually contains **26 files**. No `seed` field exists anywhere in this schema, so each file is one config/run (no per-seed grouping was possible or attempted); some filenames encode a seed-like suffix (`_s1`, `_s2`) but that is a filename convention, not a JSON field, and is reported only as the `file` column below, not fabricated into a `seed` field.

| file | sub | frame_mode | ground | rep_penalty | feed_action | prior.median | prior.iqm | prior.coverage_entropy | prior.action_entropy | single.median | random.median | forager.median | forager.reached_max | carry_inert.mean_kl_stream_vs_single | carry_inert.argmax_disagree_frac | sensibility.lava_avoid_gap | sensibility.eat_gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pt.json | pt | soft | absent | absent | absent | 20.0000 | 20.0000 | 0.0570 | 0.7490 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.9689 | 0.9560 | 0.0920 | 0.3980 |
| pt_noaf.json | pt | soft | absent | absent | absent | 20.0000 | 20.0000 | 0.4760 | 0.7580 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.9689 | 0.9560 | 0.0920 | 0.3980 |
| pt_noaf_rep3.0.json | pt | soft | absent | absent | absent | 20.0000 | 20.0000 | 1.0930 | 1.1990 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.9689 | 0.9560 | 0.0920 | 0.3980 |
| pt_pred.json | pt | soft | predictive | 0.0000 | True | 20.0000 | 20.0000 | 0.1080 | 0.0770 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 2.4105 | 0.9220 | -0.4980 | -0.1090 |
| pt_pred_noaf_rep1.0.json | pt | soft | predictive | 1.0000 | False | 20.0000 | 20.2900 | 0.5130 | 1.1620 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 2.4105 | 0.9220 | -0.4980 | -0.1090 |
| pt_s1.json | pt | soft | absent | absent | absent | 20.0000 | 20.0000 | 0.0850 | 0.7050 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 3.3106 | 0.9260 | -0.0600 | 0.5790 |
| pt_s2.json | pt | soft | absent | absent | absent | 20.0000 | 20.0000 | 0.0610 | 0.1680 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.2033 | 0.2930 | -0.0060 | -0.0460 |
| pt_text.json | pt | text | absent | absent | absent | 20.0000 | 20.0000 | 0.0180 | 0.0340 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.9689 | 0.9560 | 0.0920 | 0.3980 |
| pt_text_noaf.json | pt | text | absent | absent | absent | 25.0000 | 25.2200 | 0.5110 | 0.8390 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.9689 | 0.9560 | 0.0920 | 0.3980 |
| pt_text_noaf_rep1.0.json | pt | text | absent | absent | absent | 30.0000 | 29.4700 | 1.0380 | 1.2320 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.9689 | 0.9560 | 0.0920 | 0.3980 |
| pt_text_noaf_rep3.0.json | pt | text | absent | absent | absent | 27.5000 | 27.5800 | 1.2610 | 1.3480 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.9689 | 0.9560 | 0.0920 | 0.3980 |
| pt_text_noaf_rep6.0.json | pt | text | absent | absent | absent | 25.0000 | 25.0300 | 1.1660 | 1.3720 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.9689 | 0.9560 | 0.0920 | 0.3980 |
| pt_text_pred_noaf_rep1.0.json | pt | text | predictive | 1.0000 | False | 30.0000 | 29.4700 | 1.0380 | 1.2320 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 2.4105 | 0.9220 | -0.4980 | -0.1090 |
| pt_text_s1.json | pt | text | absent | absent | absent | 20.0000 | 20.0000 | 0.0180 | 0.0340 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 3.3106 | 0.9260 | -0.0600 | 0.5790 |
| pt_text_s2.json | pt | text | absent | absent | absent | 20.0000 | 20.0000 | 0.0180 | 0.0340 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 1.2033 | 0.2930 | -0.0060 | -0.0460 |
| sc.json | sc | soft | absent | absent | absent | 20.0000 | 20.1600 | 0.3410 | 0.9750 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0498 | 0.0310 | -0.0030 | 0.0030 |
| sc_noaf.json | sc | soft | absent | absent | absent | 20.0000 | 20.1200 | 0.3050 | 0.9840 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0498 | 0.0310 | -0.0030 | 0.0030 |
| sc_noaf_rep3.0.json | sc | soft | absent | absent | absent | 20.0000 | 22.3100 | 1.1010 | 1.3640 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0498 | 0.0310 | -0.0030 | 0.0030 |
| sc_pred_noaf_rep1.0.json | sc | soft | predictive | 1.0000 | False | 20.0000 | 21.6500 | 0.8420 | 1.2850 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.1178 | 0.1000 | -0.0180 | 0.0270 |
| sc_s1.json | sc | soft | absent | absent | absent | 20.0000 | 20.0500 | 0.6490 | 1.1360 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0183 | 0.3660 | -0.0020 | -0.0130 |
| sc_s2.json | sc | soft | absent | absent | absent | 20.0000 | 20.0000 | 0.3480 | 0.5650 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0151 | 0.0000 | 0.0010 | -0.0050 |
| sc_text.json | sc | text | absent | absent | absent | 20.0000 | 21.3700 | 1.1240 | 1.2880 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0498 | 0.0310 | -0.0030 | 0.0030 |
| sc_text_noaf.json | sc | text | absent | absent | absent | 20.0000 | 21.2100 | 1.1480 | 1.2920 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0498 | 0.0310 | -0.0030 | 0.0030 |
| sc_text_noaf_rep3.0.json | sc | text | absent | absent | absent | 20.0000 | 22.0700 | 1.1660 | 1.3790 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0498 | 0.0310 | -0.0030 | 0.0030 |
| sc_text_s1.json | sc | text | absent | absent | absent | 20.0000 | 20.0700 | 1.2960 | 1.1890 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0183 | 0.3660 | -0.0020 | -0.0130 |
| sc_text_s2.json | sc | text | absent | absent | absent | 20.0000 | 20.5400 | 0.8760 | 1.2380 | 20.0000 | 20.0000 | 65.0000 | 0.7950 | 0.0151 | 0.0000 | 0.0010 | -0.0050 |

## 5. `compgrid3_results` (45 files)

Grouped by (mode, heldset-as-found-in-file, filename steps-variant). There is no `steps` field in any of these JSON files -- steps is only encoded in the filename (`_st8000` suffix vs. none, assumed to mean the 4000-step default per the task's framing, but that default is **not itself written anywhere in the files**, so `filename_steps_variant=default` should be read as 'no `_st8000` suffix', not as a verified '4000' value). Likewise, `heldset` is only present as a JSON key on files whose name carries a `_pair` or `_st8000` suffix; plain-named files have **no** `heldset` key at all (`heldset_field_in_file = absent`) -- this is not assumed to be `diag` even though that is the likely lab convention.

| mode | heldset (in file) | filename steps variant | seed | file | seen_joint | held_joint | seen_first f1/f2/f3 | held_first f1/f2/f3 |
|---|---|---|---|---|---|---|---|---|
| hard_slots | absent | default | 0 | hard_slots_s0_h96.json | 0.5000 | 0.5580 | 0.7340/0.7979/0.8085 | 0.7326/0.8488/0.8023 |
| hard_slots | absent | default | 1 | hard_slots_s1_h96.json | 0.5000 | 0.6710 | 0.8152/0.8478/0.7174 | 0.8734/0.8228/0.8608 |
| hard_slots | absent | default | 2 | hard_slots_s2_h96.json | 0.5830 | 0.6860 | 0.8214/0.8571/0.7857 | 0.8488/0.8837/0.8837 |
| hard_slots | diag | st8000 | 0 | hard_slots_s0_h96_st8000.json | 0.3510 | 0.4880 | 0.7340/0.7447/0.7660 | 0.7442/0.8140/0.7907 |
| hard_slots | diag | st8000 | 1 | hard_slots_s1_h96_st8000.json | 0.5110 | 0.4680 | 0.7717/0.7609/0.8261 | 0.7595/0.7468/0.7975 |
| hard_slots | diag | st8000 | 2 | hard_slots_s2_h96_st8000.json | 0.3810 | 0.4190 | 0.6905/0.7262/0.6786 | 0.7326/0.6977/0.7674 |
| hard_slots | pair | default | 0 | hard_slots_s0_h96_pair.json | 0.5000 | 0.4880 | 0.8298/0.6596/0.7766 | 0.8256/0.7093/0.8372 |
| hard_slots | pair | default | 1 | hard_slots_s1_h96_pair.json | 0.5870 | 0.5700 | 0.7935/0.8152/0.8261 | 0.8734/0.8861/0.7215 |
| hard_slots | pair | default | 2 | hard_slots_s2_h96_pair.json | 0.5600 | 0.6400 | 0.7738/0.8095/0.8095 | 0.8721/0.8953/0.8140 |
| hard_slots | pair | st8000 | 0 | hard_slots_s0_h96_pair_st8000.json | 0.3400 | 0.4880 | 0.7447/0.5851/0.7766 | 0.7907/0.6860/0.8605 |
| hard_slots | pair | st8000 | 1 | hard_slots_s1_h96_pair_st8000.json | 0.4780 | 0.4680 | 0.7609/0.7609/0.7935 | 0.8354/0.7848/0.7215 |
| hard_slots | pair | st8000 | 2 | hard_slots_s2_h96_pair_st8000.json | 0.4520 | 0.4420 | 0.8333/0.6548/0.7738 | 0.7093/0.8256/0.7093 |
| single | absent | default | 0 | single_s0_h96.json | 0.9680 | 0.8260 | 0.9787/1.0000/0.9894 | 0.9302/0.9535/0.9419 |
| single | absent | default | 1 | single_s1_h96.json | 0.9350 | 0.8730 | 0.9783/0.9891/0.9565 | 0.9241/0.9620/0.9873 |
| single | absent | default | 2 | single_s2_h96.json | 0.9640 | 0.9650 | 0.9881/0.9881/0.9881 | 0.9767/0.9884/1.0000 |
| single | pair | default | 0 | single_s0_h96_pair.json | 0.9570 | 0.4070 | 0.9681/0.9894/1.0000 | 0.8023/0.5814/0.9767 |
| single | pair | default | 1 | single_s1_h96_pair.json | 0.9780 | 0.0130 | 0.9891/1.0000/0.9891 | 0.3165/0.5316/0.9494 |
| single | pair | default | 2 | single_s2_h96_pair.json | 0.9400 | 0.4070 | 0.9881/0.9762/0.9643 | 0.5698/0.8488/0.9651 |
| single_factored | absent | default | 0 | single_factored_s0_h96.json | 0.7230 | 0.7440 | 0.8723/0.7979/0.9043 | 0.8837/0.8953/0.8837 |
| single_factored | absent | default | 1 | single_factored_s1_h96.json | 0.7070 | 0.5320 | 0.8043/0.8370/0.9022 | 0.7215/0.7595/0.7848 |
| single_factored | absent | default | 2 | single_factored_s2_h96.json | 0.7500 | 0.7090 | 0.9048/0.8929/0.8214 | 0.8953/0.7791/0.8488 |
| single_factored | diag | st8000 | 0 | single_factored_s0_h96_st8000.json | 0.7020 | 0.6740 | 0.8936/0.7979/0.9149 | 0.8372/0.8372/0.8953 |
| single_factored | diag | st8000 | 1 | single_factored_s1_h96_st8000.json | 0.5760 | 0.4680 | 0.7935/0.7500/0.7935 | 0.8101/0.6709/0.7848 |
| single_factored | diag | st8000 | 2 | single_factored_s2_h96_st8000.json | 0.6190 | 0.5580 | 0.8333/0.7976/0.8095 | 0.7907/0.7674/0.7442 |
| single_factored | pair | default | 0 | single_factored_s0_h96_pair.json | 0.5960 | 0.0700 | 0.8617/0.7553/0.8191 | 0.1512/0.5116/0.5698 |
| single_factored | pair | default | 1 | single_factored_s1_h96_pair.json | 0.7070 | 0.4050 | 0.8370/0.8370/0.8696 | 0.6329/0.7342/0.9494 |
| single_factored | pair | default | 2 | single_factored_s2_h96_pair.json | 0.7260 | 0.6860 | 0.9524/0.8095/0.8214 | 0.8372/0.8372/0.8605 |
| single_factored | pair | st8000 | 0 | single_factored_s0_h96_pair_st8000.json | 0.5210 | 0.0470 | 0.7660/0.7128/0.7979 | 0.2791/0.2558/0.5581 |
| single_factored | pair | st8000 | 1 | single_factored_s1_h96_pair_st8000.json | 0.6200 | 0.3040 | 0.7826/0.7174/0.8696 | 0.6076/0.5949/0.8481 |
| single_factored | pair | st8000 | 2 | single_factored_s2_h96_pair_st8000.json | 0.6550 | 0.5000 | 0.7500/0.7976/0.8690 | 0.6977/0.7907/0.8023 |
| slots_joint | absent | default | 0 | slots_joint_s0_h96.json | 0.9570 | 0.9530 | 1.0000/0.9787/0.9681 | 1.0000/0.9651/0.9884 |
| slots_joint | absent | default | 1 | slots_joint_s1_h96.json | 0.9130 | 0.9240 | 0.9891/0.9457/0.9783 | 0.9873/0.9873/0.9494 |
| slots_joint | absent | default | 2 | slots_joint_s2_h96.json | 0.9050 | 0.9770 | 0.9643/0.9524/0.9881 | 1.0000/0.9884/0.9884 |
| slots_joint | pair | default | 0 | slots_joint_s0_h96_pair.json | 0.9360 | 0.0000 | 0.9894/1.0000/0.9468 | 0.7093/0.2093/0.9651 |
| slots_joint | pair | default | 1 | slots_joint_s1_h96_pair.json | 0.9240 | 0.5820 | 0.9674/0.9783/0.9783 | 0.6329/0.9494/1.0000 |
| slots_joint | pair | default | 2 | slots_joint_s2_h96_pair.json | 0.9640 | 0.1050 | 0.9881/0.9762/1.0000 | 0.7442/0.3256/1.0000 |
| soft_slots | absent | default | 0 | soft_slots_s0_h96.json | 0.5000 | 0.6050 | 0.7872/0.7979/0.8085 | 0.8488/0.7907/0.7674 |
| soft_slots | absent | default | 1 | soft_slots_s1_h96.json | 0.5330 | 0.5060 | 0.6848/0.8370/0.8152 | 0.6835/0.8481/0.8228 |
| soft_slots | absent | default | 2 | soft_slots_s2_h96.json | 0.5240 | 0.7440 | 0.8214/0.8690/0.7381 | 0.9070/0.8605/0.8721 |
| soft_slots | diag | st8000 | 0 | soft_slots_s0_h96_st8000.json | 0.4890 | 0.6630 | 0.6915/0.8936/0.7340 | 0.8837/0.8605/0.7907 |
| soft_slots | diag | st8000 | 1 | soft_slots_s1_h96_st8000.json | 0.4020 | 0.4560 | 0.7174/0.7283/0.6957 | 0.7215/0.6962/0.8228 |
| soft_slots | diag | st8000 | 2 | soft_slots_s2_h96_st8000.json | 0.4290 | 0.5930 | 0.7738/0.7738/0.7738 | 0.8023/0.7558/0.9302 |
| soft_slots | pair | st8000 | 0 | soft_slots_s0_h96_pair_st8000.json | 0.5000 | 0.3370 | 0.7553/0.7979/0.7234 | 0.7674/0.5116/0.7093 |
| soft_slots | pair | st8000 | 1 | soft_slots_s1_h96_pair_st8000.json | 0.4670 | 0.4680 | 0.7174/0.7826/0.7500 | 0.6203/0.8987/0.7089 |
| soft_slots | pair | st8000 | 2 | soft_slots_s2_h96_pair_st8000.json | 0.4880 | 0.3490 | 0.7738/0.7262/0.8333 | 0.6395/0.7442/0.7209 |

**Mean +/- sd across seeds:**

| mode | heldset (in file) | filename steps variant | n seeds | seen_joint mean | seen_joint sd | held_joint mean | held_joint sd |
|---|---|---|---|---|---|---|---|
| hard_slots | absent | default | 3 | 0.5277 | 0.0479 | 0.6383 | 0.0700 |
| hard_slots | diag | st8000 | 3 | 0.4143 | 0.0850 | 0.4583 | 0.0355 |
| hard_slots | pair | default | 3 | 0.5490 | 0.0445 | 0.5660 | 0.0761 |
| hard_slots | pair | st8000 | 3 | 0.4233 | 0.0733 | 0.4660 | 0.0231 |
| single | absent | default | 3 | 0.9557 | 0.0180 | 0.8880 | 0.0707 |
| single | pair | default | 3 | 0.9583 | 0.0190 | 0.2757 | 0.2275 |
| single_factored | absent | default | 3 | 0.7267 | 0.0217 | 0.6617 | 0.1137 |
| single_factored | diag | st8000 | 3 | 0.6323 | 0.0640 | 0.5667 | 0.1033 |
| single_factored | pair | default | 3 | 0.6763 | 0.0702 | 0.3870 | 0.3084 |
| single_factored | pair | st8000 | 3 | 0.5987 | 0.0695 | 0.2837 | 0.2272 |
| slots_joint | absent | default | 3 | 0.9250 | 0.0280 | 0.9513 | 0.0265 |
| slots_joint | pair | default | 3 | 0.9413 | 0.0205 | 0.2290 | 0.3102 |
| soft_slots | absent | default | 3 | 0.5190 | 0.0171 | 0.6183 | 0.1196 |
| soft_slots | diag | st8000 | 3 | 0.4400 | 0.0445 | 0.5707 | 0.1053 |
| soft_slots | pair | st8000 | 3 | 0.4850 | 0.0167 | 0.3847 | 0.0724 |

Coverage note: `single` and `slots_joint` modes have no `_st8000` files at all in this directory (only `default`/`pair` at default steps); `soft_slots` has no plain `_pair`-without-`st8000` file (only default/no-suffix, `pair_st8000`, and `st8000`-diag). These are gaps in the directory as committed, not omissions in this extraction.

## 6. `gate_recovered`

Files present: gate2_cells.tgz, gate2_results.csv, gate2_strong.csv, gate_results.csv

### `gate_results.csv` -- clearly-labeled per-(arm, seed) summary (no budget column; 2 seeds x 4 arms)

| arm | seed | file | crafter_score |
|---|---|---|---|
| scratch | 0 | gate_results.csv | 3.0322 |
| scratch | 1 | gate_results.csv | 2.6556 |
| gpt2 | 0 | gate_results.csv | 2.7484 |
| gpt2 | 1 | gate_results.csv | 2.6711 |
| matched_stats | 0 | gate_results.csv | 3.0990 |
| matched_stats | 1 | gate_results.csv | 2.7332 |
| scramble | 0 | gate_results.csv | 2.5862 |
| scramble | 1 | gate_results.csv | 2.7775 |

**Per-arm mean +/- sd of `crafter_score` across the 2 seeds:**

| arm | n seeds | crafter_score mean | crafter_score sd |
|---|---|---|---|
| gpt2 | 2 | 2.7098 | 0.0547 |
| matched_stats | 2 | 2.9161 | 0.2587 |
| scramble | 2 | 2.6819 | 0.1353 |
| scratch | 2 | 2.8439 | 0.2663 |

### `gate2_results.csv` -- arm x budget x seed grid, **INCOMPLETE / truncated as committed**

Only 18 data rows total. Full coverage (4 arms x 2 seeds) only for budget=10 and budget=25; budget=50 has only `scratch` seeds 0-1 (2 of 8 expected rows); no rows at all for budget=100 or budget=200 in this file. Reported as-is; missing cells are marked absent, not filled in.

**Mean +/- sd of `crafter_score` per (arm, budget), using whatever seeds are actually present:**

| arm | budget | n seeds present | seeds | crafter_score mean | crafter_score sd |
|---|---|---|---|---|---|
| gpt2 | 10 | 2 | [0, 1] | 2.2138 | 0.3419 |
| gpt2 | 25 | 2 | [0, 1] | 2.3997 | 0.2584 |
| matched_stats | 10 | 2 | [0, 1] | 2.1281 | 0.2939 |
| matched_stats | 25 | 2 | [0, 1] | 2.4971 | 0.0198 |
| scramble | 10 | 2 | [0, 1] | 2.2919 | 0.1260 |
| scramble | 25 | 2 | [0, 1] | 2.4730 | 0.2203 |
| scratch | 10 | 2 | [0, 1] | 2.2074 | 0.2468 |
| scratch | 25 | 2 | [0, 1] | 2.6864 | 0.3088 |
| scratch | 50 | 2 | [0, 1] | 2.5200 | 0.6262 |

### `gate2_strong.csv` -- arm x budget x seed grid, larger seed pool but **also truncated mid-write**

64 data rows. budget=10 and budget=50 have up to 7 seeds (0-6) for most arms; budget=25 and budget=100 only have seeds 0-1; budget=200 has a single row (`scratch`, seed 0) and the file ends immediately after it -- consistent with the recovery having cut off mid-write partway through the seed-2..6 sweep at budget=50 (matched_stats stops at seed 2, scramble never gets seeds 2-6 at budget=50 at all).

**Mean +/- sd of `crafter_score` per (arm, budget), using whatever seeds are actually present:**

| arm | budget | n seeds present | seeds | crafter_score mean | crafter_score sd |
|---|---|---|---|---|---|
| gpt2 | 10 | 7 | [0, 1, 2, 3, 4, 5, 6] | 2.7986 | 0.4514 |
| gpt2 | 25 | 2 | [0, 1] | 3.2097 | 0.0700 |
| gpt2 | 50 | 7 | [0, 1, 2, 3, 4, 5, 6] | 2.6109 | 0.3864 |
| gpt2 | 100 | 2 | [0, 1] | 3.0512 | 0.1071 |
| matched_stats | 10 | 7 | [0, 1, 2, 3, 4, 5, 6] | 2.7455 | 0.5063 |
| matched_stats | 25 | 2 | [0, 1] | 2.7085 | 0.4863 |
| matched_stats | 50 | 3 | [0, 1, 2] | 2.8489 | 0.4156 |
| matched_stats | 100 | 2 | [0, 1] | 2.8418 | 0.7131 |
| scramble | 10 | 7 | [0, 1, 2, 3, 4, 5, 6] | 2.7926 | 0.2828 |
| scramble | 25 | 2 | [0, 1] | 2.8578 | 0.5597 |
| scramble | 50 | 2 | [0, 1] | 2.3893 | 0.6921 |
| scramble | 100 | 2 | [0, 1] | 2.6774 | 0.0620 |
| scratch | 10 | 7 | [0, 1, 2, 3, 4, 5, 6] | 2.8751 | 0.3283 |
| scratch | 25 | 2 | [0, 1] | 3.0427 | 0.1412 |
| scratch | 50 | 7 | [0, 1, 2, 3, 4, 5, 6] | 2.8137 | 0.6323 |
| scratch | 100 | 2 | [0, 1] | 2.5804 | 0.1609 |
| scratch | 200 | 1 | [0] | 2.8371 | absent (n=1) |

### `gate2_cells.tgz`

Contains 66 CSV files, one per (arm, budget, seed) cell, named `gate2/{arm}_b{budget}_s{seed}.csv`. Arms: gpt2, matched_stats, scramble, scratch. Budgets: [10, 25, 50, 100, 200]. Seeds: [0, 1, 2, 3, 4, 5, 6].

**These are not evaluation/outcome summaries.** Each CSV's schema is `iter,loss,lr` -- a per-training-iteration loss/learning-rate curve (sample, `gate2/scratch_b10_s0.csv`, has 62 data rows, first 3: ['1,2.91948,6e-07', '100,1.3284,3.0299999999999998e-05', '200,0.51509,6.0299999999999995e-05']). There is no `crafter_score` or any outcome metric inside these per-cell files, so per the task instructions ("otherwise just describe the files") no summary numbers were extracted from the tarball -- only this file inventory/schema description.
