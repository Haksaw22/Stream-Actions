# Stage-2 plan & pre-registration — closed-loop "living" agent + the unblock paths

Drafted 2026-06-27. Pre-registration (write before running, per the project's own anti-confound
discipline). Grounded in a research pass plus an adversarial design review; the review's
corrections are baked in. The harness is `proto/living_eval.py` (env-agnostic; self-test passes).

---

## 0. The honest reframe (read first)

The vision is an LLM-style generalist that *lives* in Minecraft with no objective, shaped by
interaction. Stage-2 does **not** prove that, and the draft that claimed "open-ended / no-objective /
emergent living" was over-stated. The adversarial review made three corrections we adopt:

1. **"No objective" is not claimable from a BC clone of goal-driven humans.** The agent imitates VPT
   contractors (paid to pursue goals); the toy clones a scripted *forager*. The death term was
   *moved into the demonstrator*, not eliminated. So "survives with no eval-time reward" is
   true-by-construction — a **sanity check, not evidence of open-endedness**.
2. **The real question is H4: is "LLM-derived" load-bearing for closed-loop living?** Everything
   else (a competent BC policy out-survives random; survival is context-driven not action-mix) is
   near-trivial. The project's own §6f says the pretrained advantage is regime-specific (helps with
   the LM-head readout + low data; underfits with a fresh readout) — so **H4 may well be NULL in the
   closed-loop fresh-readout regime, and a NULL is a valid, publishable finding.**
3. **"Shaped by interaction" is Stage-3, not Stage-2** — it needs a chat/goal action channel that
   the VPT button space structurally lacks (§6 intent audit). Don't claim it from passive survival.

So Stage-2's defensible center of gravity is **H4**, run on a **discriminating** env (Craftax),
with H1–H3 as controls/sanity — not a "living agent" headline.

---

## 1. Hypotheses (primary = H4; pre-committed)

- **H4 (PRIMARY).** On an identical closed-loop survival objective, with identical BC data and an
  identical readout path: `survival(LLM-init prior) > survival(scratch-matched-capacity)` AND
  `> survival(scrambled-weights, matched-norm)`, permutation/log-rank p<0.01. **Pre-commit: H4-NULL
  ("LLM init is not load-bearing for closed-loop living; survival is a property of competent BC") is
  a real finding we will report as such.** Test BOTH readout regimes (LM-head and fresh-head) — §6f
  showed the result flips between them; testing both avoids cherry-picking.
- **H2 (control, informative).** prior > marginal (context-free action-frequency) → survival is
  context-driven, not just the action mix.
- **H3 (non-degeneracy gate).** The prior is not a camper: a JOINT test — `survival ≥ demonstrator`
  with `coverage/trajectory-diversity << demonstrator` = a **FAIL**. A deliberate `CamperPolicy` is
  included and the gate must reject it (it does on the toy: cov-ent 0.0 < floor).
- **H1 (sanity only).** prior > random. Near-guaranteed; demoted from a headline to a smoke test.

## 2. Pre-registration (lock before running)

- **Primary metric:** survival under **right-censoring** at `max_steps` (Kaplan–Meier curve +
  log-rank test), not bare median/IQM (a permutation test mishandles the cap). Report %reached-max
  separately. Raise `max_steps` until the demonstrator does *not* saturate, so survival is genuinely
  falsifiable.
- **Power:** ≥5 seeds/arm (the project audit found n=2–3 → MDE ≈0.9; survival sd is large). Pilot the
  sd, compute seeds for the target MDE, lock seed + rollout counts in advance.
- **H4 controls pinned + integrity-asserted:** scratch-matched (same capacity, random init, same
  data); scrambled (LLM weights permuted within-layer to matched norm/spectrum, then trained
  identically — assert weights actually changed); matched-stats/FPT (existing). Re-seed control
  policies **per episode** (done — `living_eval.rollout` seeds each policy per episode).
- **Non-degeneracy is joint, not a floor:** calibrate thresholds from the demonstrator + camper
  distributions; report coverage entropy, unique-tiles/step, action n-gram entropy, time-on-viable —
  jointly with survival.
- **Env ladder with go/no-go gates:** (i) **toy** = harness/logic check only (done — no thesis
  claim); (ii) **Craftax** = the discriminating test (multi-resource survival, partial-obs, runs on
  the A100, no docker) — H2/H3/H4 must hold here before MC is attempted; (iii) **live MC** = only if
  unblocked, with MC-specific viability + camper definitions written BEFORE seeing any MC rollout.
- **NOT-claims (frozen):** (1) no "open-ended / no-objective / agency / wants to live" — the
  objective is in the demonstrator; (2) no "emergent survival" from H1-vs-random (strawman bar);
  (3) no "LLM helps living" unless H4 is positive with clean scratch+scrambled controls at power —
  else claim the null; (4) no "shaped by interaction" from passive survival; (5) don't generalize a
  toy/Craftax PASS to Minecraft beyond what the ladder gate licenses.

## 3. The experiment (what runs)

`proto/living_eval.py` is the env-agnostic harness: `Env` protocol (`reset/step→obs,done,info` with
`alive/cell/viable`), `Policy` protocol (`reset/act`), `rollout`, `falsification_report`
(H1–H4 + bootstrap IQM CI + permutation null), control policies (Random/Marginal/Camper). Swap the
**env binding** and the **policy** to move up the ladder:

- **Toy (done):** `LivingGridEnv` + `ObsForagerPolicy`/controls → reproduces the pilot (prior 137
  vs 20; camper rejected by H3). Validates the harness only.
- **Craftax (next):** implement `craftax_env_binding` (§B below) + use the MC substrate as the prior
  policy (BC-trained on Craftax demos, LLM-init vs scratch vs scrambled for H4). This is the real
  test.
- **Live MC (if unblocked):** implement `minerl_env_binding` (§A) + the trained MC substrate;
  `vpt_actions.indices_to_minerl_action` maps the agent's factored output to the env.

---

## 4. How we unblock the two blockers

### Blocker 1 — a live/embodied closed-loop env (was "needs Docker/sudo"). It does NOT.

Priority order (all verified against current sources in the research workflow):

**(Recommended, NOW) Craftax — GPU-native, pure-Python, zero admin.** `pip install craftax` (JAX);
the whole env+policy runs on the A100, no docker, no sudo. Multi-resource survival (health/food/
drink/energy), partial-obs, thin discrete primitives, and a symbolic state exposing factors
(biome/inventory) for the composition split. This **dissolves blocker 1 for the living + composition
science** and is a *harder, more discriminating* test than the toy. Fidelity caveat: it's a
Minecraft-*like* env, not literal MC (no rich vision / 20 Hz keyboard-mouse) — literal MC is the
later port, not the near-term venue.

**(Real MC, no admin, if the box already has X libs) MineRL 1.0 + Xvfb software-GL.** The *only*
genuinely no-sudo path to real Minecraft. **First run this check on the box:**
`which Xvfb xvfb-run; ldconfig -p | grep -iE 'libGL\.so|libOSMesa'`. If present (common on GCP DL
images), it's zero-admin: `conda create -n mc python=3.10 && conda install -c conda-forge openjdk=8
&& pip install git+https://github.com/minerllabs/minerl`, then `xvfb-run -a python rollout.py`.
CPU software render is ~2–3× slower but works with no GPU/root. If Xvfb is absent, there's a fiddly
conda-userspace-Xvfb workaround (weakest link). MineStudio (CraftJarvis 2024) is the same stack with
a cleaner API + Ray-parallel rollouts — preferred if going this route.

**(Cleanest robust, one-time admin) Owner grants docker.** If headless-GL friction bites, the box's
admin runs once: `sudo usermod -aG docker <user>` (then the account re-logs in). One command,
unlocks the official MineRL/MineStudio GPU images. This is the only step that needs the box admin — and
it's optional given Craftax + the Xvfb path.

→ **Action:** the Craftax path runs next (no admin needed). In parallel, for literal MC
sooner: (a) the `which Xvfb` check + native MineRL attempt, or (b) the
box admin's one-time `usermod -aG docker`.

### Blocker 2 — a factor-labelled compositional split for MC. Solvable PURELY OFFLINE.

Verified from the VPT loader + MineStudio source: the contractor `.jsonl` (one line/tick) has
`inventory[{type,quantity}]`, `hotbar`, `isGuiOpen/isGuiInventory`, pos/yaw/pitch, stats — and our
`minecraft/ingest.py` already parses held-item (hotbar+inventory) and GUI-state. **Biome is NOT in
contractor data** (only the live MineDojo obs), so don't use biome offline. MineStudio additionally
ships an **offline event index** (`mine_block:*`, `craft_item:*`, `use_item:*`…) built from
inventory/stat deltas — usable to define factors and held-out combinations.

→ **Smallest buildable split (offline, no env):** factors = **held-item × GUI-state** (or
**held-item × event-type**). Hold out a `diag` set (every marginal + every pair seen → pairwise
scaffold) and a `pair`/adversarial set (one combination's coverage broken), mirroring the toy's
diag/pair. **Must assert marginal coverage per-cell on the actual slice** (contractor frequencies
are imbalanced — don't assume coverage). This is the MC-scale composition + word-semantics control
(§6c/§6f at scale), runnable on offline data the box already has.

---

## 5. Sequenced next actions

1. **Now (no admin):** implement `craftax_env_binding`; collect Craftax demos; BC-train the MC
   substrate (LLM-init / scratch / scrambled) for H4; run the pre-registered falsification. Gate:
   H2/H3/H4 must hold before MC.
2. **Now (no admin):** build the offline held-item×GUI compositional split; run the MC-substrate
   composition + word-semantics controls (single-GRU vs slotted; LM-head vs fresh readout).
3. **Admin (optional, for literal MC):** the `which Xvfb` check → native MineRL; or
   the box admin's one-time `usermod -aG docker <user>`.
4. **Stage-3 (later):** the chat/goal action channel → "shaped by interaction" steerability test
   (the one place an LLM is irreplaceable). Out of scope for Stage-2.

## 6. What a Stage-2 PASS would (and wouldn't) mean

PASS (H4 positive, controls clean, on Craftax): *"an LLM-initialised behaviour substrate is
load-bearing — not just any competent BC — for staying viable in closed-loop survival, and the
benefit is structural (beats scratch + scrambled at matched capacity)."* That is a real step toward
the vision. It still would **not** show open-endedness, no-objective behaviour, or interaction-
shaping — those are later stages with their own pre-registrations. A NULL is equally informative and
will be reported as "survival is generic to competent BC; LLM init is not load-bearing here,"
consistent with the project's track record of accepting nulls.
