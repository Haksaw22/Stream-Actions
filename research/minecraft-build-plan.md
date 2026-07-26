# Staged Minecraft / VPT Build Plan

LLM-as-dynamical-prior streaming **behaviour** (raw keyboard+mouse), built on Minecraft/VPT.
Verified against live sources on **2026-06-07**. Every staleness-prone fact is marked
**[VERIFIED 2026-06-07]** or flagged as a **RISK** with a fallback. Anything not re-checked
this pass is marked **[UNVERIFIED]**.

---

## 1. Recommended stack

### 1.1 Environment package + version

**Primary: `minerl` v1.0.x installed from git (NOT PyPI), via the MineStudio toolchain.**

The factored human keyboard+mouse action space + 360×640 RGB POV the project requires only
exists in the `minerl` v1.0 line (the OpenAI VPT release line, Minecraft 1.16.5). Two facts
make the install non-obvious:

- **PyPI `minerl` top version is 0.4.4 (2021)** — the OLD 0.4 line, wrong action space.
  `pip install minerl` does NOT get the VPT stack. **[VERIFIED 2026-06-07: pypi.org/pypi/minerl/json info.version == "0.4.4"]**
- **Latest GitHub release is v1.0.2 (2023-08-23); repo is frozen/lightly-maintained** (most
  recent commit 2025-01-22 "Update versions.rst"). **[VERIFIED 2026-06-07: github API releases + commits]**
  Treat as stable-but-frozen legacy infra: pin the exact commit, snapshot a Docker image.

**New since the project's research snapshot — use MineStudio as the primary integration layer.**
`CraftJarvis/MineStudio` is a *maintained* (v1.1.4, 2025-05-28) package wrapping `minerl` 1.0:
customizable simulator, **VPT contractor data already converted to a trajectory format and
released on HuggingFace**, VPT/GROOT baseline policies, an offline-training pipeline, and
Ray-distributed inference. **[VERIFIED 2026-06-07: web search — craftjarvis.github.io/MineStudio,
github.com/CraftJarvis/MineStudio]** This removes most of the brittle plumbing (JDK8 build, gym
shim, data download/convert) that vendoring raw VPT would force on us.

> RISK (MineStudio maturity): MineStudio still sits on the same frozen `minerl` 1.0 / JDK8 /
> Minecraft-1.16.5 base, so its env half inherits all `minerl` install fragility; it just
> packages it. Also v1.1.0 changed the dataset structure (old dataset only in ≤v1.0.6).
> **Mitigation:** pin a MineStudio version + its `minerl` commit together; if MineStudio
> breaks, fall back to **raw `minerl` v1.0.2 + the OpenAI VPT repo** (the vendor path below).

**Install (headless Linux GPU), primary path:**
1. Base image: **MineDojo/egl-docker** (EGL + VirtualGL GPU rendering). It is a generic
   VirtualGL/EGL container (adapted from jeasinema/egl-docker → ehfd/docker-nvidia-egl-desktop),
   reusable with `minerl` 1.0. **[VERIFIED prior research; origin is an adaptation, not authored by MineDojo]**
2. Provision **JDK 8 exactly** (`java -version` → 1.8.x; JDK 11/17 fail the Gradle build) and
   **Python 3.9** (keeps `torch==1.9.0` + the original VPT code path intact).
3. `pip install git+https://github.com/minerllabs/minerl@v1.0.2`
   (first install compiles a Java/MCP-Reborn client via Gradle — minutes, and the #1 failure source).
4. Install MineStudio per its docs (or, for the vendor path, clone `openai/Video-Pre-Training`
   and `pip install -r requirements.txt`).
5. **Render on GPU, not CPU.** Run env commands under `vglrun` with a virtual display; verify
   with `vglrun glxspheres64` showing **NVIDIA**, not `llvmpipe`. Plain xvfb works but is
   CPU/llvmpipe = ~2–3× slower — reserve only as fallback.

**Do NOT build Minecraft on the Windows dev box** — the Gradle/MCP-Reborn build is broken on
native Windows (hardcoded bash.exe, shadowJar). Windows = code-only + the `--no-env` smoke loop;
all Minecraft execution on the Linux cluster (or WSL2 Ubuntu if local is unavoidable).

### 1.2 Fallback environment (if the `minerl` build cannot be made to work)

**Craftium** (`mikelma/craftium`, Luanti/Minetest engine, ICML 2025). Java-free,
Gymnasium-native, prebuilt Linux wheels. **[VERIFIED 2026-06-07: latest release v0.0.1,
2025-06-04, wheels for cp311–cp314]**. Strengths: no JDK, fast (~2k+ steps/s), same raw
keyboard+mouse philosophy. **It is a Minecraft *clone*, not Minecraft, and pre-1.0** —
behaviours/assets differ, API will churn, and VPT pretrained weights do NOT transfer to it.

> RISK (Craftium headless): its documented headless path is the **SDL `offscreen` driver**
> (`SDL_VIDEODRIVER=offscreen`), which typically requires **rebuilding SDL** with
> `--enable-video-offscreen`, and there are open issues of EGL/offscreen failing on headless
> nodes. `xvfb-run` is NOT a confirmed-working path. **Mitigation:** smoke-test headless GPU
> rendering on one Linux GPU node before committing; keep Crafter/Craftax (already GPU-native in
> the Step-1 harness) for fast local iteration regardless.

Use Craftium as the **fast-iteration / geometry-probe env and a hedge against `minerl` bitrot**;
keep the headline "Minecraft" claim resting on `minerl`/VPT. Skip Project Malmo (unmaintained
since 2018) and standalone MCP-Reborn.

### 1.3 Observation / action interface we target

This is the contract every downstream module is built against.

**Observation (from env):** `Dict(pov: Box(0,255, shape=(360,640,3)))` — 360 high × 640 wide RGB.
Build the env with `HumanSurvival(**ENV_KWARGS).make()`, `ENV_KWARGS resolution=[640,360],
fov_range=[70,70], frameskip=1`, **20 FPS** (50 ms/step). **[VERIFIED prior research +
minerl.readthedocs.io]**
- The **VPT agent downsamples POV to 128×128** internally (`AGENT_RESOLUTION=(128,128)`); 128×128
  is the *policy input*, NOT the env output. Do not configure the env to 128×128.
- **Privileged state** for scaffold-then-fade comes from the contractor `.jsonl` per-frame fields:
  `xpos/ypos/zpos, yaw, pitch, inventory{item:qty}, isGuiOpen, hotbar, tick`. These are exactly
  the grounding signals; they are aligned per-frame with the `.mp4`. **[VERIFIED: VPT README]**

**Action (factored, native human, what the fast head emits):**
- **Buttons head:** a single categorical over **8641** button combinations =
  `10(hotbar) × 3(fore_back) × 3(left_right) × 3(sprint_sneak) × 2(use) × 2(drop) × 2(attack)
  × 2(jump) × 2(camera-meta) = 8640, + 1 (inventory)`. **[VERIFIED 2026-06-07: lib/action_mapping.py
  BUTTONS_GROUPS; the often-cited "8461" is a digit-transposition typo, and "4321" drops the
  camera meta-group]**
- **Camera head:** separate categorical over **11 bins/axis = 121** cells, **mu-law foveated**
  binning (fine near zero), no-move = center bin 5. **[VERIFIED: lib/actions.py / paper]**
- Use **`camera_mu=10`** (the `agent.py ACTION_TRANSFORMER_KWARGS` runtime value), NOT the
  `mu=5` default in `lib/actions.py`, or decoded camera deltas won't match pretrained weights.
  **[VERIFIED prior research; re-confirm line-by-line when porting]**
- The polysemy the project needs is **native**: `use` (right-click) already means
  place/eat/attack-with/use by context. Adopt this space verbatim as the thin primitive basis.

### 1.4 VPT / STEVE-1 assets + data subset

**All VPT Azure URLs are LIVE** — HTTP **206** (range-supported) on 2026-06-07 for
foundation-model-2x.weights, 2x.model, 4x_idm.weights, rl-from-foundation-2x.weights, and the
7xx contractor index. **[VERIFIED 2026-06-07: curl range HEAD]**. Mirror to cluster storage now
(single points of failure, code untouched since 2022).

| Asset | URL | Use |
|---|---|---|
| Foundation 2x | `…/minecraft-rl/models/foundation-model-2x.weights` + `…/models/2x.model` | reference policy; possible System-1 init |
| RL-from-foundation 2x | `…/minecraft-rl/models/rl-from-foundation-2x.weights` | STEVE-1's base; conditioned-policy reference |
| **IDM 4x** | `…/minecraft-rl/idm/4x_idm.weights` + `…/idm/4x_idm.model` | **free action-labeler** for any video (non-causal, ~0.5B) |
| Contractor indices | `…/minecraft-rl/snapshots/all_{6,7,8,9,10}xx_*.json` | privileged-state-aligned demos |

(Base host: `https://openaipublic.blob.core.windows.net/`.)

**STEVE-1** (`Shalev-Lifshitz/STEVE-1`, NeurIPS 2023): goal-conditioned VPT (rl-from-foundation-2x
+ MineCLIP + CVAE text prior). Weights on **Google Drive** (durability risk — mirror immediately).
It is the concrete reference for "condition the VPT policy on an embedding," i.e. our LLM-emission
head. Force `gym==0.19` (VPT's) to avoid the MineDojo/VPT gym conflict.

**Data subset we will use:** start with the **7.x early-game** index (smallest, most relevant:
first ~30 min of play) — pull a **~50–200 hour slice**, not the full 2541-hr contractor set and
NEVER the 70k-hr web set. MineStudio's HF-hosted converted contractor data is the preferred ingest
if its license/format check out; otherwise download the 7xx index + the IDM as the labeler.

> RISK: per-subset GB/hours of 7xx is not published; total contractor size unknown (BASALT alone
> ~650 GB / ~150 GB-per-task). **Mitigation:** sum the 7xx index JSON before committing storage;
> start with one index slice.

---

## 2. Architecture

### 2.1 Backbone: hierarchical slow-LLM + fast controller (Design-2/3 substrate)

**Do NOT run the LLM in the 20 Hz inner loop, and do NOT carry the Step-1 Decision-Transformer
(r,s,a) per-timestep token stream forward** — that is the Design-1 substrate the project already
rejected for living horizons (10⁵–10⁶ steps). The proven robotics pattern is a **dual-system
split**: a slow LLM "dynamical prior" emitting thin latent **intent** at ~1–10 Hz, and a small
fast controller expanding it to the 20 Hz factored keypresses.

- **Slow system (the LLM prior):** small LLM backbone — **GPT-2-small (124M)** default;
  **distilGPT2 (82M)** for smoke tests; reserve ≤~1B only after small models show transfer.
  Reuses Step-1's scratch / gpt2 / matched_stats init machinery (the falsification controls).
  Runs at the chunk rate, emits a **latent intent** (continuous vector and/or short chunk of
  latent codes).
- **Perception projector (the LLM's real job — projecting STATE into word-geometry):**
  start with a **LLaVA-style linear/MLP projector** (cheap baseline) mapping a small CNN's POV
  features to LLM embedding dim; upgrade to a **BLIP-2 Q-Former / Perceiver-Resampler** (fixed few
  learned query tokens → one linear projection) to compress the 128×128 frame + inventory into a
  handful of LLM tokens. Inject inventory/health/pos as **PaLM-E-style** continuous state vectors
  interleaved as a "multimodal sentence." This implements the design's claim that the word-geometry
  is for projecting the environment, while primitives stay thin.
- **Fast system (the controller):** a VPT-style head emitting the **8641-way buttons + 121-way
  camera** factored action at 20 Hz, conditioned on the slow latent intent (Helix S2→S1 template).
  **Strongly consider initializing it from open VPT / STEVE-1 weights** rather than learning the
  action interface from scratch — this is the cheapest route to a working 20 Hz loop and collapses
  most integration risk. **[VERIFIED feasibility: VPT 0.5B-class plays real-time on one GPU;
  Dreamer 4's 2B world model runs at 21 FPS on one H100 — note that was the RL fine-tune at ~248M,
  not 0.5B, per the corrected fact]**
- **Long-horizon backbone (Design-2/3 target):** a compressed recurrent/latent backbone with the
  LLM as a short emission head. **Dreamer 4** (block-causal transformer world model + shortcut-
  forcing flow objective; first to get Minecraft diamonds **purely offline**, ~0.7% success, 21 FPS
  on one H100, "100× less data" than VPT) is the reference; do RL **inside** a learned world model,
  not live PPG. **[VERIFIED prior research: arXiv:2509.24527]**

### 2.2 The 20 Hz latency bridge (chunking + latent actions)

Two mechanisms, used together:

1. **Action chunking + Real-Time Chunking (RTC).** The slow LLM emits a *chunk* of latent intents;
   the fast controller drains the current chunk while the **next chunk is generated asynchronously**,
   freezing already-committed actions and soft-masking the overlap (inpainting). RTC is
   **inference-time-only, no retraining**, performance unchanged up to +200 ms latency. It is
   **built into HuggingFace LeRobot v0.5.0 (shipped 2026-03-09)**; a **training-time RTC variant**
   exists (arXiv:2512.05964, Dec 2025, used in π*0.6). **[VERIFIED 2026-06-07: web search —
   huggingface.co/docs/lerobot/rtc, pi.website RTC, LeRobot v0.5.0 blog]**
   > RISK: RTC's inpainting is designed for **continuous flow-based** action chunks. Whether it
   > transports to **discrete latent-code / token** chunks is open. **Mitigation:** make the slow
   > LLM's emission **continuous** (Helix-style latent vector) so RTC applies directly; keep a
   > discrete-analogue boundary-consistency fallback only if continuous emission underperforms.
2. **Latent-action bridge (also the emergence substrate).** Train a **Genie/LAPA-style VQ
   inverse+forward dynamics** model on Minecraft video → small set of latent action codes (Genie
   used |A|=8; consider continuous à la CLAM for fine camera control), and a **tiny decoder**
   mapping codes → VPT's 20 Hz factored actions. The decoder is faded in via **IDM pseudo-labels**
   (privileged), faded out to observation-only. The code's meaning **emerges from the reconstruction
   bottleneck** — the concrete realization of "the same primitive means place/eat/use by context."
   **[VERIFIED prior research: Genie arXiv:2402.15391, LAPA, Moto arXiv:2412.04445]**
   > RISK: observation-only latent actions can entangle **exogenous** dynamics (background motion),
   > not the agent's choice (identifiability, arXiv:2510.01337). **Mitigation:** use privileged
   > state during scaffold; verify codes are agent-controllable (Genie Δt-PSNR) before trusting
   > them as primitives. Also: |A|=8 may be too coarse for Minecraft — codebook size is a real
   > trade-off, not free.

### 2.3 Arm A — word + reserved action-axis (low-risk default)

This is the de-facto industry choice (RT-2/OpenVLA bins-in-vocab; π0 separate action expert), so
it is the baseline the geometry probe must clear before we commit research budget to Arm B.

- **Token representation:** every token is `[ word_subspace (dims 0..d_w-1) | action_subspace
  (dims d_w..d_w+d_a-1) ]`. Concretely with GPT-2-small `n_embd=768`: reserve the LLM's shared
  geometry as `d_w=768` and **append** a learned `d_a` (e.g. 64–128) action axis → token dim
  `768+d_a`. (Appending avoids overwriting pretrained word directions; an alternative is to carve a
  small reserved slice *inside* 768, à la RT-2 reusing least-used vocab — keep as a variant.)
- **Where the action-subspace lives + zeroing:** env/word tokens have their **action-part = 0**
  (state projections, language tokens write only the word_subspace). Thin primitives get a learned
  **word-part** plus an **action-axis marker** in the action_subspace.
- **Action head:** reads **only the action_subspace** of the hidden state and emits the factored
  VPT logits — an 8641-way buttons softmax + a 121-way camera softmax (or, in the latent-action
  variant, the latent-code logits the bridge decoder consumes).
- **How thin primitives migrate:** the primitive's word-part is **learnable and unfrozen** while
  the LLM word-geometry stays (mostly) frozen, so each primitive's word-part **drifts toward the
  region of word-space whose meaning it acquires** (a `use`-token migrating toward eat/place/attack
  neighborhoods depending on training context). The action-axis marker stays as the fixed "this is
  a primitive" signal the head keys on.
- **Emergence measurement:** (i) **Häon-style steering** — project the policy's FFN activations
  onto the tied embedding basis, find sparse action directions (speed/direction), add at inference,
  report per-input variance (steering is OOD-brittle, so this is a probe not a controller)
  **[VERIFIED prior research: CoRL 2025, arXiv:2509.00328]**; (ii) track **where each primitive's
  migrating word-part lands** over training (nearest word neighbors) and whether neighbors are
  context-appropriate; (iii) **Othello-GPT-style linear probes** for privileged state
  (health/hunger/threat) trained during scaffold, tested after fade.

### 2.4 Arm B — in-space trigger tokens (the research bet)

Primitives are tokens **in the single shared LLM embedding space** (no reserved axis); a firing
mechanism decides each step whether the continuation is "thinking" or lands near a trigger and
**fires** a primitive. No located prior system fires actions by proximity *inside* the word
embedding space — this is a **novel combination**, gated by the geometry probe.

- **Firing mechanism choice: Modern Hopfield retrieval (primary), Implicit-BC energy (fallback).**
  Modern Hopfield is chosen because its CCCP update `q' = Xᵀ softmax(β X q)` **equals a transformer
  attention head** — so firing reuses the backbone's own machinery, is cheap (single step), and
  **β is exactly the proximity/sharpness knob**. Stored patterns `X` = action **trigger
  embeddings**. **[VERIFIED prior research: Ramsauer et al. arXiv:2008.02217]**
- **"Thinking" vs "fire" decision (the soft gate):** at each step compute the settled query's
  proximity to the nearest trigger.
  - **High β** → query **snaps** to the nearest stored trigger → **FIRE** that primitive.
  - **Low β** → query **blends** / stays diffuse → keep **thinking** (continuation is an internal
    latent, no environment effect).
  - Gate signal precedent: reasoning-LLM act-vs-think framing — thought tokens don't change the
    world, action tokens do (formal "thought-MDP," arXiv:2506.17124); the interleaved
    stop-thinking-and-emit convention is arXiv:2505.19640 + the R1-family `<think>` token. *(The
    project's snapshot mis-cited 2506.17124 as the interleaved/`<think>` source — corrected here.)*
  - **Fallback firing:** Implicit-BC — `action = argmin_a E_θ(s,a)` via Langevin/derivative-free
    descent (InfoNCE-trained), better at discontinuities but adds in-loop inference cost.
    **[VERIFIED prior research: Florence et al. CoRL 2021, arXiv:2109.00137]**
- **HARD PRECONDITION (geometry):** LLM embedding spaces are **anisotropic**, so raw
  cosine/Euclidean "closeness" to a trigger is unreliable. **Apply whitening / the causal inner
  product (Park et al.) BEFORE measuring proximity.** This is the same whitening the Step-1 probe
  already implements. Also requires **weight-tying** so a trigger token can be both pointed-at and
  fired. **Skipping whitening will make B look broken when the geometry, not the idea, is at fault.**
- **Gate to enter Arm B at all:** the model-free action-geometry probe (PPMI→SVD→whiten→3CosAdd +
  permutation null), **run over the VPT factored axes and/or discovered latent codes**, must show
  additive structure above the permutation null. If it reports INCONCLUSIVE on a real factored/latent
  basis, **default to Arm A**.

Emergence in **both** arms is required and measured the same way (steering, controllability/
Δt-PSNR, where-tokens-land, scaffold→fade survival probes).

---

## 3. Reuse map (Step-1 modules → Minecraft/VPT)

| Module | Verdict | What reuses / what changes |
|---|---|---|
| `vlm/utils.py` | **REUSE_AS_IS** | `set_seed`, `get_device`, `count_params`, `ensure_dir`, `entropy`, `CSVLogger`. `crafter_score` is a generic geometric-mean-of-(1+success) breadth metric — keep (rename optional). |
| `vlm/config.py` | **ADAPT** | Keep the dataclass/preset structure (`apply_capacity`, `state_dim_for`, `CAPACITY_PRESETS`) and the control knobs (`init` scratch/gpt2/matched_stats, `freeze_state_embed`, `fade_fraction`, `scramble_state`). Replace Crafter constants (17 actions, 18-dim state, 22 achievements) with VPT factored actions + MC privileged-state spec. The `state_dim_for('image')` → -1 stub is the deliberate seam to finally implement. |
| `vlm/env.py` | **ADAPT interface / REPLACE body** | Keep the public dict-state contract `{image, privileged_state, achievements/episode-stats}`, `died_from_info`, and the `_unpack_reset/_unpack_step` gym-vs-gymnasium helpers (note: minerl is **legacy 4-tuple gym** — these already defend it). Keep the **lazy `import`** pattern so model/probe import without the Linux-only env. Rename `symbolic`→`privileged_state`. Replace Crafter body with MineStudio/`minerl` HumanSurvival. |
| `vlm/collect.py` | **ADAPT** | Keep the per-episode loop, npz-shard schema, `dataset_meta.json` writer. Replace the scripted/heuristic Crafter policies (they emit semantic actions) with **VPT-rollout / human-demo / IDM-pseudolabeled** ingest. **Storage:** 128×128@20 Hz over long horizons explodes the npz-per-step format → move to **chunked / video-encoded** shards (not a drop-in dim change). |
| `vlm/dataset.py` | **ADAPT** | Port windowing/left-pad/RTG/normalizer. **Keep `fade_fraction` (scaffold→fade) and `scramble_state`.** Remove the `assert state_encoding=='symbolic'`; add the **image-state + factored-action** serving path. |
| `vlm/model.py` | **REPLACE (selective salvage)** | **Salvage:** `CausalSelfAttention`/`Block`, and the init interop `from_config` + `_copy_gpt2_blocks` / `_matched_statistics_from_gpt2` / `_assert_gpt2_compatible` — these implement the transfer-vs-FPT controls; fold into the LLM **emission head**. **Replace:** the (r,s,a) 3K-token layout, the flat `embed_state` Linear (raises NotImplementedError on image), the 17-way `embed_action` Embedding, the single `action_head`. New: perception projector; Arm-A `[word|action]` tokens + action-subspace head; Arm-B in-space triggers + Hopfield firing. |
| `vlm/train.py` | **ADAPT** | Offline loop (cosine+warmup LR, grad clip, AdamW on trainable-only params respecting `freeze_state_embed`, periodic eval, best-ckpt, normalizer persistence) is backbone-agnostic. Update only `model.loss(batch)` signature + the batch tuple shape (now image+factored-action+privileged). |
| `vlm/evaluate.py` | **ADAPT** | Keep the **breadth-of-living-competence** metric suite (length percentiles, death_rate, action-entropy, `trajectory_diversity_js`, `state_coverage_entropy`) — matches "not single-task success." Rewrite the per-step (r,s,a) K-window feeding (disappears with the recurrent backbone) and the MC env reads. |
| `vlm/probe.py` | **ADAPT (centerpiece)** | Keep PPMI→SVD→**whiten**→3CosAdd + permutation-null + verdict — it reads only action-id sequences, so the **methodology ports**. It is the **precondition gate for Arm B**. Change: `DEFAULT_ANALOGIES` (Crafter make/place pairs → VPT factored/latent basis) and the **co-occurrence basis** (factored keyboard+mouse axes and/or discovered latent codes). |
| `vlm/experiment.py` | **ADAPT** | Keep multi-seed/multi-arm sweep, shared frozen eval protocol, one CSV row per (arm,seed) for rliable IQM+CIs. The `ARMS` list (scratch/gpt2/matched_stats/scramble) is the insertion point for **Arm A vs Arm B** arms + their FPT/scramble controls, matched-capacity. |
| `scripts/run_step1.py` | **ADAPT** | Keep the collect/probe/train/eval/smoke subcommand CLI and especially the **`--no-env` synthetic-data smoke path** (the only practical local test loop, since MC is Linux/cluster-only). Update `_synth_data` to emit factored actions + image/privileged tensors of the new shapes. |

Two cleanest pre-existing seams: (1) the env dict-state contract + the never-implemented `'image'`
`state_encoding` switch threaded through config/dataset/model (three coordinated stubs); (2) the
action representation isolated to `embed_action` + `action_head`, so swapping Arm A / Arm B is local.

> PITFALLS to respect: `scramble_state` is a **no-op unless the embedding is frozen** — pair it
> with Arm B's frozen pretrained embedding or it tests nothing. The `gpt2` transfer arm requires
> **exact (n_embd,n_layer,n_head)==GPT-2 and gelu_new** — VPT/STEVE-1 and non-GPT-2 priors won't
> satisfy the copy path, so re-derive transfer/matched-stats controls for whatever prior is used.

---

## 4. Staged tickets

### MC-0 — Infra: env headless + reproduce a VPT rollout + collect/convert trajectories

**Goal:** a Linux GPU node where the VPT action space runs real-time, a pretrained VPT policy plays,
and contractor data lands in our shard format with privileged state attached.

**Steps:**
1. Stand up the **egl-docker** base; install **JDK 8 + Python 3.9 + `minerl@v1.0.2`** (Gradle build)
   and **MineStudio**. Verify GPU render: `vglrun glxspheres64` shows NVIDIA, not llvmpipe.
2. Build `HumanSurvival(**ENV_KWARGS).make()` (640×360, fov 70, frameskip 1); confirm 20 FPS POV.
3. **Mirror VPT assets** (foundation-2x, rl-from-foundation-2x, 4x IDM, 7xx index) to cluster
   storage + checksum (URLs verified live today, but no upstream guarantee).
4. **Reproduce a VPT rollout** (`run_agent.py --model 2x.model --weights foundation-model-2x.weights`,
   or MineStudio's VPT baseline) — agent visibly plays.
5. Run the **4x IDM** on a sample contractor `.mp4` → VPT-format actions; confirm against the paired
   `.jsonl`.
6. Implement the **chunked/video-encoded collect/convert** pipeline: ingest the 7xx subset (or
   MineStudio's HF contractor data) → shards `{image(128×128), factored_action, privileged_state,
   reward/episode-stats}` + `dataset_meta.json`. Pull **~50–200 hr** to start.
7. Update `scripts/run_step1.py --no-env` `_synth_data` to emit the new factored+image shapes so the
   Windows box can smoke-test model code.

**Definition of done:** a VPT agent plays real-time on GPU (NVIDIA renderer confirmed); ≥1 converted
shard set (50–200 hr) loads through the adapted `dataset.py` and matches IDM-relabeled actions on a
spot check; `--no-env` smoke runs the new model skeleton end-to-end on Windows; the working image +
exact `minerl`/MineStudio commits are snapshotted.

### MC-1 — Substrate: perception projector + sequence backbone + Arm A + Arm B + scaffold-fade + probe

**Goal:** the full dual-system substrate trainable offline, both action arms swappable, scaffold→fade
plumbed, discovery probe runnable on the real basis.

**Steps:**
1. **Perception projector:** LLaVA-style linear/MLP first (CNN POV features → LLM dim), then BLIP-2
   Q-Former/Perceiver-Resampler; interleave inventory/pos/health as PaLM-E state vectors. Implement
   the deferred `'image'` `state_encoding` path through config/dataset/model.
2. **Backbone:** GPT-2-small slow LLM (reusing salvaged Block + scratch/gpt2/matched_stats init) +
   VPT-style fast controller (init from open VPT weights). Wire **chunked emission + RTC** (LeRobot
   v0.5.0) for the 20 Hz bridge; make the slow emission **continuous** so RTC applies.
3. **Latent-action bridge:** Genie/LAPA-style VQ inverse+forward dynamics → latent codes + tiny
   decoder to factored actions; fade in via IDM labels. Verify **agent-controllability (Δt-PSNR)**.
4. **Arm A:** `[word_subspace(768) | action_subspace(d_a)]` tokens, env/word tokens zero in the
   action part, primitives get migrating word-part + action-axis marker, head reads action_subspace
   → 8641+121 (or latent-code) logits.
5. **Arm B:** in-space trigger tokens, **whitened** proximity (Park et al. causal inner product),
   **Modern-Hopfield firing** with β as the think/fire gate (Implicit-BC fallback), weight-tying.
6. **Scaffold-then-fade:** privileged state during training, faded to observation-only via
   `fade_fraction`; decide schedule (fade from slow LLM, fast controller, or both) so the latent
   decoder learned with privileged labels still maps observation-only.
7. **Discovery probe ported** to the VPT factored / latent basis (new `DEFAULT_ANALOGIES`, new
   co-occurrence basis); run as the **Arm-B gate**.

**Definition of done:** offline training loss decreases on the 50–200 hr shards for both arms at
matched capacity; a trained policy runs **closed-loop in the env at ≥20 Hz** via chunking+RTC (no
boundary discontinuities); latent codes pass the Δt-PSNR controllability check; the probe produces a
verdict on the real factored/latent basis; `fade_fraction` sweep runs end-to-end.

### MC-2 — Experiments: init controls + Arm A vs B + emergence / where-tokens-land

**Goal:** the falsifiable comparisons, run with the shared frozen eval protocol and rliable stats.

**Steps:**
1. **Init controls (matched-capacity):** scratch vs LLM-init (gpt2) vs matched-stats vs scramble —
   added as arms in `experiment.ARMS`; multi-seed, one CSV row per (arm,seed) → rliable IQM+CIs.
   (Scramble paired with a **frozen** embedding so it tests something.)
2. **Arm A vs Arm B** under the same protocol, same capacity, same data.
3. **Emergence / where-tokens-land analysis:** (a) Häon-style steering vectors (project FFN
   activations onto the tied embedding basis, add at inference, report per-input variance);
   (b) Genie Δt-PSNR controllability + Moto trajectory log-likelihood as a label-free "viability"
   signal; (c) track migration of Arm-A primitive word-parts (nearest word neighbors over training);
   (d) Othello-GPT-style linear probes for privileged state, trained during scaffold, tested after
   fade.
4. Report on the **breadth metrics** (state-coverage entropy, survival time, trajectory diversity),
   not single-task success.

**Definition of done:** a results table with IQM+CIs across seeds for {scratch, gpt2, matched_stats,
scramble} × {Arm A, Arm B}; a pre-registered emergence report answering (i) does LLM-init give
positive transfer vs matched-stats (semantics vs generic sequence prior), and (ii) does context-
dependent primitive meaning emerge (steering + where-tokens-land + survival-after-fade) in each arm.

---

## 5. Compute & data (minimal-viable, with numbers)

**Sequence (cheap → expensive; gate each stage on signal):**

1. **Crafter first (already built, < $50, single GPU, hours).** Run the LLM-init-vs-from-scratch +
   matched-stats + scramble controls on the **existing Step-1 harness** before spending any Minecraft
   data budget. Only a positive Crafter transfer signal justifies the MC spend. **[VERIFIED anchors:
   llm.c GPT-2-124M ≈ 90 min / ~$20 on 8×A100; A100 spot ~$0.60–2.00/hr]**
2. **Minecraft BC on a 50–200 hr 7xx slice.** Tens of GB → fits one cloud disk. GPT-2-small/medium
   BC = single-digit GPU-hours (**llm.c: 124M ≈ $20 / 10B tok; 355M ≈ $200 / 30B tok**). A serious
   few-hundred-hour run is **hundreds to low-thousands of dollars**.
3. **RL is the cost cliff — defer.** VPT-style live PPG ≈ 1.4×10¹⁰ frames (the corrected fact: that
   run used a **~248M** model, not 0.5B). If RL is needed, do **RL inside a learned world model**
   (Dreamer-4 style) on a single GPU, not live env sampling. Pure offline BC + the geometry probes
   is sufficient for the falsifiable transfer + scaffold-fade claims.

**Sizing:**
- **20 Hz is NOT the binding constraint** up to ~1–2B params: env runs at 20 FPS (50 ms budget); a
  124M–355M autoregressive step + small CNN is single-digit ms on A100/H100; Dreamer-4 2B world model
  hits 21 FPS on one H100. KV-cache + small per-step token count keeps it real-time. **[VERIFIED
  prior research; conclusion holds]**. Arm B's firing (Hopfield single-step ≈ attention; IBC Langevin
  = multi-step) **adds latency** — microbenchmark it; prefer Hopfield in-loop.
- **VRAM is small for the backbone:** ~16 GB per 1B params for full AdamW fine-tune (~2 GB for 124M,
  ~6 GB for 355M); LoRA/frozen far less. **The binding VRAM/throughput cost is activation memory from
  image sequences (context_len × tokens-per-frame) and the data pipeline (decode 128×128@20 Hz,
  packing, privileged-state extraction)** — NOT the LLM FLOPs. A single A100-40/80 GB covers training;
  one A100/H100 covers 20 Hz inference with margin. Use spot for non-interactive BC.
- **GPU prices (mid-2026, VOLATILE — re-quote at run time):** H100 ~$1.0–3.3/hr (spot floor ~$1.03,
  RunPod on-demand ~$1.99); A100-80GB ~$0.60 spot–$2.00 on-demand. Down ~64–75% in ~18 months.

**Data:** 7xx slice (~50–200 hr) to start; full contractor = 2541 hr (Dreamer-4's whole diet),
BASALT ~650 GB total, web set multi-TB (do not use). Sum the 7xx index JSON before provisioning disk.

---

## 6. Risks & unknowns (ranked, each with mitigation/fallback)

1. **`minerl` 1.0 install/build fragility on the cluster (HIGHEST).** Frozen software; Gradle/
   MCP-Reborn build is the #1 failure source (needs JDK 8 exactly; broken on native Windows).
   *Mitigation:* use MineStudio's packaging + egl-docker; pin MineStudio + `minerl` commit together;
   bake JDK8 + built Java artifact into one snapshotted image; never build on Windows.
   *Fallback:* Craftium (clone, no Java) for the geometry/scaffold experiments, accepting that the
   "Minecraft" headline then rests only on whatever `minerl` runs you do get.
2. **Headless GPU rendering misconfiguration.** Plain xvfb silently gives CPU/llvmpipe (2–3× slow,
   OpenGL errors with NVIDIA) and people mistake it for "working." *Mitigation:* mandate `vglrun` +
   verify the renderer string (NVIDIA) in MC-0 DoD; xvfb only as labeled CPU fallback.
3. **Arm B is novel + geometry-sensitive (the research bet might not pay).** No prior system fires
   in word-space; anisotropy makes raw proximity meaningless. *Mitigation:* the model-free probe is a
   hard gate — run it on the real factored/latent basis first; **always whiten** (Park et al.) before
   proximity; weight-tie. *Fallback:* **Arm A** (industry-proven) is the default if the probe is
   INCONCLUSIVE.
4. **RTC may not transport to discrete latent/token chunks.** Designed for continuous flow chunks.
   *Mitigation:* emit **continuous** latent intent so RTC (LeRobot v0.5.0) applies directly; keep a
   discrete boundary-consistency analogue only if continuous emission underperforms.
5. **Latent actions entangle exogenous dynamics (identifiability).** A "latent action" may encode
   background motion, not agent choice. *Mitigation:* privileged state during scaffold; gate codes on
   Genie Δt-PSNR agent-controllability before using them as primitives; tune codebook size (|A|=8 may
   be too coarse).
6. **Transfer benefit may be a generic sequence prior, not word semantics.** If scrambled/matched-
   stats matches semantic init, aligning primitives to word-geometry buys little — weakening Arm B's
   motivation over Arm A. *Mitigation:* the matched_stats + scramble controls are first-class in
   `experiment.ARMS`; decide Arm A vs B **on the data**, and run the cheap Crafter version first.
7. **Asset/data durability + license [partly UNVERIFIED].** VPT Azure URLs are LIVE today (HTTP 206)
   but unmaintained; STEVE-1 weights are on Google Drive (rot risk); MineStudio's HF contractor-data
   license/format not re-checked. OpenAI disclaims Minecraft IP (Microsoft's). *Mitigation:* mirror +
   checksum everything in MC-0; verify MineStudio data license before relying on it; treat Minecraft
   IP as a deployment/legal note for cloud runs.
8. **Per-subset data size unknown [UNVERIFIED].** 7xx GB/hours not published. *Mitigation:* sum the
   7xx index JSON before provisioning; start with one slice.
9. **`gpt2`/`matched_stats` copy path won't fit a non-GPT-2 prior.** Requires exact
   (n_embd,n_layer,n_head)==GPT-2 + gelu_new. *Mitigation:* re-derive transfer/matched-stats controls
   for whatever pretrained prior is actually used (VPT/STEVE-1 won't satisfy the GPT-2 copy).
10. **Fast-moving references not pinned [staleness].** LeRobot RTC API, training-time RTC
    (arXiv:2512.05964), Helix specs, Dreamer 4, Moto/LAPA repos are all 2024–2026 and changing.
    *Mitigation:* re-verify exact versions/APIs at integration time; the Hz/latency figures here are
    version-specific.

**Open questions to resolve early:** emission granularity (single latent code vs continuous vector vs
chunk); Hopfield-retrieval vs Langevin/IBC for B; whether one shared embedding space can host state
tokens + word tokens + fireable triggers without triggers being swamped by text geometry (may force
the Arm-A reserved-axis compromise even when pursuing B); whether the fast controller can be open VPT
weights conditioned Helix-style (collapses integration risk); fade schedule across the dual system;
whether a few-hundred-hour subset gives enough signal for **behavioural-diversity** metrics (Dreamer
4's 2541 hr is the only datapoint and it targeted diamonds, not breadth).
