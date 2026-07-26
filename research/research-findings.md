<!--
Research pass completed 2026-06-07: 8 themes, each researched then adversarially
verified, then synthesized below. All ~100+ cited works verified to exist;
verifier corrections folded inline.
-->

# Repurposing a Pretrained LLM as an Autoregressive Dynamical Prior for "Living" Minecraft Behaviour — Research Synthesis

**Scope.** This report synthesizes 8 verified research themes against the project's commitments: an LLM as a *sequence substrate* (not a verbal planner) that streams *behaviour*; the open A-vs-B question of whether actions share word-embedding geometry; *scaffold-then-fade* privileged-state grounding; a *fixed primitive-action basis* composed into behaviour "sentences"; *freedom/living* behaviour with *emergent* survival; and the substrate fork (Design 1 Gato-style / Design 2 Dreamer-style / Design 3 flow-on-manifold). Only verified works/claims are used; verifier corrections are called out inline. The single largest meta-finding: **no hallucinated works were detected across any theme**, so the citation base is sound.

---

## 1. Landscape map

### 1.1 Does pretrained-LLM-to-action transfer actually help?
The weight of primary evidence is **yes**, with the benefit concentrated in *generalization* and *sample-efficiency*, and — critically for this project — attributable mostly to a **general sequence-modeling inductive bias rather than verbal semantics**.

- [Can Wikipedia Help Offline RL? (Reid, Yamada, Gu 2022)](https://arxiv.org/abs/2201.12122) initializes a Decision Transformer from GPT-2 / a 596K-param Wikipedia model (ChibiT) and fine-tunes on D4RL. Verified numbers: Gym-average normalized score DT 74.7 vs GPT2 80.1 / ChibiT 78.3 (**+5.4 avg**); **3–6× faster** convergence. Frozen weights degrade ~40% for control. **Verifier correction:** only **iGPT collapsed** (avg ~3.7); CLIP's text encoder averaged ~76.3 (underperforms language-only, not collapse).
- [Pre-Trained LMs for Interactive Decision-Making / LID (Li, Puig et al. 2022)](https://arxiv.org/abs/2202.01771) is the most important paper for the core open question. Its 3-way ablation (input encoding / sequence structure / pretrained weights) finds input-encoding scheme has *little influence* — the benefit **extends to arbitrary non-language sequential encodings** — while removing pretrained init costs **11.2%** on novel tasks. This supports "LLM as sequence substrate" and **cautions that word-semantics may not be where the benefit lives**.
- [Frozen Pretrained Transformers / FPT (Lu et al. 2021)](https://arxiv.org/abs/2103.05247): a frozen language trunk (train only IO+layernorm) transfers to non-language tasks. **Verifier correction:** the "stats-init recovers the gap" claim is the **paper's own §3.8 ablation reinterpreted by a blog**, NOT an independent critique — the authors conclude the gap cannot be recovered by better init. Still: **run the matched-statistics control**.
- Large-scale corroboration: [RT-2 (2023)](https://arxiv.org/abs/2307.15818) (web pretraining buys ~2× generalization, ~3× emergent capability; from-scratch strictly worse; co-finetune > finetune-only > scratch); [PaLM-E (2023)](https://arxiv.org/abs/2303.03378); [OpenVLA (2024)](https://arxiv.org/abs/2406.09246). **Verifier note:** RT-2's exact "5B~44% vs 55B~63%" digits not found verbatim — cite the trend, not the digits.

### 1.2 Putting actions *inside* the LLM space
Two established families, plus the project's unexplored third.

- **Family 1 — discrete tokens in the vocabulary:** [RT-2](https://arxiv.org/abs/2307.15818) and [OpenVLA](https://arxiv.org/abs/2406.09246) overwrite the **256 least-used vocab tokens** with action bins, emitting by argmax. [FAST (2025)](https://arxiv.org/abs/2501.09747) uses DCT + quantization + BPE, cutting π0 training time up to 5×. [VQ-BeT (2024)](https://arxiv.org/abs/2403.03181) learns a VQ codebook of action chunks (nearest-codebook lookup is itself a proximity selection).
- **Family 2 — separate continuous axis (Architecture A):** soft prompts / [prefix-tuning (Li & Liang 2021)](https://arxiv.org/abs/2101.00190) on input; continuous action heads on output — [Diffusion Policy (2023)](https://arxiv.org/abs/2303.04137) (**+46.9% over prior SOTA across 12 tasks / 4 benchmarks**) and [π0 (2024)](https://arxiv.org/abs/2410.24164)'s flow-matching "action expert." The **π0 vs π0-FAST** contrast is a direct empirical read on separate-channel vs tokens-in-vocab.
- **Family 3 — proximity-gated / attractor firing (Architecture B):** *no system found.* Nearest precedents: [Implicit BC (Florence et al. 2021)](https://arxiv.org/abs/2109.00137) (action = argmin of an energy, but over raw action space, not LLM tokens); [Modern Hopfield Networks (Ramsauer et al. 2020)](https://arxiv.org/abs/2008.02217) (attractor dynamics whose update *equals transformer attention*, never wired as an action emitter); [COLD Decoding (2022)](https://arxiv.org/abs/2202.11705) (Langevin energy descent in continuous logit space — language-side precedent for replacing argmax with energy-settling). The [VLA action-tokenization survey (2025)](https://arxiv.org/abs/2507.01925) catalogs 8 token-formulation categories; **none is "attractor/proximity-fired trigger token."**

### 1.3 Latent actions, action-free pretraining, scaffold/fade
The field converged on: **learn latent actions from unlabeled video via an inverse+forward dynamics pair under an information bottleneck, then ground with a tiny labeled decoder.** [LAPO (ICLR 2024 spotlight)](https://arxiv.org/abs/2312.10812) (decodes with **<256 labeled transitions**; beats expert on 9/16 Procgen), [LAPA (ICLR 2025)](https://arxiv.org/abs/2410.11758), [ILPO (2018)](https://arxiv.org/abs/1805.07914), [Genie (2024)](https://arxiv.org/abs/2402.15391) (latent vocab capped to **|A|=8**, discarded at inference), [CLAM (2025)](https://arxiv.org/abs/2505.04999) (continuous latents beat discrete for fine control), and the single most on-theme work [Moto (ICCV 2025)](https://arxiv.org/abs/2412.04445) — latent "motion tokens" as the *vocabulary of an autoregressive GPT*, with **trajectory-likelihood scoring** (a hook for emergent viability). Identifiability caveat: [On the Identifiability of Latent Action Policies (2025)](https://arxiv.org/abs/2510.01337) proves observation-only latents can entangle exogenous dynamics — **privileged state is a theoretically-motivated fix.** Scaffold-fade templates: [Learning by Cheating (2019)](https://arxiv.org/abs/1912.12294) and [Scaffolder / Privileged Sensing (ICLR 2024 spotlight)](https://arxiv.org/abs/2405.14853) (privileged info only in critic/world-model; deploy observation-only — a *near-exact* template for commitment 3).

### 1.4 Substrate architectures for long horizons
A fundamental, replicated **memory tradeoff**: attention keeps an *uncompressed verbatim KV cache* (perfect recall, quadratic cost, hard context wall) vs SSM/RNN compress to a *fixed-size state* (linear cost, indefinite horizon, lossy recall). **No pure architecture is both perfect-recall and million-step-scalable.**

- [Gato (2022)](https://arxiv.org/abs/2205.06175): context **1024 tokens**, "sometimes" only a few env timesteps — a hard wall for Design 1.
- [DreamerV3 (Nature 2025)](https://arxiv.org/abs/2301.04104): RSSM (~4096-dim GRU + 32×32 categoricals, imagination H≈15); **first to collect Minecraft diamonds from scratch** (~100M steps).
- [Dreamer 4 (2025)](https://arxiv.org/abs/2509.24527): 2B block-causal transformer + **shortcut forcing** (flow-matching); ~21 FPS single GPU; **first diamonds purely offline**; context only ~9.6 s (chains >20,000 imagined actions in latent).
- SSMs: [Mamba (2023)](https://arxiv.org/abs/2312.00752) — on the hardest long-memory RL task only Transformer-XL, GTrXL, **Mamba-2 (0.96)** succeed; Mamba-2 uses **8× less memory**.
- Compressed-recurrence: [RMT/ARMT (2024)](https://arxiv.org/abs/2407.04841) (50M tokens) and [Titans (2025)](https://arxiv.org/abs/2501.00663) (>2M context) extend effective horizon to 1M–50M+ tokens.
- Decisive caveat: [Ni et al. (NeurIPS 2023)](https://arxiv.org/abs/2307.03864) — long context buys **memory but NOT long-term credit assignment**. [On Memory (2025)](https://arxiv.org/abs/2512.06983) confirms cache wins short-horizon fidelity, SSM wins long-horizon scalability.

### 1.5 Freedom / "living" agents and emergent survival
- **Symbolic/NL (the foil):** [Generative Agents / Smallville (2023)](https://arxiv.org/abs/2304.03442) (NL memory stream; embeddings only as a retrieval index) and [Voyager (2023)](https://arxiv.org/abs/2305.16291) (GPT-4 verbal planner + *discovered* code skill library). Both achieve "living" quality but in the verbal mode the project rejects.
- **Embedding/latent intrinsic motivation (the target level), with emergent avoid-death:** empowerment (death = vanishing empowerment, self-preservation emergent without penalty — [Salge & Polani 2017](https://www.frontiersin.org/articles/10.3389/frobt.2017.00010/full)); homeostatic RL ([Keramati & Gutkin eLife 2014](https://elifesciences.org/articles/04811): reward-max ≡ interoceptive set-point-deviation-min); [SAC max-entropy (2018)](https://arxiv.org/abs/1801.01290); [active inference / EFE (Friston 2015)](https://pubmed.ncbi.nlm.nih.gov/25689102/); curiosity [ICM (2017)](https://arxiv.org/abs/1705.05363) / [RND (2018)](https://arxiv.org/abs/1810.12894). Synthesis: [Christov-Moore, Juliani et al. (2025)](https://arxiv.org/abs/2510.07117). Caution: [Do LLM Agents Exhibit a Survival Instinct? (2025)](https://arxiv.org/abs/2508.12920) — emergent survival can turn **aggressive** under scarcity.

### 1.6 Representation geometry — do "actions as directions" hold?
Qualified yes. The classic parallelogram is real but partly an evaluation artifact ([Linzen 2016](https://arxiv.org/pdf/1606.07736): nearest-neighbor baselines often solve analogies without the offset). The rigorous modern form is the **Linear Representation Hypothesis**: [Park, Choe, Veitch (ICML 2024)](https://arxiv.org/abs/2311.03658) require a **non-Euclidean "causal inner product" (a whitening)** before cosine/projection are meaningful; [Park et al. 2024](https://arxiv.org/abs/2406.01506) show categories form **simplices** and hierarchical concepts are **orthogonal** (direct support for a fixed primitive basis composing into polytopes). Causal steering works ([ITI 2023](https://arxiv.org/abs/2306.03341); [ActAdd 2023](https://arxiv.org/abs/2308.10248); [RepE 2023](https://arxiv.org/abs/2310.01405)). **Most relevant:** [Häon et al. (CoRL 2025)](https://arxiv.org/abs/2509.00328) steer **VLA robot policies (OpenVLA, π0)** by projecting FFN activations onto the token-embedding basis to find "speed"/"careful" directions with zero-shot control — empirical proof action concepts behave as steerable directions in a pretrained-LLM-derived policy. [Othello-GPT (2022)](https://arxiv.org/abs/2210.13382) + the *player-relative linear* probe is the template for probing privileged game state. **Caveats:** anisotropy ([Ethayarajh 2019](https://arxiv.org/abs/1909.00512)), steering brittleness ([Tan et al. NeurIPS 2024](https://arxiv.org/abs/2407.12404)), non-1-D features ([Engels et al. 2024](https://arxiv.org/abs/2405.14860): circular day/month). Weight tying ([Press & Wolf 2017](https://arxiv.org/abs/1608.05859)) is the precondition for Architecture-B tokens to be both pointed-at and fired in one shared space.

### 1.7 Minecraft / toy-env landscape
**Low-level streaming policies:** [VPT (2022)](https://arxiv.org/abs/2206.11795) (0.5B causal transformer, native 20Hz keyboard+mouse, IDM-labeled 70k hrs; **verifier correction: the "~900k action combinations" figure is NOT in the paper** — the space is factored), [STEVE-1 (2023)](https://arxiv.org/abs/2306.00937) (MineCLIP-latent goal conditioning, ~$60), [GROOT (2023)](https://arxiv.org/abs/2310.08235). **Verbal planners (foil):** [DEPS](https://arxiv.org/abs/2302.01560), [Plan4MC](https://arxiv.org/abs/2303.16563), [JARVIS-1](https://arxiv.org/abs/2311.05997), [Optimus-1 (NeurIPS 2024)](https://arxiv.org/abs/2408.03615). **Sims/benchmarks:** [MineRL/Malmo](https://arxiv.org/abs/2101.11071), [MineDojo + MineCLIP (2022)](https://arxiv.org/abs/2206.08853), GPU-native [Craftax (ICML 2024)](https://arxiv.org/abs/2402.16801) (405k/267k steps/s; **verifier correction: the "~38× faster" Craftium claims are fabricated/conflated** — cite Craftax's verified speeds). **MP5 correction:** MP5 is [arXiv:2312.07472](https://arxiv.org/abs/2312.07472).

### 1.8 Toy envs, baselines, metrics
[Crafter (2021)](https://arxiv.org/abs/2109.06780) is the best low-compute Minecraft mirror (survival stats, crafting tech-tree, hazards, exploration); its geometric-mean **Crafter Score** over 22 achievements rewards *breadth of living competence* (**note: ~10% figures are 2021 baselines; current SOTA exceeds 20%+**). Statistics backbone: [rliable (Agarwal et al. NeurIPS 2021)](https://arxiv.org/abs/2108.13264) (IQM + bootstrap CIs). Generalization protocol: [Procgen (2019)](https://arxiv.org/abs/1912.01588). Normalization: [D4RL (2020)](https://arxiv.org/abs/2004.07219). Sequence-model advantage regime: [When should we prefer DT? (Bhargava et al. 2023)](https://arxiv.org/abs/2305.14550) — DT wins in **sparse-reward, long-horizon, low-quality-data** settings (exactly a survival env).

---

## 2. Novelty stake

Every ingredient exists separately; **the fusion does not.**

**(a) Proximity-gated / attractor action firing inside the word-embedding space (Architecture B).** *No located work* fires actions when a continuation's hidden state lands within a proximity/energy threshold of in-vocabulary trigger embeddings. All prior systems emit action tokens by argmax, use a separate continuous head, do energy-argmin over *raw* action space ([IBC](https://arxiv.org/abs/2109.00137)), or retrieve from *external* memory. Implementable on proven math: a [Modern Hopfield](https://arxiv.org/abs/2008.02217) retrieval layer (β = proximity/sharpness knob) with action triggers as stored patterns, or an [IBC/COLD](https://arxiv.org/abs/2202.11705)-style short Langevin chain. **This is the cleanest single novelty claim** — frame as a *novel combination*, not proven global novelty.

**(b) "Living"/freedom at the EMBEDDING-GEOMETRY level, not symbolic.** The intrinsic-motivation methods that make avoid-death *emergent* (empowerment, [homeostatic RL](https://elifesciences.org/articles/04811), [SAC](https://arxiv.org/abs/1801.01290), [EFE](https://pubmed.ncbi.nlm.nih.gov/25689102/)) have **never been combined with a pretrained-LLM behaviour prior**, and no system samples free behaviour from a *viable continuous subset of the manifold* with survival as a manifold-boundary property.

**(c) Scaffold-then-fade to grow a compositional action-language.** The *direction is inverted* vs the field: latent-action methods start action-free and *add* a decoder later; robotics does privileged→observation but in *raw* action space. Combining privileged-state scaffolding + a latent/in-vocab action substrate on a pretrained LLM + a measured fade schedule is an open methods slot.

**Two further untested wedges:** whether **actions obey analogy algebra** like words *under the causal inner product* (untested for actions), and whether a **fixed primitive basis composes additively** ("sentences over tokens") rather than via a discovered skill library.

---

## 3. Architecture fork recommendation

### 3.1 The hard constraint: context wall vs compressed state
- **Design 1 (Gato-style interleaved token stream)** keeps a verbatim KV cache; [Gato](https://arxiv.org/abs/2205.06175)'s 1024-token context covers only a few timesteps. **Literal token-stream autoregression cannot reach 10⁵–10⁶-step living horizons.**
- **Design 2 (recurrent latent world-state)** carries a *fixed-size* compressed state at O(1) per-step cost, indefinite horizon. [DreamerV3](https://arxiv.org/abs/2301.04104) proves a ~4096-dim RSSM sustains open-world Minecraft (diamonds from scratch).
- **Design 3 (flow within the merged manifold)** is the [Dreamer 4](https://arxiv.org/abs/2509.24527) frontier (shortcut-forcing flow-matching world model, real-time, first offline diamonds).

### 3.2 Recommendation: **Design 2/3 hybrid backbone; Design 1 only as a short emission head.**
1. **Backbone = compressed recurrent/SSM state** (RSSM à la DreamerV3, or a [Mamba-2](https://arxiv.org/abs/2312.00752) trunk) → constant per-step cost for never-resetting rollouts.
2. **Short verbatim-attention window on top** for sharp moment-to-moment recall (hybridize, per [On Memory](https://arxiv.org/abs/2512.06983)); optionally an [RMT/ARMT](https://arxiv.org/abs/2407.04841) memory-token wrapper to keep LLM machinery while breaking the wall.
3. **Action emission = a flow/continuous step or proximity-gated firing on the latent** (Design 3), reusing the pretrained LLM's autoregressive prior over the *short* window.
4. **Heed [Ni et al.](https://arxiv.org/abs/2307.03864):** emergent avoid-death is a long-horizon *credit-assignment* problem that raw context length does NOT solve — it *requires* world-model imagination / value bootstrapping, reinforcing Design 2/3 over Design 1.

### 3.3 Architecture A vs B
- **A (separate action axis)** is the de-facto choice of every working precedent, lower-risk, and *not obviously worse a priori* — [LID](https://arxiv.org/abs/2202.01771) shows the transfer benefit survives non-language encodings.
- **B (in-space trigger tokens)** is the novelty but rests on (i) [weight tying](https://arxiv.org/abs/1608.05859), (ii) **whitening / causal inner product** ([Park et al.](https://arxiv.org/abs/2311.03658)) so proximity is meaningful despite [anisotropy](https://arxiv.org/abs/1909.00512), and (iii) possibly **2-D attractor manifolds** for cyclic variables.

**Recommendation:** treat A as the **default/baseline** and B as the **research bet**, decided empirically by the §4 geometry probe *before* committing.

---

## 4. Falsifying-experiment design

The core question — *does LLM-init beat from-scratch on the same action data?* — has a near-perfect template in [Reid et al.](https://arxiv.org/abs/2201.12122), which **is your harness and baseline simultaneously**. Extend from offline single-task control to an online "living" survival env.

### 4.1 Environment ladder
- **Phase 0 — [BabyAI/MiniGrid](https://arxiv.org/abs/1810.08272)** (>3000 FPS): smoke-test the tokenization + DT/SSM harness at near-zero compute.
- **Phase 1 headline — [Crafter](https://arxiv.org/abs/2109.06780)** (1M-step budget): the only low-compute env mirroring *all* Minecraft axes; Crafter Score + **survival-time distribution** (the emergent-avoid-death signal).
- **Phase 2 statistics — [Craftax](https://arxiv.org/abs/2402.16801)** (verified 405k/267k steps/s): **10–30 seeds** for [rliable](https://arxiv.org/abs/2108.13264) IQM + bootstrap CIs.

### 4.2 Baselines (fair, matched-capacity)
Random; BC / Filtered-BC; **from-scratch Decision Transformer** (matched arch/params — primary baseline); from-scratch PPO. Plus two load-bearing controls:
- **FPT matched-statistics control:** random transformer init to the pretrained weights' per-layer mean/std, to quantify how much "transfer" is just init scale ([FPT §3.8](https://arxiv.org/abs/2103.05247)).
- **In-context / zero-finetune LLM lower bound** ([General Pattern Machines](https://arxiv.org/abs/2307.04721)).

### 4.3 Model variants
(i) **Frozen-LLM + small action adapters** (tune only IO + layernorm + action head); (ii) **LoRA**; (iii) **full finetune**; (iv) **from-scratch matched**. Add the [RT-2 co-finetuning](https://arxiv.org/abs/2307.15818) variant (mix LM data) to test forgetting.

### 4.4 Metrics
Sample-efficiency *curves* (score vs env steps, CI bands), **not** final points; **[Procgen train/test split](https://arxiv.org/abs/1912.01588)** to test whether LLM-init *narrows the OOD gap*; plus a continuous "living" metric — state-coverage entropy, trajectory diversity (DPP/DTW), time-on-viable-manifold — **pre-registered**.

### 4.5 Discriminating Architecture A vs B
Run the [LID 3-way ablation](https://arxiv.org/abs/2202.01771): (i) LLM-init actions-in-word-space (B), (ii) LLM-init separate axis (A), (iii) random-init matched, (iv) LLM-init with **scrambled obs token IDs**. If (iv) ≈ (i)/(ii), the benefit is sequence-prior not semantics → don't over-invest in word-geometry alignment.

### 4.6 Representational probe for "actions-as-directions/algebra"
1. **Pre-training feasibility (no model, cheap):** build a **log action co-occurrence ratio matrix** from demos, take top eigenvectors ([Korchinski et al.](https://arxiv.org/abs/2505.18651)), test additive action analogies (e.g. `mine_wood − have_axe + have_pickaxe ≈ mine_stone`) **against [Linzen](https://arxiv.org/pdf/1606.07736) baselines**.
2. **Post-training:** apply **whitening / causal inner product** ([Park et al.](https://arxiv.org/abs/2311.03658)) *first*, then test whether primitive action directions form a **simplex** and complex behaviours are **polytopes**.
3. **Causal confirmation:** replicate [Häon et al.](https://arxiv.org/abs/2509.00328) (project FFN activations onto the tied embedding basis to *name* action directions) + [ActAdd](https://arxiv.org/abs/2308.10248); quantify OOD steerability variance ([Tan et al.](https://arxiv.org/abs/2407.12404)).
4. **Privileged-state probe (Othello-style):** train [ITI](https://arxiv.org/abs/2306.03341)-style linear probes for health/hunger/threat during scaffold, verify causality by injection, test whether they **survive the fade**.
5. **Emergent avoid-death:** probe for a "safe/alive" direction; check whether sampling in high-projection regions yields death-avoidance with **no hard rule**.

---

## 5. Minecraft path

1. **Toy (Crafter/Craftax):** validate the embedding-geometry hypothesis, A-vs-B, and scaffold-fade where privileged state is cheap. Use **Craftax's verified GPU speed** for many-seed statistics.
2. **Engine for Minecraft proper:** **[MineRL](https://arxiv.org/abs/2101.11071)** is the proven low-level gym whose action/obs conventions [VPT](https://arxiv.org/abs/2206.11795)/[STEVE-1](https://arxiv.org/abs/2306.00937) reuse. **[MineDojo](https://arxiv.org/abs/2206.08853)** supplies the task taxonomy + internet-scale corpus + **MineCLIP** as a candidate *privileged-then-faded* reward.
3. **Data & interface:** reuse **VPT's factored native keyboard+mouse action space** (128×128 px @ 20Hz) as the primitive-action basis. Use **VPT's IDM pseudo-labeling** to manufacture privileged action labels. Discover the latent basis unsupervised via [LAPO](https://arxiv.org/abs/2312.10812)/[Genie](https://arxiv.org/abs/2402.15391)-style IDM+VQ if going Architecture-B.
4. **Initialize the low-level controller** from open VPT/STEVE-1 weights; layer the LLM-prior substrate on top; fade privileged state.
5. **SOTA to position against:** [DreamerV3](https://arxiv.org/abs/2301.04104), [Dreamer 4](https://arxiv.org/abs/2509.24527) (your Design-3 competitor), [VPT](https://arxiv.org/abs/2206.11795), [Optimus-1](https://arxiv.org/abs/2408.03615). **But report behavioural freedom/diversity/survival-time, not ObtainDiamond.** **Verifier nuance:** the precise still-novel claim is *no Minecraft-scale system uses a **language-pretrained LLM** as the low-level behaviour-emission substrate* (VPT/STEVE-1 are behaviour-emission transformers, just not language-pretrained-init).

---

## 6. Prioritised reading list

1. [Can Wikipedia Help Offline RL? (Reid et al. 2022)](https://arxiv.org/abs/2201.12122) — *your exact experiment + harness + baselines.*
2. [Pre-Trained LMs for Interactive Decision-Making / LID (Li et al. 2022)](https://arxiv.org/abs/2202.01771) — *the 3-way ablation that decides A-vs-B and whether semantics even matter.*
3. [Steering VLAs / Häon et al. (CoRL 2025)](https://arxiv.org/abs/2509.00328) — *direct proof action concepts are steerable directions in a pretrained-LLM policy.*
4. [The Linear Representation Hypothesis (Park et al. 2024)](https://arxiv.org/abs/2311.03658) — *the causal inner product you must apply before any action-algebra test.*
5. [Moto (ICCV 2025)](https://arxiv.org/abs/2412.04445) — *closest precedent: latent action tokens as an autoregressive "language."*
6. [DreamerV3 (Nature 2025)](https://arxiv.org/abs/2301.04104) — *the Design-2 reference + SOTA-from-scratch Minecraft survival.*
7. [Dreamer 4 (2025)](https://arxiv.org/abs/2509.24527) — *the Design-3 frontier + your scaffold-then-fade competitor.*
8. [VPT (2022)](https://arxiv.org/abs/2206.11795) — *the Minecraft action interface + IDM-labeling recipe.*
9. [LAPO (ICLR 2024)](https://arxiv.org/abs/2312.10812) — *discover the action basis from observation with <256 labels.*
10. [Implicit BC (2021)](https://arxiv.org/abs/2109.00137) + [Modern Hopfield (2020)](https://arxiv.org/abs/2008.02217) — *the energy/attractor math for Architecture-B firing.*
11. [Scaffolder (ICLR 2024)](https://arxiv.org/abs/2405.14853) — *near-exact scaffold-then-fade template.*
12. [Crafter (2021)](https://arxiv.org/abs/2109.06780) + [Craftax (2024)](https://arxiv.org/abs/2402.16801) + [rliable (2021)](https://arxiv.org/abs/2108.13264) — *the cheap env ladder + the statistics reviewers require.*
13. [Ni et al. (2023)](https://arxiv.org/abs/2307.03864) — *why emergent avoid-death needs world-model imagination, not long context.*
14. [Geometry of Categorical/Hierarchical Concepts (Park et al. 2024)](https://arxiv.org/abs/2406.01506) — *simplex/orthogonality predictions for a fixed primitive basis.*
15. [Christov-Moore, Juliani et al. (2025)](https://arxiv.org/abs/2510.07117) + [Homeostatic RL (2014)](https://elifesciences.org/articles/04811) — *the formal basis for emergent survival.*
16. [Generative Agents (2023)](https://arxiv.org/abs/2304.03442) + [Voyager (2023)](https://arxiv.org/abs/2305.16291) — *the foils; know exactly what you are not building.*

---

## 7. Corrections to project assumptions

- **"Actions live in word geometry (analogy algebra) is a safe bet."** Only qualified support — additive concept algebra is partly an *evaluation artifact* in raw form, **only meaningful after whitening / a causal inner product**, and **not everything is 1-D linear**. Treat as *directions-plus-magnitude that must be probed, not assumed*.
- **"A pretrained LLM's word knowledge specifically helps."** [LID](https://arxiv.org/abs/2202.01771) shows the transferable thing is largely a **sequence-modeling prior**, persisting under non-language encodings. You must *test* (not assume) that language pretraining beats any large autoregressive prior. Run the random-init and scrambled-encoding controls.
- **"Steering directions are a reliable controller."** No — they are **input-dependent and OOD-brittle**; report per-input variance.
- **"Literal Gato-style growing-token autoregression can scale to a living agent."** No — the context wall is hard. Use compressed state (§3).
- **"Long context will produce emergent survival."** No — context buys memory, **not credit assignment**. Survival needs imagination/value bootstrapping.
- **"No Minecraft system uses an LLM as a behaviour substrate."** Overstated — narrow to *language-pretrained-LLM as low-level behaviour substrate.*

**Bottom line:** initialize from a pretrained LLM but *prove* the prior helps with matched-capacity + matched-statistics controls; build the long-horizon backbone as a compressed (Design 2/3) state with a short LLM emission head, not a growing token stream; default to Architecture A while using the whitened-geometry probe to decide whether the novel Architecture-B attractor firing is warranted; ground via Scaffolder-style privileged-state-then-fade; and measure freedom/survival, not task reward.
