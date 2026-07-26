# MC-0 — Minecraft/VPT infrastructure

Stand up the VPT action space on a **Linux GPU node**, reproduce a VPT rollout, and land
contractor data in our shard format. Full rationale + risks: [../minecraft-build-plan.md](../minecraft-build-plan.md).

> **Do not build on Windows.** The minerl/MCP-Reborn Gradle build is broken on native
> Windows. Windows is code-only + the `--no-env` smoke loop. All Minecraft execution is
> on the Linux cluster (or WSL2 Ubuntu if unavoidable).

## What's here
| File | Status |
|---|---|
| `env_spec.py` | **Done + tested** — verified obs/action contract (8641 buttons, 121 camera, mu=10, 360×640→128×128). Inventory action (8640) now round-trips both ways (was a latent asymmetry). `python -m minecraft.env_spec`. |
| `vpt_actions.py` | **Done + tested** — minerl dict ↔ env_spec indices; button factorization exact, camera mu-law self-consistent (assert vs VPT on real frames at MC-0). |
| `ingest.py` | **`ITEM_VOCAB` set + local self-test green** (`python -m minecraft.ingest`): 32-item wood→diamond progression, `minecraft:`/wood-alias key normalization, log1p counts, privileged_dim=40, shard write/reload. **MC-0 left:** reconcile vocab strings vs real `.jsonl` keys + write `ingest(source)`. |
| `_pipeline_smoke.py` | **Done** — full LOCAL pipeline green on Windows: synthetic shards → `dataset` → `MCRecurrentSubstrate` (Arm A+B, whitening fit) → BC train+save. `python -m minecraft._pipeline_smoke`. Proves everything except the env itself. |
| `Dockerfile` | Best-effort, **not yet built** — JDK8 + minerl@v1.0.2 + MineStudio. Expect iteration. |
| `env.py` | Skeleton — MineStudio/minerl wrapper; `# TODO[MC-0]` marks the live API calls (cluster-only — cannot run on Windows). |
| `../scripts/mc_fetch_assets.sh` | **Done** — mirror+checksum VPT model/IDM weights (URLs verified live 2026-06-07). |

**Local prep (off-cluster) is DONE** — all of the above run green on the Windows dev box. The remaining MC-0 work is intrinsically cluster-only (GPU render + live MineStudio env + real contractor data), gated on an A100 spin-up.

## Setup recipe (Linux GPU)
> **Run [MC0_RUNBOOK.md](MC0_RUNBOOK.md) top-to-bottom** — the exact ordered command sequence with
> per-phase acceptance gates and the `[WIRE]` code edits. The summary below is the gist.

1. **Build image:** `docker build -t vlm-mc:0 -f minecraft/Dockerfile .` (the minerl Gradle compile is the #1 failure point; iterate the version ARGs against MineStudio's docs).
2. **Mirror assets:** `bash scripts/mc_fetch_assets.sh /cluster/vpt_assets` — confirm the contractor index filenames against the VPT README; mirror STEVE-1 from Drive via `gdown`.
3. **Wire `env.py`** (`# TODO[MC-0]`): the `HumanSurvival(...).make()` / `MinecraftSim(...)` constructor, the action-dict mapping, and the 128×128 resize — then assert round-trip vs VPT's `lib/action_mapping.py`.
4. **Wire `ingest.py`** (`# TODO[MC-0]`): fix `ITEM_VOCAB`, the privileged encoding, and `action_to_indices`; ingest a 50–200 hr 7xx slice.

## Definition of Done (the checks that prove MC-0 works)
- [ ] **GPU render confirmed:** `vglrun glxspheres64` reports an **NVIDIA** renderer, *not* `llvmpipe`. (Plain xvfb silently falls back to CPU = 2–3× slower and looks "working".)
- [ ] Env builds at **640×360, 20 FPS**; a step round-trips an `env_spec` action.
- [ ] **A pretrained VPT agent visibly plays** real-time (foundation-model-2x).
- [ ] **4x IDM** relabels a sample contractor `.mp4`; actions match the paired `.jsonl` on a spot check.
- [ ] ≥1 converted shard set (50–200 hr) **loads through the adapted `dataset.py`**, indices in `[0,8641)`/`[0,121)`.
- [ ] `python scripts/run_step1.py smoke --no-env` runs the new model skeleton on Windows.
- [ ] The **working image + exact minerl/MineStudio commits are snapshotted**, assets checksummed.

## Known gotchas (from the verified plan)
- **JDK 8 exactly** (`java -version` → 1.8.x); 11/17 fail the build.
- **minerl from git, not PyPI** (PyPI top is the stale 0.4.4 — wrong action space).
- **`camera_mu = 10`** at runtime (agent.py), not the `lib/actions.py` default of 5, or decoded camera deltas won't match pretrained weights.
- The env outputs **360×640**; 128×128 is the *policy* input — downsample in code, don't reconfigure the env.
- minerl is **legacy 4-tuple gym** (`obs, reward, done, info`) — the wrapper's unpack helpers already defend this.
