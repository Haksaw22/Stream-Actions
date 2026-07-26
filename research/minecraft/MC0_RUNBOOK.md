# MC-0 cluster runbook

Execute top-to-bottom on the Linux/A100 node to stand up Minecraft/VPT and land real training
shards. Each phase has exact commands and a **DONE WHEN** acceptance gate. Phases marked
**[WIRE]** need a small code edit (the live MineStudio API can't be confirmed off-cluster).

**Context.** Local prep is already green (`python -m minecraft.env_spec | vpt_actions | ingest |
_pipeline_smoke` all pass on Windows) — the data contract, adapter, dataset, substrate (Arm A+B),
and trainer are verified end-to-end *without* the env. Everything below is the intrinsically
cluster-only remainder. Rationale + risks: [../minecraft-build-plan.md](../minecraft-build-plan.md);
status table + gotchas: [README.md](README.md).

> **LEAN PATH EXECUTED on the A100 (2026-06-10).** The box has **no Docker daemon access + no sudo**
> for the account and a near-full shared disk, so the Docker/live-env phases (2–6) are blocked on admin
> actions. I ran the **no-Docker/no-sudo data+train path** instead and it works:
> **Phase 4 camera check PASSED** — `vpt_actions.quantize_camera_axis` matches VPT's `CameraQuantizer`
> (mu_law, mu=10, maxval=10, binsize=2 — VPT `ACTION_TRANSFORMER_KWARGS`) **bit-for-bit** (0 bin diff
> over ±15°). VPT's raw→env-action conversion is **vendored** (`minecraft/vpt_json.py`).
> **Phase 7 ingest WIRED + RUN** — `ingest.ingest_contractor()` pulled 3 real 7xx clips (18 000
> frames) → shards through `dataset.py`, indices in range. *ITEM_VOCAB inventory coverage = 27%*
> (the 7xx set holds many items outside the wood→diamond list — extend `ITEM_VOCAB`/`_ALIASES`).
> **Phase 8 MC-1 TRAINED on real data (A100)** — Arm A scratch: loss 13.9→**5.68** (uniform is 13.86);
> Arm B: loss 13.86→11.45 + **whitening fit on real hiddens** (`whitened=1`). GPU freed after.
> **Skipped (need admin): Docker build, GPU-render, VPT-plays, IDM (phases 2,3,5,6); MC-2 (phase 9).**

> **Cost discipline (read first).** The A100 box (`ssh <user>@<gpu-host>`, GCP A100-SXM4-40GB)
> bills per hour and hosts another user's live tmux/cursor sessions — **do not shut it down**; the
> instance is started/stopped from the GCP console. Keep the env build cached, batch the GPU work, and
> after every run confirm the GPU is freed (`nvidia-smi` shows no stray python). The minerl Gradle
> build (Phase 2) is the #1 time sink — expect several iterations.

---

## Phase 0 — connect + sync code  (no GPU)
```bash
# (manual) start the GCP A100 instance from the console first.
ssh <user>@<gpu-host>
source ~/miniconda3/etc/profile.d/conda.sh && conda activate vlm
# sync this repo from the dev box (run the tar/scp on the dev box; exclude heavy dirs):
#   tar czf /tmp/x.tgz --exclude=.git --exclude=data --exclude=checkpoints --exclude=logs \
#       --exclude=__pycache__ . && scp /tmp/x.tgz <user>@<gpu-host>:~/ \
#       && ssh <user>@<gpu-host> "tar xzf ~/x.tgz -C ~/vlm"
cd ~/vlm && python -m minecraft._pipeline_smoke   # sanity: local pipeline green on the box too
```
**DONE WHEN** `_pipeline_smoke` prints `MC local pipeline smoke OK` on the cluster.

## Phase 1 — mirror VPT assets FIRST  (no GPU; unmaintained single-point-of-failure URLs)
```bash
bash scripts/mc_fetch_assets.sh ~/vpt_assets        # models + IDM + the 7xx contractor index
gdown --folder <STEVE-1 drive folder>               # optional STEVE-1 (not curl-able)
cat ~/vpt_assets/SHA256SUMS
```
**DONE WHEN** `foundation-model-2x.weights`, `2x.model`, `4x_idm.weights`, `4x_idm.model`, and
`all_7xx_Apr_6.json` are present + checksummed. If any 404s, confirm the filename against the VPT
README (`github.com/openai/Video-Pre-Training`) before proceeding.

## Phase 2 — build the env image  (GPU; the fragile one)
```bash
docker build -t vlm-mc:0 -f minecraft/Dockerfile .  # first run compiles the Java client via Gradle
```
Knobs if it fails (edit `minecraft/Dockerfile` ARGs, rebuild): `JDK 8 EXACTLY` (assert line already
in the Dockerfile); `MINERL_REF=v1.0.2` from **git not PyPI**; uncomment + pin the `minestudio`
install per `craftjarvis.github.io/MineStudio`; if EGL render fails, switch `BASE` to the
VirtualGL/EGL desktop lineage (`ehfd/nvidia-egl-desktop`). If the OpenAI VPT *agent* (torch==1.9)
is needed rather than MineStudio's reimpl, build a **separate py3.9 image** (don't downgrade vlm/).
**DONE WHEN** `docker run --gpus all -it vlm-mc:0 bash` lands a shell with `java -version` → `1.8.x`
and `python -c "import minerl"` succeeds.

## Phase 3 — prove GPU rendering  (GPU; catches the silent CPU fallback)
```bash
docker run --gpus all -it vlm-mc:0 bash
vglrun glxspheres64        # inside the container
```
**DONE WHEN** the renderer string reports an **NVIDIA** GPU, **not** `llvmpipe`. (Plain xvfb silently
falls back to CPU = 2–3× slower and looks "working" — this gate is non-negotiable.)

## Phase 4 — **[WIRE]** stand up the env + assert the action round-trip  (GPU)
Edit [env.py](env.py) `_lazy_make()` (`# TODO[MC-0]`) to the confirmed constructor — prefer
MineStudio's `MinecraftSim(obs_size=(128,128), **kwargs)`, else `HumanSurvival(...).make()` — and
confirm `_downsample` matches VPT's `cv2.INTER_AREA` 360×640→128×128. Then:
```bash
python - <<'PY'
from minecraft.env import MinecraftEnv
from minecraft.env_spec import NUM_BUTTONS, NUM_CAMERA
e = MinecraftEnv(); o = e.reset()
assert o["image"].shape == (128,128,3)
o2,r,d,info = e.step(0, 60)                 # noop buttons + center camera round-trips
print("env OK:", o2["image"].shape, "priv keys:", list(o2["privileged_raw"]))
PY
```
Also assert our adapter equals VPT's mapping on **real** frames (the camera mu-law param that local
tests can't confirm): decode a few env actions through `vpt_actions.minerl_action_to_indices` and
compare against VPT `lib/action_mapping.py` + `lib/actions.py` (`camera_mu=10` at runtime, NOT the
lib default 5). **DONE WHEN** env builds at 640×360@20 FPS, a step round-trips an `env_spec` action,
and `vpt_actions` ↔ VPT agrees on a frame batch.

## Phase 5 — pretrained VPT plays  (GPU; proves weights + env agree)
Load `foundation-model-2x` (`2x.model` + `.weights`) and roll out in the live env.
**DONE WHEN** the agent **visibly plays** in real time (record a short clip / watch the obs stream).

## Phase 6 — IDM relabels a sample  (GPU)
Run `4x_idm` on one contractor `.mp4`; spot-check the predicted actions against the paired `.jsonl`.
**DONE WHEN** IDM actions match the `.jsonl` on a spot check (needed only for web video w/o actions).

## Phase 7 — **[WIRE]** ingest a contractor slice  (mostly CPU)
Write `ingest.ingest(source)` (`# TODO[MC-0]`) driving the verified transforms
(`encode_privileged`, `action_to_indices`, `write_shard`) over the 7xx data. **Before writing
shards, reconcile `ITEM_VOCAB`:** log the fraction of inventory mass that `_canon()` drops as
out-of-vocab on a real slice; extend `ITEM_VOCAB`/`_ALIASES` in [ingest.py](ingest.py) until
coverage is acceptable.
```bash
python -c "from minecraft.ingest import ingest; ingest('~/vpt_assets/all_7xx_Apr_6.json')"  # after wiring
python -c "from minecraft.dataset import MCSequenceDataset as D; ds=D('data/mc'); \
print('windows', len(ds), 'priv_dim', ds.privileged_dim); ds[0]"   # loads + indices in range
```
**DONE WHEN** ≥1 shard set (50–200 h) loads through `dataset.py` with `buttons_index∈[0,8641)`,
`camera_index∈[0,121)`, and ITEM_VOCAB coverage logged.

## Phase 8 — MC-1: train the substrate on real shards  (GPU)
```bash
python -c "from minecraft.substrate import MCConfig; from minecraft.train_mc import train_mc, MCTrainConfig; \
train_mc(MCConfig(arm='A', init='scratch'), MCTrainConfig(data_dir='data/mc'))"
# repeat arm='B' (whitening is fit automatically post-train, before the ckpt); add init='gpt2' for the transfer arm.
```
**DONE WHEN** training runs on real data, loss decreases, a checkpoint saves, and for Arm B the log
prints `fit Arm-B whitening ... head.whitened=1`. (Ration the A100: short runs first.)

## Phase 9 — MC-2: the item-6 probe on real VPT primitives  (GPU; the headline)
Port the partial-observability emergence probe (`proto/recurrent_probe.py` logic) onto the trained
MC substrate: does the thin `use` primitive's context-dependent meaning (place/eat/attack/open by
inferred context) emerge in the recurrent state — decodable from the belief, **not** from the current
obs — the way item 6 showed on the toy? Report **freedom/diversity/survival**, not task success.
**DONE WHEN** the probe yields a real-VPT analogue of the item-6 result (or an honest null).

## Phase 10 — cost hygiene  (every time)
```bash
nvidia-smi          # confirm no stray python holding the GPU
```
Snapshot the working image + the exact `minerl`/MineStudio commits; re-checksum assets. Then the
instance is safe to stop.

---

## Definition of Done (acceptance gate — mirrors README)
- [ ] GPU render confirmed (Phase 3: NVIDIA, not llvmpipe)
- [ ] Env builds at 640×360, 20 FPS; a step round-trips an `env_spec` action (Phase 4)
- [ ] A pretrained VPT agent visibly plays real-time (Phase 5)
- [ ] 4× IDM relabels a sample `.mp4`; matches the paired `.jsonl` (Phase 6)
- [ ] ≥1 shard set (50–200 h) loads through `dataset.py`, indices in range (Phase 7)
- [ ] `python -m minecraft._pipeline_smoke` green on the cluster too (Phase 0)
- [ ] Working image + exact minerl/MineStudio commits snapshotted, assets checksummed (Phase 10)

## Failure-mode quick reference
- **Gradle/MCP-Reborn build fails** → JDK must be 1.8.x; minerl from git not PyPI; iterate the
  Dockerfile version ARGs against MineStudio's docs.
- **Renderer is `llvmpipe`** → not using the GPU; fix VirtualGL/EGL base + `vglrun`.
- **Decoded camera deltas don't match pretrained weights** → `camera_mu=10` (runtime), not 5.
- **Obs is 360×640 not 128×128** → that's expected; 128×128 is the *policy* input, downsample in code.
- **`reset()`/`step()` arity error** → minerl is legacy 4-tuple gym; `env.py` already defends this.
- **Inventory items silently zero in privileged** → ITEM_VOCAB/key mismatch; reconcile in Phase 7.
