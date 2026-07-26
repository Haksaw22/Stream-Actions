#!/usr/bin/env bash
# Mirror + checksum the VPT assets to cluster storage (they are single points of
# failure: unmaintained since 2022, hosted on Azure blob / Google Drive).
# Model/IDM URLs were HTTP-206 LIVE on 2026-06-07. Run this in MC-0, FIRST.
#
#   bash scripts/mc_fetch_assets.sh /path/to/cluster/vpt_assets
#
# Produces <dest>/SHA256SUMS. Re-run is idempotent (skips existing, re-verifies).
set -euo pipefail

DEST="${1:-vpt_assets}"
BASE="https://openaipublic.blob.core.windows.net/minecraft-rl"
mkdir -p "$DEST"

# --- model + IDM weights (URLs VERIFIED 2026-06-07) ---
MODEL_URLS=(
  "$BASE/models/foundation-model-2x.weights"
  "$BASE/models/2x.model"
  "$BASE/models/rl-from-foundation-2x.weights"
  "$BASE/idm/4x_idm.weights"
  "$BASE/idm/4x_idm.model"
)

# --- contractor demonstration indices (JSON lists of per-clip mp4+jsonl URLs) ---
# NOTE: exact date-suffixed filenames must be CONFIRMED against the VPT README
# (github.com/openai/Video-Pre-Training). 7xx (early game) is the smallest/most
# relevant; start there. Script tolerates 404s and reports them.
INDEX_URLS=(
  "$BASE/snapshots/all_7xx_Apr_6.json"
  # "$BASE/snapshots/all_6xx_Jun_29.json"
  # "$BASE/snapshots/all_8xx_Jun_29.json"
  # "$BASE/snapshots/all_9xx_Jun_29.json"
  # "$BASE/snapshots/all_10xx_Jun_29.json"
)

dl() {
  local url="$1" out="$DEST/$(basename "$1")"
  if [[ -f "$out" ]]; then echo "  skip (exists): $(basename "$out")"; return 0; fi
  local code; code=$(curl -sIL -o /dev/null -w '%{http_code}' "$url" || echo 000)
  if [[ "$code" != "200" && "$code" != "206" ]]; then
    echo "  !! $code  $url  (confirm URL/filename)"; return 1
  fi
  echo "  get ($code): $(basename "$out")"
  curl -fL --retry 3 -o "$out" "$url"
}

echo "== VPT models/IDM -> $DEST =="
fail=0
for u in "${MODEL_URLS[@]}"; do dl "$u" || fail=1; done
echo "== contractor indices =="
for u in "${INDEX_URLS[@]}"; do dl "$u" || fail=1; done

echo "== checksums =="
( cd "$DEST" && sha256sum ./* > SHA256SUMS 2>/dev/null || shasum -a 256 ./* > SHA256SUMS )
cat "$DEST/SHA256SUMS"

cat <<'NOTE'

STEVE-1 weights are on Google Drive (not curl-able) -- mirror separately:
  pip install gdown && gdown --folder <STEVE-1 drive folder>   # see Shalev-Lifshitz/STEVE-1 README
Then: sum the chosen contractor index JSON before provisioning disk (per-subset GB is unpublished).
NOTE
[[ $fail -eq 0 ]] && echo "OK" || { echo "Some URLs failed — confirm filenames against the VPT README."; exit 1; }
