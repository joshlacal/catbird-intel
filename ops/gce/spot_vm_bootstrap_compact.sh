#!/usr/bin/env bash
# Spot VM bootstrap/runner for Wave 1 & Wave 2 of all-extract-20261024 compaction -> Drive.
#
# Intended VM shape: us-west1-b n2d-standard-8 Spot (8 vCPU, 32 GiB RAM, 100 GB pd-balanced)
# with --max-run-duration=8h --instance-termination-action=DELETE.
#
# Prerequisites staged on the VM before invoking (or passed via env):
#   DRIVE_OAUTH_JSON   Path to narrow drive.file OAuth JSON (mode 0600, never stored in GCS)
#   WORK_DIR           Local scratch dir (default /var/tmp/catbird-compact)
#   STATE_GCS_URI      Durable GCS checkpoint URI for SQLite journal across waves/preemptions
#
# Safety:
#   - Never deletes any GCS source object.
#   - Syncs SQLite journal back to GCS on exit (including SIGTERM / Spot preemption).
#   - Exits cleanly when 730 GB / 24h rolling Drive quota cap is hit.
set -euo pipefail

PROJECT="${GCP_PROJECT:-catbird-436600}"
BUCKET="${GCS_BUCKET:-catbird-436600-jetstream-buffer-20261020}"
GCS_PREFIX="${GCS_PREFIX:-derived/all-extract-20261024}"
WORK_DIR="${WORK_DIR:-/var/tmp/catbird-compact}"
DRIVE_OAUTH_JSON="${DRIVE_OAUTH_JSON:-$HOME/.config/catbird-intel/drive-oauth.json}"
STATE_GCS_URI="${STATE_GCS_URI:-gs://${BUCKET}/control/all-extract-compact-state/migration_state.sqlite}"
RECEIPT_GCS_URI="${RECEIPT_GCS_URI:-gs://${BUCKET}/control/all-extract-compact-state/migration-complete-receipt.json}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_POWEROFF="${AUTO_POWEROFF:-0}"

if [ ! -f "$DRIVE_OAUTH_JSON" ]; then
  echo "ERROR: DRIVE_OAUTH_JSON not found at $DRIVE_OAUTH_JSON" >&2
  exit 2
fi

mkdir -p "$WORK_DIR"

# 1. Install uv + isolated venv with pyarrow & google-cloud-storage (idempotent)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# 2. Fetch manifest.tsv and any existing checkpoint SQLite from previous Wave/preemption
if [ ! -f "$WORK_DIR/manifest.tsv" ]; then
  gcloud storage cp --project="$PROJECT" --quiet \
    "gs://${BUCKET}/${GCS_PREFIX}/manifest.tsv" "$WORK_DIR/manifest.tsv"
fi

gcloud storage cp --project="$PROJECT" --quiet \
  "$STATE_GCS_URI" "$WORK_DIR/migration_state.sqlite" 2>/dev/null || true

sync_checkpoint() {
  if [ -f "$WORK_DIR/migration_state.sqlite" ]; then
    gcloud storage cp --project="$PROJECT" --quiet \
      "$WORK_DIR/migration_state.sqlite" "$STATE_GCS_URI" || true
  fi
  if [ -f "$WORK_DIR/migration-complete-receipt.json" ]; then
    gcloud storage cp --project="$PROJECT" --quiet \
      "$WORK_DIR/migration-complete-receipt.json" "$RECEIPT_GCS_URI" || true
  fi
}
trap sync_checkpoint EXIT

# 3. Run compaction + resumable Drive upload (bounded to 730 GB / 24h rolling window,
#    syncing crash-consistent SQLite quota/progress checkpoints to GCS every 5 shards)
uv run --with pyarrow --with google-cloud-storage python3 \
  "$SCRIPT_DIR/compact_and_upload_all_extract.py" \
  --manifest "$WORK_DIR/manifest.tsv" \
  --bucket "$BUCKET" \
  --gcs-prefix "$GCS_PREFIX" \
  --project "$PROJECT" \
  --work-dir "$WORK_DIR" \
  --oauth "$DRIVE_OAUTH_JSON" \
  --checkpoint-gcs-uri "$STATE_GCS_URI" \
  --checkpoint-every-shards "${CHECKPOINT_EVERY_SHARDS:-5}" \
  --compression-level 6 \
  --download-workers 16 \
  "$@"

sync_checkpoint

if [ "$AUTO_POWEROFF" = "1" ]; then
  sudo poweroff
fi
