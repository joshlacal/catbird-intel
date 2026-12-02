#!/usr/bin/env bash
# Immutable release + Doppler systemd rollout for catbird-intel S17 rev 7 onboarding hygiene,
# boutique scene rescues, 3/6 lineup defaults, hardened nightly signals, and 7 canonical Topic Lenses.
#
# Usage:
#   ./ops/deploy-onboarding-hygiene-topics-20261201.sh              # dry-run plan preview
#   ./ops/deploy-onboarding-hygiene-topics-20261201.sh --apply      # stage, build signals, install drop-ins & restart on netcup
#
# 1-file Rollback (leaves /var/lib/catbird-intel/onboarding-20261122/ and e2925e18 untouched):
#   ssh netcup 'sudo rm -f /etc/systemd/system/catbird-intel-api.service.d/70-hygiene-topics-20261202.conf \
#     /etc/systemd/system/catbird-intel-signals.service.d/60-release-20261202-hygiene.conf && \
#     sudo systemctl daemon-reload && sudo systemctl restart catbird-intel-api.service'
set -euo pipefail

APPLY=0
if [[ "${1:-}" == "--apply" ]]; then
  APPLY=1
elif [[ -n "${1:-}" && "${1:-}" != "--dry-run" ]]; then
  echo "Usage: $0 [--dry-run|--apply]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${NETCUP_HOST:-netcup}"
LAKE_DIR="${LAKE_S17_DIR:-$HOME/catbird-lake-local/s17-picker-v1-20261030}"
BUNDLE_LOCAL="$LAKE_DIR/intel_serving_v2.candidate-20261201.json"
POOL_LOCAL="$LAKE_DIR/intel_onboarding_pool_v1.candidate-20261201.json"

for f in "$BUNDLE_LOCAL" "$POOL_LOCAL"; do
  [[ -s "$f" ]] || { echo "missing local candidate artifact: $f" >&2; exit 1; }
done

SHORTSHA="${RELEASE_SHA:-$(cd "$REPO_ROOT" && (jj log -r 'agy/intel-hygiene-topics-20261201' --no-graph -T 'commit_id.short(8)' 2>/dev/null || jj log -r '@-' --no-graph -T 'commit_id.short(8)'))}"
if [[ ! "$SHORTSHA" =~ ^[0-9a-f]{8,40}$ ]]; then
  echo "invalid release commit SHA" >&2
  exit 1
fi

RELEASE_ID="${SHORTSHA}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
REL_DIR="/home/josh/releases/intel-hygiene-topics-20261202-${RELEASE_ID}"
SERVING_DIR="/var/lib/catbird-intel/onboarding-20261202-${RELEASE_ID}"
BUNDLE_REMOTE="$SERVING_DIR/intel_serving_v2.candidate-20261201.json"
POOL_REMOTE="$SERVING_DIR/intel_onboarding_pool_v1.candidate-20261201.json"
SIGNALS_REMOTE="$SERVING_DIR/intel_onboarding_signals_v1.json"
SIG_CONF="/etc/systemd/system/catbird-intel-signals.service.d/60-release-20261202-hygiene.conf"
API_CONF="/etc/systemd/system/catbird-intel-api.service.d/70-hygiene-topics-20261202.conf"

echo "[deploy-plan] host=$HOST release=$REL_DIR serving=$SERVING_DIR apply=$APPLY"
if [[ "$APPLY" -eq 0 ]]; then
  echo "[dry-run] Would stage $REL_DIR, upload candidate bundle+pool to $SERVING_DIR, build $SIGNALS_REMOTE, and write $SIG_CONF + $API_CONF."
  exit 0
fi

# a. Stage immutable code release on netcup & install frozen dependencies
ssh "$HOST" "mkdir '$REL_DIR' '$SERVING_DIR' && mkdir '$REL_DIR/graph'"
rsync -az \
  "$REPO_ROOT/package.json" \
  "$REPO_ROOT/bun.lock" \
  "$REPO_ROOT/bunfig.toml" \
  "$REPO_ROOT/tsconfig.json" \
  "$REPO_ROOT/pyproject.toml" \
  "$REPO_ROOT/README.md" \
  "$REPO_ROOT/src" \
  "$REPO_ROOT/test" \
  "$REPO_ROOT/sql" \
  "$REPO_ROOT/ops" \
  "$HOST:$REL_DIR/"
rsync -az --exclude='__pycache__' --exclude='*.pyc' \
  "$REPO_ROOT/graph/s16_s17" \
  "$REPO_ROOT/graph/s6picker" \
  "$HOST:$REL_DIR/graph/"

ssh "$HOST" "cd '$REL_DIR' && /home/josh/.bun/bin/bun install --frozen-lockfile && chmod +x ops/*.sh"

# b. Upload candidate artifacts to this attempt's unselected serving directory.
rsync -az "$BUNDLE_LOCAL" "$POOL_LOCAL" "$HOST:$SERVING_DIR/"
ssh "$HOST" "chmod 644 '$BUNDLE_REMOTE' '$POOL_REMOTE'"

# c. Run hardened signals builder against new pool & install nightly catbird-intel-signals drop-in
ssh "$HOST" "SIGNALS_SERVING_DIR='$SERVING_DIR' \
  SIGNALS_POOL='$POOL_REMOTE' \
  SIGNALS_OUT='$SIGNALS_REMOTE' \
  SIGNALS_BUILDER='$REL_DIR/graph/s16_s17/build_onboarding_signals.py' \
  '$REL_DIR/ops/build-onboarding-signals-nightly.sh'"

ssh "$HOST" "sudo mkdir -p /etc/systemd/system/catbird-intel-signals.service.d && sudo tee '$SIG_CONF' >/dev/null" <<EOF
[Service]
# 2026-12-02: hardened nightly signals (${SHORTSHA}) over onboarding-20261202 pool.
# Rollback: delete this file and run sudo systemctl daemon-reload.
Environment=SIGNALS_SERVING_DIR=${SERVING_DIR}
Environment=SIGNALS_POOL=${POOL_REMOTE}
Environment=SIGNALS_OUT=${SIGNALS_REMOTE}
Environment=SIGNALS_BUILDER=${REL_DIR}/graph/s16_s17/build_onboarding_signals.py
ExecStart=
ExecStart=${REL_DIR}/ops/build-onboarding-signals-nightly.sh
EOF

# d. Install Doppler-preserving catbird-intel-api drop-in & restart service
ssh "$HOST" "sudo mkdir -p /etc/systemd/system/catbird-intel-api.service.d && sudo tee '$API_CONF' >/dev/null" <<EOF
[Service]
# 2026-12-02: S17 rev 7 boutique rescues + 3/6 lineup defaults + Topic Lenses + hardened signals (${SHORTSHA}).
# Keeps /var/lib/catbird-intel/onboarding-20261122 and e2925e18 intact.
# Rollback: delete this file, daemon-reload, restart catbird-intel-api.service.
WorkingDirectory=${REL_DIR}
EnvironmentFile=
ExecStart=
ExecStart=/usr/bin/doppler run --project catbird-intel --config prd -- /home/josh/.bun/bin/bun run ${REL_DIR}/src/api.ts
Environment=INTEL_SERVING_BUNDLE_PATH=${BUNDLE_REMOTE}
Environment=INTEL_ONBOARDING_ENGINE=live
Environment=INTEL_ONBOARDING_POOL_PATH=${POOL_REMOTE}
Environment=INTEL_ONBOARDING_SIGNALS_PATH=${SIGNALS_REMOTE}
Environment=INTEL_ONBOARDING_LINEUP_DEFAULT=3
Environment=INTEL_ONBOARDING_LINEUP_BOOSTED=6
EOF

ssh "$HOST" '
set -euo pipefail
sudo systemctl daemon-reload
sudo systemctl restart catbird-intel-api.service
for _ in $(seq 60); do
  curl -sf http://127.0.0.1:3210/health >/dev/null && break
  sleep 1
done
systemctl is-active catbird-intel-api.service
curl -sf http://127.0.0.1:3210/health | python3 -c "
import json, sys
d = json.load(sys.stdin)
keys = [
    \"s17_catalog_version\",
    \"s17_communities\",
    \"s17_scenes\",
    \"onboarding_engine\",
    \"onboarding_pool_version\",
    \"onboarding_pool_skipped\",
    \"onboarding_signals_accounts\",
    \"onboarding_signals_error\",
]
print(json.dumps({k: d.get(k) for k in keys}, indent=2))
assert d.get(\"s17_catalog_version\") == \"s17_rev7_intel_v2_20261201\", d
assert d.get(\"onboarding_pool_skipped\") is None, d
assert d.get(\"onboarding_signals_error\") is None, d
assert int(d.get(\"onboarding_signals_accounts\") or 0) > 0, d
"
'
