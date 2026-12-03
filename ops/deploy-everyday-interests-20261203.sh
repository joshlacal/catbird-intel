#!/usr/bin/env bash
# Everyday-interest groups (Home & Garden, Baking Cooking & Crafts, Cozy TV & holiday movies) on top of
# S17 rev 7. Two separate steps so the groups can be reviewed before production changes:
#
#   ./ops/deploy-everyday-interests-20261203.sh                       # plan only
#   ./ops/deploy-everyday-interests-20261203.sh --stage               # backup + stage + signals + smoke on :3298
#   ./ops/deploy-everyday-interests-20261203.sh --activate <RELEASE>  # drop-ins + restart (after review)
#
# --stage never touches the running service: it backs up the live catalog, pool, signals and unit
# drop-ins to /var/lib/catbird-intel/backups/, uploads an immutable release and a new serving dir,
# builds nightly signals for the new pool, then runs a throwaway API on 127.0.0.1:3298 and queries it.
#
# Rollback after --activate (the 70-hygiene-topics drop-ins and their data stay in place):
#   ssh netcup 'sudo rm -f /etc/systemd/system/catbird-intel-api.service.d/80-everyday-20261203.conf \
#     /etc/systemd/system/catbird-intel-signals.service.d/80-everyday-20261203.conf && \
#     sudo systemctl daemon-reload && sudo systemctl restart catbird-intel-api.service'
set -euo pipefail

MODE="${1:-plan}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${NETCUP_HOST:-netcup}"
ARTIFACT_DIR="${EVERYDAY_ARTIFACT_DIR:-$HOME/catbird-lake-local/everyday-20261203}"
BUNDLE_LOCAL="$ARTIFACT_DIR/intel_serving_v2.everyday-20261203.json"
POOL_LOCAL="$ARTIFACT_DIR/intel_onboarding_pool_v1.everyday-20261203.json"
LIVE_DATA="/var/lib/catbird-intel/onboarding-20261202"
API_CONF="/etc/systemd/system/catbird-intel-api.service.d/80-everyday-20261203.conf"
SIG_CONF="/etc/systemd/system/catbird-intel-signals.service.d/80-everyday-20261203.conf"
SMOKE_QUERIES=(hallmark "christmas movies" chickens "backyard chickens" "interior decorating" "home decor"
  homemaking gardening "vegetable garden" quilting knitting baking "british mysteries" "soap operas")

paths_for() {
  REL_DIR="/home/josh/releases/intel-everyday-20261203-$1"
  SERVING_DIR="/var/lib/catbird-intel/onboarding-20261203-$1"
  BUNDLE_REMOTE="$SERVING_DIR/intel_serving_v2.everyday-20261203.json"
  POOL_REMOTE="$SERVING_DIR/intel_onboarding_pool_v1.everyday-20261203.json"
  SIGNALS_REMOTE="$SERVING_DIR/intel_onboarding_signals_v1.json"
}

case "$MODE" in
plan)
  echo "[plan] --stage: backup $LIVE_DATA + drop-ins, upload release and $BUNDLE_LOCAL + $POOL_LOCAL,"
  echo "       build signals, smoke on 127.0.0.1:3298. --activate <RELEASE>: write $API_CONF + $SIG_CONF, restart."
  ;;

--stage)
  for f in "$BUNDLE_LOCAL" "$POOL_LOCAL"; do
    [[ -s "$f" ]] || { echo "missing local artifact: $f" >&2; exit 1; }
  done
  SHORTSHA="${RELEASE_SHA:-$(cd "$REPO_ROOT" && jj log -r '@-' --no-graph -T 'commit_id.short(8)')}"
  [[ "$SHORTSHA" =~ ^[0-9a-f]{8,40}$ ]] || { echo "invalid release commit SHA" >&2; exit 1; }
  RELEASE="${SHORTSHA}-$(date -u +%Y%m%dT%H%M%SZ)"
  paths_for "$RELEASE"
  echo "[stage] release=$RELEASE"

  # a. Backup of everything production serves from today, before anything new lands.
  ssh "$HOST" "set -euo pipefail
    sudo mkdir -p /var/lib/catbird-intel/backups
    B=/var/lib/catbird-intel/backups/pre-everyday-$RELEASE.tar.gz
    sudo tar -czf \$B '$LIVE_DATA' /etc/systemd/system/catbird-intel-api.service.d \
      /etc/systemd/system/catbird-intel-signals.service.d \$(readlink -f /proc/\$(systemctl show -p MainPID --value catbird-intel-api.service)/cwd)/src
    sudo chown josh:josh \$B && ls -la \$B && sha256sum \$B"

  # b. Immutable code release with frozen dependencies.
  ssh "$HOST" "mkdir '$REL_DIR' '$SERVING_DIR' '$REL_DIR/graph'"
  rsync -az "$REPO_ROOT/package.json" "$REPO_ROOT/bun.lock" "$REPO_ROOT/bunfig.toml" "$REPO_ROOT/tsconfig.json" \
    "$REPO_ROOT/pyproject.toml" "$REPO_ROOT/README.md" "$REPO_ROOT/src" "$REPO_ROOT/test" "$REPO_ROOT/sql" \
    "$REPO_ROOT/ops" "$HOST:$REL_DIR/"
  rsync -az --exclude='__pycache__' --exclude='*.pyc' \
    "$REPO_ROOT/graph/s16_s17" "$REPO_ROOT/graph/s6picker" "$REPO_ROOT/graph/everyday" "$HOST:$REL_DIR/graph/"
  ssh "$HOST" "cd '$REL_DIR' && /home/josh/.bun/bin/bun install --frozen-lockfile >/dev/null && chmod +x ops/*.sh"

  # c. Serving artifacts and signals for the new pool (the live signals file is not modified).
  rsync -az "$BUNDLE_LOCAL" "$POOL_LOCAL" "$HOST:$SERVING_DIR/"
  ssh "$HOST" "chmod 644 '$BUNDLE_REMOTE' '$POOL_REMOTE' && SIGNALS_SERVING_DIR='$SERVING_DIR' \
    SIGNALS_POOL='$POOL_REMOTE' SIGNALS_OUT='$SIGNALS_REMOTE' \
    SIGNALS_BUILDER='$REL_DIR/graph/s16_s17/build_onboarding_signals.py' \
    '$REL_DIR/ops/build-onboarding-signals-nightly.sh' >/dev/null && ls -la '$SERVING_DIR'"

  # d. Throwaway API on :3298 with the production Doppler config; query it, then stop it.
  QS=""
  for q in "${SMOKE_QUERIES[@]}"; do QS+="$(printf '%q ' "$q")"; done
  ssh "$HOST" "set -euo pipefail
    cd '$REL_DIR'
    INTEL_SERVING_BUNDLE_PATH='$BUNDLE_REMOTE' INTEL_ONBOARDING_ENGINE=live \
    INTEL_ONBOARDING_POOL_PATH='$POOL_REMOTE' INTEL_ONBOARDING_SIGNALS_PATH='$SIGNALS_REMOTE' \
    INTEL_ONBOARDING_LINEUP_DEFAULT=3 INTEL_ONBOARDING_LINEUP_BOOSTED=6 INTEL_REQUIRE_AUTH=0 PORT=3298 \
      nohup /usr/bin/doppler run --project catbird-intel --config prd --preserve-env -- \
      /home/josh/.bun/bin/bun run '$REL_DIR/src/api.ts' > /tmp/intel-everyday-smoke.log 2>&1 &
    PID=\$!
    trap 'kill \$PID 2>/dev/null || true' EXIT
    for _ in \$(seq 90); do curl -fsS 127.0.0.1:3298/health >/dev/null 2>&1 && break; sleep 1; done
    curl -fsS 127.0.0.1:3298/health | head -c 800; echo
    for q in $QS; do
      printf '\n-- %s\n' \"\$q\"
      curl -fsS \"127.0.0.1:3298/xrpc/blue.catbird.intel.listCommunities?limit=4&q=\$(printf %s \"\$q\" | jq -sRr @uri)\" |
        jq -r '.communities[] | \"\(.communityId)  \(.title)  [\(.sceneTitle)]  n=\(.eligibleCount)  feeds=\(.feedGeneratorUris | map(split(\"/\")[-1]) | join(\",\"))\"'
    done"
  echo
  echo "[stage] done; production untouched. Activate with: $0 --activate $RELEASE"
  ;;

--activate)
  RELEASE="${2:?usage: $0 --activate <RELEASE>}"
  paths_for "$RELEASE"
  ssh "$HOST" "test -d '$REL_DIR' && test -s '$BUNDLE_REMOTE' && test -s '$POOL_REMOTE' && test -s '$SIGNALS_REMOTE'"
  ssh "$HOST" "sudo tee '$SIG_CONF' >/dev/null" <<EOF
[Service]
# 2026-12-03: nightly signals over the everyday pool ($RELEASE).
# Rollback: delete this file and run sudo systemctl daemon-reload.
Environment=SIGNALS_SERVING_DIR=${SERVING_DIR}
Environment=SIGNALS_POOL=${POOL_REMOTE}
Environment=SIGNALS_OUT=${SIGNALS_REMOTE}
Environment=SIGNALS_BUILDER=${REL_DIR}/graph/s16_s17/build_onboarding_signals.py
ExecStart=
ExecStart=${REL_DIR}/ops/build-onboarding-signals-nightly.sh
EOF
  ssh "$HOST" "sudo tee '$API_CONF' >/dev/null" <<EOF
[Service]
# 2026-12-03: everyday-interest groups on S17 rev 7 ($RELEASE).
# Rollback: delete this file, daemon-reload, restart catbird-intel-api.service (70-hygiene-topics applies again).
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
  ssh "$HOST" 'set -euo pipefail
    sudo systemctl daemon-reload
    sudo systemctl restart catbird-intel-api.service
    for _ in $(seq 90); do curl -fsS 127.0.0.1:3210/health >/dev/null 2>&1 && break; sleep 1; done
    systemctl is-active catbird-intel-api.service
    curl -fsS 127.0.0.1:3210/health | head -c 600; echo'
  ;;

*)
  echo "usage: $0 [--stage | --activate <RELEASE>]" >&2
  exit 2
  ;;
esac
