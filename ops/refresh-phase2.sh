#!/usr/bin/env bash
# Refresh Phase 2 & Phase 3 tables in ClickHouse `catbird` DB on netcup:
#   1. catbird.interested_in       (active users' top-50 communities, social_proof >= 2)
#   2. catbird.producer_influence  (producer Influence + mode mix + role)
#   3. catbird.author_mode_mix     (Phase 3 per-author mode mix by post type + Follow originals only eligibility)
#   4. catbird.item_communities    (streaming post community vectors, t=0 prior + 8h half-life engagers)
#   5. catbird.community_items     (top-200 posts per community by community-local engagement residual)
#   6. catbird.community_directory (top accounts by role, feeds, packs with hub/floor/ceiling filters)
#
# Stage, check, then publish. Nothing here writes to a serving table directly:
#   * each table is rebuilt as catbird.<table>__stage;
#   * the stages are checked (not empty, not suddenly much smaller);
#   * before swapping, pre-exchange table UUIDs are recorded in
#     catbird.refresh_phase2__publish_journal and any existing catbird.<table>__prev
#     is parked at catbird.<table>__prev_old (never dropped up front);
#   * only then is each one swapped in with EXCHANGE TABLES (atomic) and the table
#     that was serving (now at __stage) renamed to catbird.<table>__prev, after
#     which __prev_old and the journal are dropped;
#   * if publication exits mid-swap or before the backup rename, startup recovery
#     on the next run moves already-exchanged __stage tables to __prev (and restores
#     __prev_old for tables not yet exchanged) before dropping any __stage table.
# A failed staging run leaves serving and __prev tables as they were.
# Roll one table back with:
#   clickhouse-client -q "EXCHANGE TABLES catbird.<table> AND catbird.<table>__prev"
#
# Knobs (environment):
#   REFRESH_PUBLISH=0              build and check the stages, but do not swap them in
#   REFRESH_MIN_ROW_RATIO_PCT=50   refuse to publish a stage with fewer than this
#                                  percentage of the serving table's rows
#   REFRESH_MAX_MEMORY_BYTES       per-query ClickHouse memory cap (default 3.5 GB)
#   REFRESH_SPILL_BYTES            GROUP BY / ORDER BY spill to disk past this (1 GB)
#   REFRESH_VOTE_PASSES            slices for step 4's vote grouping (default 8)
#   REFRESH_MAX_THREADS            query threads (default 4, leaves room for ingest)
set -Eeuo pipefail

# Never pick version via alphabetical `ORDER BY version DESC LIMIT 1`:
# lexicographically 'v20261019' > 'cand5-full-matched', which pinned hourly refreshes
# to the stale 1,500-community v20261019 taxonomy instead of 8,500-community cand5-full-matched.
if [[ -n "${1:-}" ]]; then
  VERSION="$1"
elif [[ -n "${INTEL_COMMUNITY_VERSION:-}" ]]; then
  VERSION="$INTEL_COMMUNITY_VERSION"
else
  VERSION="$(clickhouse-client -q "
    SELECT toString(version)
    FROM catbird.known_for FINAL
    GROUP BY version
    ORDER BY uniq(community) DESC, count() DESC, version DESC
    LIMIT 1
  ")"
fi
if [[ -z "$VERSION" ]]; then
  echo "No version found in catbird.known_for" >&2
  exit 1
fi

POL_REGEX='\\b(trump|biden|kamala|harris|vance|walz|desantis|obama|pelosi|schumer|mcconnell|aoc|bernie|sanders|maga|democrat|democrats|republican|republicans|gop|dnc|rnc|liberal|liberals|conservative|conservatives|leftist|right-wing|far-right|fascist|fascism|authoritarian|antifa|woke|dei|scotus|supreme court|congress|senate|filibuster|impeach|ballot|midterms|electoral|polling|pollster|gerrymander|white house|doj|ice raids|deportation|tariffs|zionist|intifada|netanyahu|hamas|idf|gaza|kremlin|putin|zelensky|nato|starmer|tories|labour party)\\b'
HEAT_REGEX='\\b(idiot|idiots|moron|morons|scumbag|disgusting|pathetic|coward|cowards|evil|vile|despicable|trash|clown|clowns|liar|liars|corrupt|grifter|grifters|traitor|traitors|braindead|delusional|unhinged|deranged|hypocrite|bootlicker|shill|hack|nazis|bigot|embarrassing|shameful|ridiculous|absurd|laughable|dishonest|bad faith|gaslighting|propaganda|disgrace|outrageous|incompetent|malpractice|complicit|cowardice|ratioed|cope harder|utterly clueless|worst take)\\b'

TABLES=(interested_in producer_influence author_mode_mix item_communities community_items community_directory)
TABLES_SQL="$(printf "'%s'," "${TABLES[@]}")"
TABLES_SQL="${TABLES_SQL%,}"
# Scratch tables of steps 1, 4 and 5; they exist only while a run is in flight.
HELPERS=(refresh_phase2__kf item_communities__posts item_communities__eng item_communities__votes community_items__cand community_items__top)
# Publish journal recording pre-exchange table UUIDs so interrupted publishes can be
# recovered without startup cleanup dropping already-exchanged __stage tables.
PUBLISH_JOURNAL="refresh_phase2__publish_journal"
PUBLISH="${REFRESH_PUBLISH:-1}"
MIN_ROW_RATIO_PCT="${REFRESH_MIN_ROW_RATIO_PCT:-50}"
RUN_ID="intel-refresh-$(date -u +%Y%m%dT%H%M%SZ)-$$"

# One writer at a time: the timer and a manual run share this lock (the script file).
exec 9<"${BASH_SOURCE[0]}"
if ! flock -n 9; then
  echo "Another refresh holds the lock; skipping this run" >&2
  exit 0
fi

CH=(clickhouse-client
  --max_memory_usage="${REFRESH_MAX_MEMORY_BYTES:-3500000000}"
  --max_bytes_before_external_group_by="${REFRESH_SPILL_BYTES:-1000000000}"
  --max_bytes_before_external_sort="${REFRESH_SPILL_BYTES:-1000000000}"
  --join_algorithm=grace_hash,partial_merge,hash
  --grace_hash_join_initial_buckets=4
  --max_threads="${REFRESH_MAX_THREADS:-4}"
  --log_comment="$RUN_ID")
ch() { "${CH[@]}" "$@"; }

# Per-statement time and peak memory, for the journal. Never fails the run.
summary() {
  ch -q "SYSTEM FLUSH LOGS" >/dev/null 2>&1 || true
  ch -q "
    SELECT
      toString(event_time) AS at,
      type = 'QueryFinish' ? 'ok' : 'FAILED' AS result,
      round(query_duration_ms / 1000, 1) AS seconds,
      formatReadableSize(memory_usage) AS peak_memory,
      written_rows,
      substring(replaceRegexpAll(query, '\\s+', ' '), 1, 70) AS statement
    FROM system.query_log
    WHERE log_comment = '$RUN_ID' AND type != 'QueryStart' AND query_kind IN ('Insert', 'Create')
      AND event_date >= yesterday()
    ORDER BY event_time_microseconds
    FORMAT TSV" 2>/dev/null || true
}
PUBLISH_STATE="staging"
on_err() {
  trap - ERR
  case "$PUBLISH_STATE" in
    recovering)
      echo "refresh $RUN_ID FAILED while recovering an interrupted publish; serving tables were not changed" >&2
      ;;
    staging)
      echo "refresh $RUN_ID FAILED; serving tables were not changed by this run" >&2
      ;;
    publishing)
      echo "refresh $RUN_ID FAILED during publish; pending rollback tables will be recovered on the next run" >&2
      ;;
    post_publish)
      echo "refresh $RUN_ID FAILED during post-publish cleanup; new tables are serving and rollback tables are preserved" >&2
      ;;
  esac
  summary >&2
}
trap on_err ERR

table_uuid() {
  local name="$1"
  ch -q "SELECT toString(uuid) FROM system.tables WHERE database = 'catbird' AND name = '${name}'"
}

recover_interrupted_publish() {
  local journal_uuid t old_serving_uuid stage_uuid prev_uuid prev_old_uuid
  journal_uuid="$(table_uuid "$PUBLISH_JOURNAL")"
  if [[ -n "$journal_uuid" ]]; then
    PUBLISH_STATE="recovering"
    echo "refresh $RUN_ID: recovering interrupted publish from catbird.${PUBLISH_JOURNAL}" >&2
    for t in "${TABLES[@]}"; do
      old_serving_uuid="$(ch -q "SELECT toString(old_serving_uuid) FROM catbird.${PUBLISH_JOURNAL} WHERE table_name = '${t}' LIMIT 1")"
      stage_uuid="$(table_uuid "${t}__stage")"
      prev_uuid="$(table_uuid "${t}__prev")"
      prev_old_uuid="$(table_uuid "${t}__prev_old")"

      if [[ -n "$old_serving_uuid" && -n "$stage_uuid" && "$stage_uuid" == "$old_serving_uuid" ]]; then
        # Exchange already happened for this table, so __stage holds the previously
        # served generation; preserve it as __prev before startup cleanup runs.
        if [[ -n "$prev_uuid" ]]; then
          if [[ -n "$prev_old_uuid" ]]; then
            ch -q "DROP TABLE catbird.${t}__prev_old SYNC"
          fi
          ch -q "RENAME TABLE catbird.${t}__prev TO catbird.${t}__prev_old"
          prev_old_uuid="$prev_uuid"
        fi
        echo "  recovering ${t}: preserving exchanged catbird.${t}__stage as catbird.${t}__prev" >&2
        ch -q "RENAME TABLE catbird.${t}__stage TO catbird.${t}__prev"
        if [[ -n "$prev_old_uuid" ]]; then
          ch -q "DROP TABLE catbird.${t}__prev_old SYNC"
        fi
      elif [[ -n "$prev_old_uuid" ]]; then
        if [[ -z "$prev_uuid" ]]; then
          # Exchange did not happen for this table (or was manually rolled back);
          # restore the parked rollback generation from __prev_old.
          echo "  recovering ${t}: restoring catbird.${t}__prev_old to catbird.${t}__prev" >&2
          ch -q "RENAME TABLE catbird.${t}__prev_old TO catbird.${t}__prev"
        else
          # __prev is already in place; drop the superseded __prev_old backup.
          ch -q "DROP TABLE catbird.${t}__prev_old SYNC"
        fi
      fi
    done
    ch -q "DROP TABLE IF EXISTS catbird.${PUBLISH_JOURNAL} SYNC"
    PUBLISH_STATE="staging"
  else
    # Defense in depth: if __prev_old was left behind without a journal, restore it
    # whenever __prev is missing or drop it once __prev is present.
    for t in "${TABLES[@]}"; do
      prev_uuid="$(table_uuid "${t}__prev")"
      prev_old_uuid="$(table_uuid "${t}__prev_old")"
      if [[ -n "$prev_old_uuid" ]]; then
        PUBLISH_STATE="recovering"
        if [[ -z "$prev_uuid" ]]; then
          echo "refresh $RUN_ID: restoring catbird.${t}__prev_old to catbird.${t}__prev" >&2
          ch -q "RENAME TABLE catbird.${t}__prev_old TO catbird.${t}__prev"
        else
          ch -q "DROP TABLE catbird.${t}__prev_old SYNC"
        fi
        PUBLISH_STATE="staging"
      fi
    done
  fi
}

engine="$(ch -q "SELECT engine FROM system.databases WHERE name = 'catbird'")"
if [[ "$engine" != "Atomic" && "$engine" != "Shared" ]]; then
  echo "EXCHANGE TABLES needs an Atomic or Shared database; catbird is: ${engine:-missing}" >&2
  exit 1
fi

echo "refresh $RUN_ID: version=$VERSION publish=$PUBLISH"
recover_interrupted_publish
for h in "${HELPERS[@]}"; do
  ch -q "DROP TABLE IF EXISTS catbird.${h} SYNC"
done
for t in "${TABLES[@]}"; do
  ch -q "DROP TABLE IF EXISTS catbird.${t}__stage SYNC"
  ch -q "CREATE TABLE catbird.${t}__stage AS catbird.${t}"
done

# Step 1 runs in hash-sliced passes over user DIDs so cand5-full-matched (3.18M known_for rows)
# stays well within ClickHouse's 3.5 GB per-query memory ceiling.
II_PASSES="${REFRESH_II_PASSES:-8}"
if ! [[ "$II_PASSES" =~ ^[1-9][0-9]*$ ]]; then
  echo "REFRESH_II_PASSES must be a positive whole number" >&2
  exit 1
fi
II_PASSES_SQL=""
for (( k = 0; k < II_PASSES; k++ )); do
  II_PASSES_SQL+="INSERT INTO catbird.interested_in__stage (did, community, scene_id, score, social_proof, rank, updated_at)
WITH
  user_edges AS (
    SELECT did AS user_did, subject AS producer_did, 2.0 AS w
    FROM catbird.follows
    WHERE is_deleted = 0 AND cityHash64(did) % ${II_PASSES} = ${k}
    UNION ALL
    SELECT did AS user_did, subject_did AS producer_did, multiIf(kind = 'repost', 2.0, 1.0) AS w
    FROM catbird.engagements
    WHERE is_deleted = 0 AND indexed_at >= now() - INTERVAL 7 DAY AND cityHash64(did) % ${II_PASSES} = ${k}
  ),
  agg AS (
    SELECT
      u.user_did AS did,
      k.community AS community,
      any(k.scene_id) AS scene_id,
      sum(u.w * k.score) AS raw_score,
      toUInt16(least(uniqExact(u.producer_did), 65535)) AS social_proof
    FROM user_edges u
    INNER JOIN catbird.refresh_phase2__kf k ON u.producer_did = k.did
    WHERE u.user_did != u.producer_did
    GROUP BY did, community
    HAVING social_proof >= 2
  ),
  ranked AS (
    SELECT
      did,
      community,
      scene_id,
      raw_score,
      social_proof,
      row_number() OVER (PARTITION BY did ORDER BY raw_score DESC, community ASC) AS rnk,
      sum(raw_score) OVER (PARTITION BY did) AS total_score
    FROM agg
  )
SELECT
  did,
  community,
  scene_id,
  toFloat32(raw_score / greatest(total_score, 1e-6)) AS score,
  social_proof,
  toUInt8(rnk - 1) AS rank,
  now() AS updated_at
FROM ranked
WHERE rnk <= 50;

"
done

# Step 2 runs in 8 hash-sliced passes (~253K producers/pass on cand5-full-matched, ~425 MiB peak RAM/pass).
PI_PASSES="${REFRESH_PI_PASSES:-8}"
PI_PASSES_SQL=""
for (( k = 0; k < PI_PASSES; k++ )); do
  PI_PASSES_SQL+="INSERT INTO catbird.producer_influence__stage
  (did, community, influence, engagers, followers_est, role, original_share, reply_share, repost_share, quote_share, political_share, updated_at)
WITH
  kf AS (
    SELECT did, community, score
    FROM catbird.refresh_phase2__kf
    WHERE rank = 0 AND cityHash64(did) % ${PI_PASSES} = ${k}
  ),
  foll AS (
    SELECT community, top_dids, top_followers
    FROM catbird.communities FINAL
    WHERE version = '${VERSION}'
  ),
  foll_map AS (
    SELECT
      arrayJoin(arrayZip(top_dids, top_followers)) AS pair,
      pair.1 AS did,
      toUInt32(least(pair.2, 100000000)) AS followers_est
    FROM foll
    WHERE cityHash64(pair.1) % ${PI_PASSES} = ${k}
  ),
  post_modes AS (
    SELECT
      did,
      count() AS n_posts,
      countIf(reply_parent = '' AND quote_uri = '') AS n_orig,
      countIf(reply_parent != '') AS n_reply,
      countIf(quote_uri != '') AS n_quote,
      countIf(
        politicalness >= 0.45 OR match(lowerUTF8(text), '${POL_REGEX}')
      ) AS n_pol
    FROM catbird.posts
    WHERE is_deleted = 0 AND indexed_at >= now() - INTERVAL 14 DAY
      AND cityHash64(did) % ${PI_PASSES} = ${k}
      AND did IN (SELECT did FROM kf)
    GROUP BY did
  ),
  repost_counts AS (
    SELECT did, countIf(kind = 'repost') AS n_reposts
    FROM catbird.engagements
    WHERE is_deleted = 0 AND kind = 'repost' AND indexed_at >= now() - INTERVAL 14 DAY
      AND cityHash64(did) % ${PI_PASSES} = ${k}
      AND did IN (SELECT did FROM kf)
    GROUP BY did
  ),
  eng_by_producer AS (
    SELECT
      subject_did AS did,
      uniq(did) AS engagers,
      sum(multiIf(kind = 'repost', 2.0, 1.0)) AS total_w
    FROM catbird.engagements
    WHERE is_deleted = 0 AND indexed_at >= now() - INTERVAL 14 DAY
      AND cityHash64(subject_did) % ${PI_PASSES} = ${k}
      AND subject_did IN (SELECT did FROM kf)
    GROUP BY did
  )
SELECT
  k.did AS did,
  k.community AS community,
  toFloat32(k.score * log1p(coalesce(ei.total_w * k.score, 0) + coalesce(fm.followers_est, 50) * 0.1)) AS influence,
  toUInt32(coalesce(ei.engagers, 0)) AS engagers,
  toUInt32(coalesce(fm.followers_est, 50)) AS followers_est,
  multiIf(
    (coalesce(rc.n_reposts, 0) + coalesce(pm.n_quote, 0)) / greatest(coalesce(pm.n_posts, 0) + coalesce(rc.n_reposts, 0), 1) >= 0.50, 'curator',
    coalesce(pm.n_reply, 0) / greatest(coalesce(pm.n_posts, 0), 1) >= 0.45, 'conversational',
    'creator'
  ) AS role,
  toFloat32(coalesce(pm.n_orig, 1) / greatest(coalesce(pm.n_posts, 0) + coalesce(rc.n_reposts, 0), 1)) AS original_share,
  toFloat32(coalesce(pm.n_reply, 0) / greatest(coalesce(pm.n_posts, 0) + coalesce(rc.n_reposts, 0), 1)) AS reply_share,
  toFloat32(coalesce(rc.n_reposts, 0) / greatest(coalesce(pm.n_posts, 0) + coalesce(rc.n_reposts, 0), 1)) AS repost_share,
  toFloat32(coalesce(pm.n_quote, 0) / greatest(coalesce(pm.n_posts, 0) + coalesce(rc.n_reposts, 0), 1)) AS quote_share,
  toFloat32(coalesce(pm.n_pol, 0) / greatest(coalesce(pm.n_posts, 1), 1)) AS political_share,
  now() AS updated_at
FROM kf k
LEFT JOIN eng_by_producer ei ON k.did = ei.did
LEFT JOIN (SELECT did, max(followers_est) AS followers_est FROM foll_map GROUP BY did) fm ON k.did = fm.did
LEFT JOIN post_modes pm ON k.did = pm.did
LEFT JOIN repost_counts rc ON k.did = rc.did;

"
done

# Step 3 runs in 8 hash-sliced passes over rank=0 producers (~253K producers/pass on cand5-full-matched)
# so 6 simultaneous LEFT JOINs stay under ~450 MiB RAM.
AM_PASSES="${REFRESH_AM_PASSES:-8}"
AM_PASSES_SQL=""
for (( k = 0; k < AM_PASSES; k++ )); do
  AM_PASSES_SQL+="INSERT INTO catbird.author_mode_mix__stage
  (did, handle, community, followers_est, total_events_14d, orig_posts, reply_posts, quote_posts, reposts,
   orig_political_share, reply_political_share, quote_political_share, repost_political_share, overall_political_share,
   orig_heat_mean, overall_heat_mean, follow_originals_only_eligible, recommend_mode, role, active_days_14d,
   has_no_unauth_label, hide_from_algorithmic, updated_at)
WITH
  kf AS (
    SELECT did, community, score
    FROM catbird.refresh_phase2__kf
    WHERE rank = 0 AND cityHash64(did) % ${AM_PASSES} = ${k}
  ),
  pi AS (
    SELECT did, max(followers_est) AS followers_est, any(role) AS role
    FROM catbird.producer_influence__stage
    WHERE cityHash64(did) % ${AM_PASSES} = ${k}
    GROUP BY did
  ),
  ident AS (
    SELECT did, argMax(handle, seq) AS handle
    FROM catbird.identities
    WHERE did IN (SELECT did FROM kf)
    GROUP BY did
  ),
  prof_labels AS (
    SELECT did, max(has(self_labels, '!no-unauthenticated')) AS no_unauth
    FROM catbird.profiles
    WHERE is_deleted = 0 AND did IN (SELECT did FROM kf)
    GROUP BY did
  ),
  vis AS (
    SELECT did, max(hide_algo) AS hide_algo
    FROM (
      SELECT did, toUInt8(hide_from_algorithmic) AS hide_algo
      FROM catbird.visibility
      WHERE is_deleted = 0
      UNION ALL
      SELECT did, toUInt8(hide_from_recs) AS hide_algo
      FROM catbird.refresh_phase2__kf
      WHERE hide_from_recs = 1 AND cityHash64(did) % ${AM_PASSES} = ${k}
    )
    GROUP BY did
  ),
  post_breakdown AS (
    SELECT
      did,
      countIf(reply_parent = '' AND quote_uri = '') AS orig_posts,
      countIf(reply_parent != '') AS reply_posts,
      countIf(quote_uri != '') AS quote_posts,
      countIf(reply_parent = '' AND quote_uri = '' AND (politicalness >= 0.45 OR match(lowerUTF8(text), '${POL_REGEX}'))) AS orig_pol,
      countIf(reply_parent != '' AND (politicalness >= 0.45 OR match(lowerUTF8(text), '${POL_REGEX}'))) AS reply_pol,
      countIf(quote_uri != '' AND (politicalness >= 0.45 OR match(lowerUTF8(text), '${POL_REGEX}'))) AS quote_pol,
      avgIf(greatest(heat, multiIf(match(lowerUTF8(text), '${HEAT_REGEX}'), 0.75, 0.05)), reply_parent = '' AND quote_uri = '') AS orig_heat,
      avg(greatest(heat, multiIf(match(lowerUTF8(text), '${HEAT_REGEX}'), 0.75, 0.05))) AS all_heat,
      uniqExact(toDate(indexed_at)) AS active_days
    FROM catbird.posts
    WHERE is_deleted = 0 AND indexed_at >= now() - INTERVAL 14 DAY
      AND cityHash64(did) % ${AM_PASSES} = ${k}
      AND did IN (SELECT did FROM kf)
    GROUP BY did
  ),
  repost_breakdown AS (
    SELECT
      e.did AS did,
      count() AS reposts,
      countIf( coalesce(sp.is_pol, 0) = 1 ) AS repost_pol
    FROM catbird.engagements e
    LEFT JOIN (
      SELECT
        did,
        rkey,
        max(politicalness >= 0.45 OR match(lowerUTF8(text), '${POL_REGEX}')) AS is_pol
      FROM catbird.posts
      WHERE is_deleted = 0
        AND (did, rkey) IN (
          SELECT subject_did, subject_rkey
          FROM catbird.engagements
          WHERE is_deleted = 0 AND kind = 'repost' AND indexed_at >= now() - INTERVAL 14 DAY
            AND cityHash64(did) % ${AM_PASSES} = ${k}
            AND did IN (SELECT did FROM kf)
        )
      GROUP BY did, rkey
    ) sp ON e.subject_did = sp.did AND e.subject_rkey = sp.rkey
    WHERE e.is_deleted = 0 AND e.kind = 'repost' AND e.indexed_at >= now() - INTERVAL 14 DAY
      AND cityHash64(e.did) % ${AM_PASSES} = ${k}
      AND e.did IN (SELECT did FROM kf)
    GROUP BY e.did
  )
SELECT
  k.did AS did,
  coalesce(nullIf(id.handle, ''), k.did) AS handle,
  k.community AS community,
  toUInt32(coalesce(p.followers_est, 50)) AS followers_est,
  toUInt32(coalesce(pb.orig_posts, 0) + coalesce(pb.reply_posts, 0) + coalesce(pb.quote_posts, 0) + coalesce(rb.reposts, 0)) AS total_events_14d,
  toUInt32(coalesce(pb.orig_posts, 0)) AS orig_posts,
  toUInt32(coalesce(pb.reply_posts, 0)) AS reply_posts,
  toUInt32(coalesce(pb.quote_posts, 0)) AS quote_posts,
  toUInt32(coalesce(rb.reposts, 0)) AS reposts,
  toFloat32(coalesce(pb.orig_pol, 0) / greatest(coalesce(pb.orig_posts, 0), 1)) AS orig_political_share,
  toFloat32(coalesce(pb.reply_pol, 0) / greatest(coalesce(pb.reply_posts, 0), 1)) AS reply_political_share,
  toFloat32(coalesce(pb.quote_pol, 0) / greatest(coalesce(pb.quote_posts, 0), 1)) AS quote_political_share,
  toFloat32(coalesce(rb.repost_pol, 0) / greatest(coalesce(rb.reposts, 0), 1)) AS repost_political_share,
  toFloat32(
    (coalesce(pb.orig_pol, 0) + coalesce(pb.reply_pol, 0) + coalesce(pb.quote_pol, 0) + coalesce(rb.repost_pol, 0))
    / greatest(coalesce(pb.orig_posts, 0) + coalesce(pb.reply_posts, 0) + coalesce(pb.quote_posts, 0) + coalesce(rb.reposts, 0), 1)
  ) AS overall_political_share,
  toFloat32(if(isNaN(pb.orig_heat) OR pb.orig_heat = 0, 0.05, pb.orig_heat)) AS orig_heat_mean,
  toFloat32(if(isNaN(pb.all_heat) OR pb.all_heat = 0, 0.06, pb.all_heat)) AS overall_heat_mean,
  toUInt8(
    coalesce(pb.orig_posts, 0) >= 1
    AND (coalesce(pb.orig_pol, 0) / greatest(coalesce(pb.orig_posts, 0), 1)) <= 0.18
    AND (
      (coalesce(rb.repost_pol, 0) / greatest(coalesce(rb.reposts, 0), 1)) >= 0.30
      OR (coalesce(pb.quote_pol, 0) / greatest(coalesce(pb.quote_posts, 0), 1)) >= 0.30
      OR (coalesce(pb.reply_pol, 0) / greatest(coalesce(pb.reply_posts, 0), 1)) >= 0.35
      OR (coalesce(rb.reposts, 0) + coalesce(pb.quote_posts, 0)) >= greatest(coalesce(pb.orig_posts, 0) * 2, 4)
    )
  ) AS follow_originals_only_eligible,
  multiIf(
    (coalesce(pb.orig_pol, 0) / greatest(coalesce(pb.orig_posts, 0), 1)) > 0.45,
    'Topic feed only',
    coalesce(pb.orig_posts, 0) >= 1
      AND (coalesce(pb.orig_pol, 0) / greatest(coalesce(pb.orig_posts, 0), 1)) <= 0.18
      AND (
        (coalesce(rb.repost_pol, 0) / greatest(coalesce(rb.reposts, 0), 1)) >= 0.30
        OR (coalesce(pb.quote_pol, 0) / greatest(coalesce(pb.quote_posts, 0), 1)) >= 0.30
        OR (coalesce(rb.reposts, 0) + coalesce(pb.quote_posts, 0)) >= greatest(coalesce(pb.orig_posts, 0) * 2, 4)
      ),
    'Follow originals only',
    'Follow all'
  ) AS recommend_mode,
  coalesce(p.role, 'creator') AS role,
  toUInt8(least(coalesce(pb.active_days, 1), 14)) AS active_days_14d,
  toUInt8(coalesce(pl.no_unauth, 0)) AS has_no_unauth_label,
  toUInt8(coalesce(v.hide_algo, 0)) AS hide_from_algorithmic,
  now() AS updated_at
FROM kf k
LEFT JOIN pi p ON k.did = p.did
LEFT JOIN ident id ON k.did = id.did
LEFT JOIN prof_labels pl ON k.did = pl.did
LEFT JOIN vis v ON k.did = v.did
LEFT JOIN post_breakdown pb ON k.did = pb.did
LEFT JOIN repost_breakdown rb ON k.did = rb.did;

"
done

# Step 4c runs once per slice of the post ids; see the comment there.
VOTE_PASSES="${REFRESH_VOTE_PASSES:-8}"
if ! [[ "$VOTE_PASSES" =~ ^[1-9][0-9]*$ ]]; then
  echo "REFRESH_VOTE_PASSES must be a positive whole number" >&2
  exit 1
fi
VOTE_PASSES_SQL=""
for (( k = 0; k < VOTE_PASSES; k++ )); do
  VOTE_PASSES_SQL+="INSERT INTO catbird.item_communities__votes (post_id, community, w)
SELECT
  g.post_id AS post_id,
  ii.community AS community,
  sum(g.ew * ii.score) AS w
FROM catbird.item_communities__eng g
INNER JOIN (
  SELECT did, community, score FROM catbird.interested_in__stage WHERE rank < 10
) ii ON g.engager_did = ii.did
WHERE g.post_id % ${VOTE_PASSES} = ${k}
GROUP BY post_id, community;

"
done

ch --multiquery <<SQL
-- 0. Materialize KnownFor (rank < 3) once on disk so all steps avoid repeated FINAL merges over 3.2M rows.
CREATE TABLE catbird.refresh_phase2__kf
ENGINE = MergeTree ORDER BY (did, rank) AS
SELECT did, community, scene_id, score, rank, hide_from_recs
FROM catbird.known_for FINAL
WHERE version = '$VERSION' AND rank < 3;

-- 1. Refresh InterestedIn (follows weight 2.0 + likes 1.0 + reposts 2.0 -> KnownFor, social_proof >= 2, top 50)
${II_PASSES_SQL}

-- 2. Refresh Producer Influence + Posting-Mode Mix + Account Role
${PI_PASSES_SQL}

-- 3. Refresh Phase 3 Author Mode Mix & "Follow originals only" eligibility
${AM_PASSES_SQL}

-- 4. Refresh Item -> Communities (t=0 KnownFor prior + 8h half-life time-decayed engager InterestedIn)
-- Same votes and weights as before, in bounded statements. The old single statement
-- grouped 47 million (post, community) pairs keyed by two long strings, next to
-- three in-memory join tables, and ran ClickHouse out of memory.

-- 4a. Live top-level posts of the last 72 hours, computed once and numbered, so the
-- heavy grouping below works on small integer keys.
CREATE TABLE catbird.item_communities__posts
ENGINE = MergeTree ORDER BY (did, rkey) AS
SELECT
  toUInt32(row_number() OVER (ORDER BY did, rkey)) AS post_id,
  did,
  rkey,
  post_created_at
FROM (
  SELECT did, rkey, max(rev) AS rev, any(created_at) AS post_created_at
  FROM catbird.posts
  WHERE is_deleted = 0
    AND created_at >= now() - INTERVAL 72 HOUR
    AND reply_parent = ''
    AND did NOT IN (SELECT did FROM catbird.visibility WHERE is_deleted = 0 AND hide_from_algorithmic = 1)
    AND did NOT IN (SELECT did FROM catbird.known_for FINAL WHERE version = '$VERSION' AND hide_from_recs = 1)
    AND did NOT IN (SELECT did FROM catbird.account_status WHERE active = 0)
  GROUP BY did, rkey
  HAVING (did, rkey) NOT IN (
    SELECT did, rkey FROM catbird.deletions WHERE collection = 'app.bsky.feed.post'
  )
);

-- 4b. Every engagement on a live post, with its weight (repost 2, like 1) already
-- decayed by the 8h half-life. One streaming pass over engagements; kept on disk.
CREATE TABLE catbird.item_communities__eng
ENGINE = MergeTree ORDER BY (post_id) AS
SELECT
  p.post_id AS post_id,
  e.did AS engager_did,
  multiIf(e.kind = 'repost', 2.0, 1.0)
    * exp(-greatest(dateDiff('minute', p.post_created_at, e.indexed_at), 0) / 60.0 * 0.086643) AS ew
FROM catbird.engagements e
INNER JOIN catbird.item_communities__posts p ON e.subject_did = p.did AND e.subject_rkey = p.rkey
WHERE e.is_deleted = 0;

-- 4c. Engager votes: one row per (post, community). Each engagement votes for the
-- top-10 InterestedIn communities of the engager. Done in \$VOTE_PASSES slices of the posts,
-- because all 47M (post, community) groups at once do not fit in memory.
CREATE TABLE catbird.item_communities__votes
  (post_id UInt32, community UInt32, w Float64)
ENGINE = MergeTree ORDER BY (post_id, community);

$VOTE_PASSES_SQL
-- 4d. Author prior: the KnownFor communities of the author, weight 3.
INSERT INTO catbird.item_communities__votes (post_id, community, w)
SELECT
  p.post_id AS post_id,
  k.community AS community,
  3.0 * k.score AS w
FROM catbird.item_communities__posts p
INNER JOIN (
  SELECT did, community, score FROM catbird.known_for FINAL WHERE version = '$VERSION'
) k ON p.did = k.did;

-- 4e. Add prior and votes, normalise per post, keep the top three communities of each post.
INSERT INTO catbird.item_communities__stage (item_uri, did, rkey, community, score, created_at, updated_at)
WITH
  combined AS (
    SELECT post_id, community, sum(w) AS total_w
    FROM catbird.item_communities__votes
    GROUP BY post_id, community
  ),
  ranked AS (
    SELECT
      post_id,
      community,
      total_w,
      sum(total_w) OVER (PARTITION BY post_id) AS norm_w,
      row_number() OVER (PARTITION BY post_id ORDER BY total_w DESC) AS rnk
    FROM combined
  )
SELECT
  concat('at://', p.did, '/app.bsky.feed.post/', p.rkey) AS item_uri,
  p.did AS did,
  p.rkey AS rkey,
  r.community AS community,
  toFloat32(r.total_w / greatest(r.norm_w, 1e-6)) AS score,
  p.post_created_at AS created_at,
  now() AS updated_at
FROM (SELECT post_id, community, total_w, norm_w FROM ranked WHERE rnk <= 3) r
INNER JOIN catbird.item_communities__posts p ON r.post_id = p.post_id
SETTINGS optimize_aggregation_in_order = 1;

-- 5. Refresh Community -> Items (top 200 per community by community-local engagement residual)
-- Same scoring as before, in three bounded statements. The old single statement held
-- every engaged post of the last 14 days (31M rows) and the full text of every recent
-- post in memory, twice, and ran ClickHouse out of memory.

-- 5a. One narrow row per (community, post): engagement and bucket keys, no post text.
CREATE TABLE catbird.community_items__cand
ENGINE = MergeTree ORDER BY (community, did, rkey) AS
WITH
  eng_per_post AS (
    SELECT
      subject_did AS did,
      subject_rkey AS rkey,
      toUInt32(uniqExact(did)) AS engagers,
      sum(multiIf(kind = 'repost', 2.0, 1.0)) AS weighted_eng
    FROM catbird.engagements
    WHERE is_deleted = 0 AND subject_collection = 'app.bsky.feed.post'
      -- Only posts that are candidates can match the join below.
      AND (subject_did, subject_rkey) IN (SELECT did, rkey FROM catbird.item_communities__stage)
    GROUP BY did, rkey
  ),
  author_size AS (
    SELECT did, max(followers_est) AS followers_est
    FROM catbird.producer_influence__stage
    GROUP BY did
  )
SELECT
  ic.community AS community,
  ic.did AS did,
  ic.rkey AS rkey,
  ic.created_at AS created_at,
  ic.score AS community_score,
  coalesce(ep.engagers, 0) AS engagers,
  log1p(coalesce(ep.weighted_eng, 0.0)) AS obs_log_eng,
  toUInt8(least(floor(log10(greatest(coalesce(asz.followers_est, 50), 10))), 6)) AS size_bucket,
  toUInt8(least(floor(greatest(dateDiff('minute', ic.created_at, now64(3)), 0) / 120.0), 36)) AS age_bucket
FROM catbird.item_communities__stage ic
LEFT JOIN eng_per_post ep ON ic.did = ep.did AND ic.rkey = ep.rkey
LEFT JOIN author_size asz ON ic.did = asz.did
-- Step 4 built these rows from top-level posts of the last 72 hours moments ago.
WHERE ic.created_at >= now() - INTERVAL 72 HOUR;

-- 5b. Score, keep at most two posts per author, rank, keep the top 200 per community.
CREATE TABLE catbird.community_items__top
ENGINE = MergeTree ORDER BY (community, comm_rnk) AS
WITH
  baselines AS (
    SELECT
      community,
      size_bucket,
      age_bucket,
      avg(obs_log_eng) AS expected_log_eng
    FROM catbird.community_items__cand
    GROUP BY community, size_bucket, age_bucket
  ),
  scored AS (
    SELECT
      c.community AS community,
      c.did AS did,
      c.rkey AS rkey,
      c.created_at AS created_at,
      c.engagers AS engagers,
      toFloat32(exp(coalesce(b.expected_log_eng, 0.5)) - 1.0) AS expected_engagements,
      toFloat32(
        (c.obs_log_eng - coalesce(b.expected_log_eng, 0.5) + 0.5 * log1p(c.engagers))
        * c.community_score
        * exp(-greatest(dateDiff('minute', c.created_at, now64(3)), 0) / 60.0 / 18.0)
      ) AS residual_score,
      c.community_score AS community_score,
      row_number() OVER (PARTITION BY c.community, c.did ORDER BY c.obs_log_eng DESC) AS author_rnk
    FROM catbird.community_items__cand c
    LEFT JOIN baselines b
      ON c.community = b.community AND c.size_bucket = b.size_bucket AND c.age_bucket = b.age_bucket
  ),
  dedup_author AS (
    SELECT
      *,
      row_number() OVER (PARTITION BY community ORDER BY residual_score DESC, created_at DESC) AS comm_rnk
    FROM scored
    WHERE author_rnk <= 2
  )
SELECT
  community,
  comm_rnk,
  did,
  rkey,
  created_at,
  engagers,
  expected_engagements,
  residual_score,
  community_score
FROM dedup_author
WHERE comm_rnk <= 200;

-- 5c. Attach text, politicalness, heat and labels for the kept rows only.
INSERT INTO catbird.community_items__stage
  (community, rank, item_uri, did, rkey, created_at, engagers, expected_engagements, residual_score, community_score, politicalness, heat, has_no_unauth_label, text_preview, updated_at)
WITH
  prof_no_unauth AS (
    SELECT did, max(has(self_labels, '!no-unauthenticated')) AS p_no_unauth
    FROM catbird.profiles
    WHERE is_deleted = 0 AND did IN (SELECT did FROM catbird.community_items__top)
    GROUP BY did
  ),
  post_meta AS (
    SELECT
      did,
      rkey,
      any(text) AS post_text,
      max(politicalness) AS post_pol,
      max(heat) AS post_heat,
      max(has(self_labels, '!no-unauthenticated')) AS post_no_unauth
    FROM catbird.posts
    WHERE is_deleted = 0 AND reply_parent = ''
      AND (did, rkey) IN (SELECT did, rkey FROM catbird.community_items__top)
    GROUP BY did, rkey
  )
SELECT
  t.community AS community,
  toUInt16(t.comm_rnk) AS rank,
  concat('at://', t.did, '/app.bsky.feed.post/', t.rkey) AS item_uri,
  t.did AS did,
  t.rkey AS rkey,
  t.created_at AS created_at,
  t.engagers AS engagers,
  t.expected_engagements AS expected_engagements,
  t.residual_score AS residual_score,
  t.community_score AS community_score,
  toFloat32(greatest(
    coalesce(pm.post_pol, 0.0),
    multiIf(match(lowerUTF8(coalesce(pm.post_text, '')), '$POL_REGEX'), 0.78, 0.05)
  )) AS politicalness,
  toFloat32(greatest(
    coalesce(pm.post_heat, 0.0),
    multiIf(match(lowerUTF8(coalesce(pm.post_text, '')), '$HEAT_REGEX'), 0.75, 0.06)
  )) AS heat,
  toUInt8(greatest(coalesce(pm.post_no_unauth, 0), coalesce(pnu.p_no_unauth, 0))) AS has_no_unauth_label,
  substringUTF8(coalesce(pm.post_text, ''), 1, 240) AS text_preview,
  now() AS updated_at
FROM catbird.community_items__top t
LEFT JOIN post_meta pm ON t.did = pm.did AND t.rkey = pm.rkey
LEFT JOIN prof_no_unauth pnu ON t.did = pnu.did;

-- 6. Refresh Community Browse Directory (accounts by role + feeds + starter packs, with hub/floor/ceiling filters)
INSERT INTO catbird.community_directory__stage
  (community, kind, role, rank, uri_or_did, handle_or_name, description, influence, adoption_count, hub_concentration, original_share, political_share, has_no_unauth_label, updated_at)
WITH
  kf_conc AS (
    SELECT did, max(score) AS max_comm_score, count() AS comm_count
    FROM catbird.known_for FINAL
    WHERE version = '$VERSION'
    GROUP BY did
  ),
  top_pi AS (
    SELECT *
    FROM (
      SELECT
        pi.community AS community,
        pi.role AS role,
        pi.did AS did,
        pi.influence AS influence,
        pi.followers_est + pi.engagers AS adoption_count,
        coalesce(kc.max_comm_score, 0.5) AS hub_concentration,
        pi.original_share AS original_share,
        pi.political_share AS political_share,
        row_number() OVER (PARTITION BY pi.community, pi.role ORDER BY pi.influence DESC) AS rnk
      FROM catbird.producer_influence__stage pi
      LEFT JOIN kf_conc kc ON pi.did = kc.did
      WHERE pi.followers_est >= 20
        AND pi.followers_est <= 250000
        AND coalesce(kc.max_comm_score, 0.5) >= 0.25
        AND pi.did NOT IN (SELECT did FROM catbird.visibility WHERE is_deleted = 0 AND hide_from_algorithmic = 1)
        AND pi.did NOT IN (SELECT did FROM catbird.refresh_phase2__kf WHERE hide_from_recs = 1)
        AND pi.did NOT IN (SELECT did FROM catbird.account_status WHERE active = 0)
    )
    WHERE rnk <= 25
  ),
  prof AS (
    SELECT
      did,
      argMax(display_name, rev) AS display_name,
      argMax(description, rev) AS description,
      max(has(self_labels, '!no-unauthenticated')) AS no_unauth
    FROM catbird.profiles
    WHERE is_deleted = 0 AND did IN (SELECT did FROM top_pi)
    GROUP BY did
  ),
  ident AS (
    SELECT did, argMax(handle, seq) AS handle
    FROM catbird.identities
    WHERE did IN (SELECT did FROM top_pi)
    GROUP BY did
  )
SELECT
  tp.community,
  'account' AS kind,
  tp.role,
  toUInt16(tp.rnk) AS rank,
  tp.did AS uri_or_did,
  coalesce(nullIf(id.handle, ''), nullIf(pr.display_name, ''), tp.did) AS handle_or_name,
  substringUTF8(coalesce(pr.description, ''), 1, 240) AS description,
  tp.influence,
  tp.adoption_count,
  tp.hub_concentration,
  tp.original_share,
  tp.political_share,
  toUInt8(coalesce(pr.no_unauth, 0)) AS has_no_unauth_label,
  now() AS updated_at
FROM top_pi tp
LEFT JOIN prof pr ON tp.did = pr.did
LEFT JOIN ident id ON tp.did = id.did;

-- 6b. Add custom feeds & starter packs per community (created by KnownFor producers or matching community keywords)
INSERT INTO catbird.community_directory__stage
  (community, kind, role, rank, uri_or_did, handle_or_name, description, influence, adoption_count, hub_concentration, original_share, political_share, has_no_unauth_label, updated_at)
WITH
  kf AS (
    SELECT did, community, score
    FROM catbird.known_for FINAL
    WHERE version = '$VERSION'
  ),
  feed_cands AS (
    SELECT
      k.community AS community,
      concat('at://', f.did, '/app.bsky.feed.generator/', f.rkey) AS uri_or_did,
      any(f.display_name) AS handle_or_name,
      substringUTF8(any(f.description), 1, 240) AS description,
      max(k.score) * 5.0 AS influence,
      row_number() OVER (PARTITION BY k.community ORDER BY max(k.score) DESC, uri_or_did ASC) AS rnk
    FROM catbird.feedgens f
    INNER JOIN kf k ON f.did = k.did
    WHERE f.is_deleted = 0 AND f.display_name != ''
    GROUP BY k.community, uri_or_did
  )
SELECT
  community,
  'feed' AS kind,
  'feed' AS role,
  toUInt16(rnk) AS rank,
  uri_or_did,
  handle_or_name,
  description,
  toFloat32(influence) AS influence,
  toUInt32(10) AS adoption_count,
  toFloat32(0.8) AS hub_concentration,
  toFloat32(1.0) AS original_share,
  toFloat32(0.05) AS political_share,
  toUInt8(0) AS has_no_unauth_label,
  now() AS updated_at
FROM feed_cands
WHERE rnk <= 10;

INSERT INTO catbird.community_directory__stage
  (community, kind, role, rank, uri_or_did, handle_or_name, description, influence, adoption_count, hub_concentration, original_share, political_share, has_no_unauth_label, updated_at)
WITH
  kf AS (
    SELECT did, community, score
    FROM catbird.known_for FINAL
    WHERE version = '$VERSION'
  ),
  pack_cands AS (
    SELECT
      k.community AS community,
      concat('at://', s.did, '/app.bsky.graph.starterpack/', s.rkey) AS uri_or_did,
      any(s.name) AS handle_or_name,
      substringUTF8(any(s.description), 1, 240) AS description,
      sum(k.score) AS influence,
      count() AS member_overlap,
      row_number() OVER (PARTITION BY k.community ORDER BY sum(k.score) DESC, uri_or_did ASC) AS rnk
    FROM catbird.starterpacks s
    LEFT JOIN (
      -- Only items of live, named starter packs can match.
      SELECT list_uri, subject
      FROM catbird.listitems
      WHERE is_deleted = 0
        AND list_uri IN (SELECT list_uri FROM catbird.starterpacks WHERE is_deleted = 0 AND name != '')
    ) li ON s.list_uri = li.list_uri
    INNER JOIN kf k ON (li.subject = k.did OR s.did = k.did)
    WHERE s.is_deleted = 0 AND s.name != ''
    GROUP BY k.community, uri_or_did
  )
SELECT
  community,
  'pack' AS kind,
  'pack' AS role,
  toUInt16(rnk) AS rank,
  uri_or_did,
  handle_or_name,
  description,
  toFloat32(influence) AS influence,
  toUInt32(greatest(member_overlap, 3)) AS adoption_count,
  toFloat32(0.85) AS hub_concentration,
  toFloat32(1.0) AS original_share,
  toFloat32(0.05) AS political_share,
  toUInt8(0) AS has_no_unauth_label,
  now() AS updated_at
FROM pack_cands
WHERE rnk <= 10;
SQL

# ---- check the stages --------------------------------------------------------------
problems=0
for t in "${TABLES[@]}"; do
  new_rows="$(ch -q "SELECT count() FROM catbird.${t}__stage")"
  old_rows="$(ch -q "SELECT count() FROM catbird.${t}")"
  echo "stage ${t}: ${new_rows} rows (serving now: ${old_rows})"
  if (( new_rows == 0 )); then
    echo "  refusing: the rebuilt ${t} is empty" >&2
    problems=1
  elif (( old_rows > 0 && new_rows * 100 < old_rows * MIN_ROW_RATIO_PCT )); then
    echo "  refusing: the rebuilt ${t} has under ${MIN_ROW_RATIO_PCT}% of the serving rows" >&2
    problems=1
  fi
done
if (( problems )); then
  echo "refresh $RUN_ID: stages failed the checks; serving tables left untouched" >&2
  summary >&2
  exit 1
fi

if [[ "$PUBLISH" != "1" ]]; then
  echo "refresh $RUN_ID: dry run, nothing published; stages kept as catbird.<table>__stage"
  summary
  exit 0
fi

# ---- publish ------------------------------------------------------------------------
# Record pre-exchange UUIDs before touching __prev or running EXCHANGE TABLES, and park
# existing __prev tables at __prev_old instead of dropping them up front. If publication
# is interrupted anywhere before completion, recover_interrupted_publish on the next run
# preserves any already-exchanged __stage tables as __prev and restores __prev_old for
# unexchanged tables before startup cleanup drops __stage.
ch -q "
  CREATE TABLE catbird.${PUBLISH_JOURNAL}
  ENGINE = MergeTree ORDER BY table_name AS
  SELECT
    serving.name AS table_name,
    serving.uuid AS old_serving_uuid,
    stage.uuid AS new_stage_uuid
  FROM (
    SELECT name, concat(name, '__stage') AS stage_name, uuid
    FROM system.tables
    WHERE database = 'catbird' AND name IN (${TABLES_SQL})
  ) AS serving
  INNER JOIN (
    SELECT name, uuid
    FROM system.tables
    WHERE database = 'catbird'
  ) AS stage ON serving.stage_name = stage.name"

journal_rows="$(ch -q "
  SELECT countIf(
    old_serving_uuid != toUUID('00000000-0000-0000-0000-000000000000')
    AND new_stage_uuid != toUUID('00000000-0000-0000-0000-000000000000')
    AND old_serving_uuid != new_stage_uuid
  )
  FROM catbird.${PUBLISH_JOURNAL}")"
if (( journal_rows != ${#TABLES[@]} )); then
  echo "refresh $RUN_ID: expected ${#TABLES[@]} valid tables in publish journal, found ${journal_rows}; aborting publish" >&2
  ch -q "DROP TABLE IF EXISTS catbird.${PUBLISH_JOURNAL} SYNC"
  summary >&2
  exit 1
fi

PUBLISH_STATE="publishing"
for t in "${TABLES[@]}"; do
  prev_uuid="$(table_uuid "${t}__prev")"
  if [[ -n "$prev_uuid" ]]; then
    ch -q "DROP TABLE IF EXISTS catbird.${t}__prev_old SYNC"
    ch -q "RENAME TABLE catbird.${t}__prev TO catbird.${t}__prev_old"
  fi
done
{
  for t in "${TABLES[@]}"; do
    echo "EXCHANGE TABLES catbird.${t} AND catbird.${t}__stage;"
  done
  for t in "${TABLES[@]}"; do
    echo "RENAME TABLE catbird.${t}__stage TO catbird.${t}__prev;"
  done
} | ch --multiquery

PUBLISH_STATE="post_publish"
for t in "${TABLES[@]}"; do
  ch -q "DROP TABLE IF EXISTS catbird.${t}__prev_old SYNC"
done
ch -q "DROP TABLE IF EXISTS catbird.${PUBLISH_JOURNAL} SYNC"
for h in "${HELPERS[@]}"; do
  ch -q "DROP TABLE IF EXISTS catbird.${h} SYNC"
done
echo "refresh $RUN_ID: published; previous tables kept as catbird.<table>__prev"
summary
