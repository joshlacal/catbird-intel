#!/usr/bin/env bash
# Refresh localized cluster trending topics in ClickHouse `catbird` DB on netcup:
#   1. catbird.cluster_trend_candidates (per-community 6h bursts vs 7d/27-bucket baseline)
#   2. catbird.scene_trend_candidates   (per-scene_slug rollups for sparse clusters)
#   3. catbird.cluster_trend_posts      (scoped trend-feed skeletons, up to 60 posts/trend)
#
# Benchmarked on live netcup ClickHouse (8 vCPU, 15 GiB RAM, 0 swap, --max_threads=4,
# --max_memory_usage=2000000000) across all 548 S17-clean cand5-full-matched communities:
#   - anchors (rank=0 + post_counts): 4.14s, 1.14 GiB peak
#   - links (single-pass partial_merge): 9.73s, 1.27 GiB peak
#   - tags: 3.43s, 512 MiB peak
#   - entities/bigrams (two-phase pruned): 10.06s, 730 MiB peak
#   Total: ~27.4s wall time, <=1.27 GiB peak RAM.
#
# Uses atomic stage -> check -> EXCHANGE TABLES publish (never truncates live serving tables).
#
# Knobs (environment):
#   INTEL_COMMUNITY_VERSION        explicit known_for version (default: cand5-full-matched)
#   TRENDS_ONLY_S17_CLEAN=1        1 = 548 S17-clean comms (default); 0 = all non-junk/non-adult
#   TRENDS_PUBLISH=1               0 = dry-run stages only, no EXCHANGE TABLES swap
#   TRENDS_MAX_MEMORY_BYTES        ClickHouse per-query memory cap (default 2000000000 = 2 GB)
#   TRENDS_SPILL_BYTES             external GROUP BY/ORDER BY spill threshold (default 800000000)
#   TRENDS_MAX_THREADS             query threads (default 4, protects ingest & serving)
set -euo pipefail

# Never pick version via alphabetical `ORDER BY version DESC LIMIT 1` ('v20261019' > 'cand5-full-matched'!).
# Prefer explicit arg/env, else pick the version with the largest community cardinality.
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

ONLY_S17="${TRENDS_ONLY_S17_CLEAN:-1}"
PUBLISH="${TRENDS_PUBLISH:-1}"
RUN_ID="cluster-trends-$(date -u +%Y%m%dT%H%M%SZ)-$$"
TABLES=(cluster_trend_candidates scene_trend_candidates cluster_trend_posts)
HELPERS=(cluster_trends__kf cluster_trends__activity cluster_trends__raw cluster_trends__ent_cand)

# Prevent concurrent refreshes from competing for ClickHouse memory.
exec 9<"${BASH_SOURCE[0]}"
if ! flock -n 9; then
  echo "Another cluster-trends refresh holds the lock; skipping" >&2
  exit 0
fi

CH=(clickhouse-client
  --max_memory_usage="${TRENDS_MAX_MEMORY_BYTES:-2000000000}"
  --max_bytes_before_external_group_by="${TRENDS_SPILL_BYTES:-800000000}"
  --max_bytes_before_external_sort="${TRENDS_SPILL_BYTES:-800000000}"
  --join_algorithm=partial_merge
  --max_threads="${TRENDS_MAX_THREADS:-4}"
  --log_comment="$RUN_ID")
ch() { "${CH[@]}" "$@"; }

summary() {
  ch -q "SYSTEM FLUSH LOGS" >/dev/null 2>&1 || true
  ch --param_run_id="$RUN_ID" <<'SQL' 2>/dev/null || true
    SELECT
      toString(event_time) AS at,
      if(type = 'QueryFinish', 'ok', 'FAILED') AS result,
      round(query_duration_ms / 1000, 2) AS seconds,
      formatReadableSize(memory_usage) AS peak_memory,
      written_rows,
      substring(replaceRegexpAll(query, '\\s+', ' '), 1, 75) AS statement
    FROM system.query_log
    WHERE log_comment = {run_id:String} AND type != 'QueryStart' AND query_kind IN ('Insert', 'Create')
      AND event_date >= yesterday()
    ORDER BY event_time_microseconds
    FORMAT TSV
SQL
}
trap 'echo "cluster-trends $RUN_ID FAILED; serving tables untouched" >&2; summary >&2' ERR

if [[ "$ONLY_S17" != "0" && "$ONLY_S17" != "1" ]]; then
  echo "TRENDS_ONLY_S17_CLEAN must be 0 or 1" >&2
  exit 1
fi

# Double-escaped \\b so ClickHouse --param_* parses literal \b (0x5C 0x62), not ASCII backspace (0x08).
POL_REGEX='\\b(trump|biden|kamala|harris|vance|walz|desantis|obama|pelosi|schumer|mcconnell|aoc|bernie|sanders|maga|democrat|democrats|republican|republicans|gop|dnc|rnc|liberal|liberals|conservative|conservatives|leftist|right-wing|far-right|fascist|fascism|authoritarian|antifa|woke|dei|scotus|supreme court|congress|senate|filibuster|impeach|ballot|midterms|electoral|polling|pollster|gerrymander|white house|doj|ice raids|deportation|tariffs|zionist|intifada|netanyahu|hamas|idf|gaza|kremlin|putin|zelensky|nato|starmer|tories|labour|badenoch|reform uk)\\b'
HEAT_REGEX='\\b(idiot|idiots|moron|morons|scumbag|disgusting|pathetic|coward|cowards|evil|vile|despicable|trash|clown|clowns|liar|liars|corrupt|grifter|grifters|traitor|traitors|braindead|delusional|unhinged|deranged|hypocrite|bootlicker|shill|hack|nazis|bigot|embarrassing|shameful|ridiculous|absurd|laughable|dishonest|bad faith|gaslighting|propaganda|disgrace|outrageous|incompetent|malpractice|complicit|cowardice|ratioed|cope harder|utterly clueless|worst take)\\b'

echo "cluster-trends $RUN_ID: version=$VERSION only_s17=$ONLY_S17 publish=$PUBLISH"

for h in "${HELPERS[@]}"; do
  ch -q "DROP TABLE IF EXISTS catbird.${h} SYNC"
done
for t in "${TABLES[@]}"; do
  ch -q "DROP TABLE IF EXISTS catbird.${t}__stage SYNC"
  ch -q "CREATE TABLE catbird.${t}__stage AS catbird.${t}"
done

# Single-quoted heredoc (<<'SQL') preserves every SQL regex escape (\\b, \\S+, \\.) verbatim.
# Runtime values are bound strictly via ClickHouse query parameters (--param_*).
ch --multiquery \
  --param_version="$VERSION" \
  --param_only_s17="$ONLY_S17" \
  --param_pol_regex="$POL_REGEX" \
  --param_heat_regex="$HEAT_REGEX" <<'SQL'
-- 0a. Materialize eligible KnownFor membership ONCE so multi-channel queries never build
--     duplicate right-side hash-join tables in ClickHouse RAM.
CREATE TABLE catbird.cluster_trends__kf
(
    did               String,
    community         UInt32,
    rank              UInt8,
    score             Float32,
    community_label   String,
    macro_category    LowCardinality(String),
    scene_slug        LowCardinality(String),
    is_political_comm UInt8
)
ENGINE = MergeTree
ORDER BY (did, community);

INSERT INTO catbird.cluster_trends__kf
SELECT
  k.did,
  k.community,
  k.rank,
  k.score,
  m.label,
  m.macro_category,
  m.scene_slug,
  m.is_political
FROM catbird.known_for k FINAL
INNER JOIN catbird.community_meta m FINAL ON k.community = m.community
WHERE k.version = {version:String}
  AND k.rank < 3
  AND k.hide_from_recs = false
  AND m.is_junk = 0
  AND m.is_adult = 0
  AND ({only_s17:UInt8} = 0 OR m.is_s17_clean = 1)
  AND k.did NOT IN (SELECT did FROM catbird.v_inactive_accounts)
  AND k.did NOT IN (SELECT did FROM catbird.v_hidden_from_algorithms);

-- 0b. Per-community active author counts in the 6h window (for normalization & sparse-cluster detection).
CREATE TABLE catbird.cluster_trends__activity
(
    community            UInt32,
    community_authors_6h UInt32,
    community_posts_6h   UInt32
)
ENGINE = MergeTree
ORDER BY community;

INSERT INTO catbird.cluster_trends__activity
SELECT
  k.community,
  toUInt32(uniqExact(p.did)) AS community_authors_6h,
  toUInt32(count()) AS community_posts_6h
FROM catbird.posts p
INNER JOIN catbird.cluster_trends__kf k ON p.did = k.did
WHERE p.rkey_date >= toDate(now() - INTERVAL 6 HOUR)
  AND p.indexed_at >= now() - INTERVAL 6 HOUR
  AND p.is_deleted = 0
GROUP BY k.community;

-- 0c. Unified raw candidate staging table across all 4 channels before specificity & ranking.
CREATE TABLE catbird.cluster_trends__raw
(
    community           UInt32,
    channel             LowCardinality(String),
    signal_key          String,
    dedup_key           String,
    display_label       String,
    authors_6h          UInt32,
    posts_6h            UInt32,
    expected_authors_6h Float32,
    burst_z             Float32,
    lift                Float32,
    engagers_6h         UInt32,
    likes_6h            UInt32,
    reposts_6h          UInt32,
    quote_authors_6h    UInt32,
    reply_authors_6h    UInt32,
    global_replies      UInt64,
    global_quotes       UInt64,
    dunk_ratio          Float32,
    global_dunk_ratio   Float32,
    political_share     Float32,
    heat_mean           Float32,
    anchor_uri          String,
    anchor_author_did   String,
    post_uris           Array(String),
    author_dids         Array(String)
)
ENGINE = MergeTree
ORDER BY (channel, dedup_key, community);

-- 1. CHANNEL A: Anchor posts / quote-storms / repost-storms (rank=0 engagements + quotes/replies + post_counts)
INSERT INTO catbird.cluster_trends__raw
WITH
  kf0 AS (
    SELECT did, community FROM catbird.cluster_trends__kf WHERE rank = 0
  ),
  eng_6h AS (
    SELECT
      k.community AS community,
      concat('at://', e.subject_did, '/app.bsky.feed.post/', e.subject_rkey) AS anchor_uri,
      e.subject_did AS subject_did,
      e.subject_rkey AS subject_rkey,
      toUInt32(uniqExact(e.did)) AS engagers_6h,
      toUInt32(uniqExactIf(e.did, e.kind = 'like')) AS likes_6h,
      toUInt32(uniqExactIf(e.did, e.kind = 'repost')) AS reposts_6h
    FROM catbird.engagements e
    INNER JOIN kf0 k ON e.did = k.did
    WHERE e.rkey_date >= toDate(now() - INTERVAL 6 HOUR)
      AND e.indexed_at >= now() - INTERVAL 6 HOUR
      AND e.is_deleted = 0
      AND e.subject_collection = 'app.bsky.feed.post'
      AND e.did != e.subject_did
    GROUP BY community, anchor_uri, subject_did, subject_rkey
    HAVING reposts_6h >= 3 OR engagers_6h >= 12
  ),
  qr_6h AS (
    SELECT
      k.community AS community,
      ref_uri AS anchor_uri,
      toUInt32(uniqExactIf(p.did, ref_kind = 'quote')) AS quote_authors_6h,
      toUInt32(uniqExactIf(p.did, ref_kind = 'reply')) AS reply_authors_6h,
      arraySlice(groupUniqArray(concat('at://', p.did, '/app.bsky.feed.post/', p.rkey)), 1, 35) AS qr_uris,
      arraySlice(groupUniqArray(p.did), 1, 35) AS qr_dids
    FROM catbird.posts p
    INNER JOIN kf0 k ON p.did = k.did
    ARRAY JOIN [p.quote_uri, p.reply_root] AS ref_uri, ['quote', 'reply'] AS ref_kind
    WHERE p.rkey_date >= toDate(now() - INTERVAL 6 HOUR)
      AND p.indexed_at >= now() - INTERVAL 6 HOUR
      AND p.is_deleted = 0
      AND ref_uri != ''
      AND startsWith(ref_uri, 'at://')
      AND extract(ref_uri, '^at://([^/]+)/') != p.did
    GROUP BY community, anchor_uri
    HAVING quote_authors_6h >= 2 OR reply_authors_6h >= 4
  ),
  -- Merge engagement anchors and quote/reply anchors via UNION ALL + GROUP BY rather than
  -- FULL OUTER JOIN so default ClickHouse join_use_nulls=0 never coerces unmatched quote-only
  -- rows to community=0 (Swifties) / anchor_uri=''.
  cands AS (
    SELECT
      community,
      anchor_uri,
      extract(anchor_uri, '^at://([^/]+)/') AS subject_did,
      extract(anchor_uri, '/([^/]+)$') AS subject_rkey,
      max(engagers_6h) AS engagers_6h,
      max(likes_6h) AS likes_6h,
      max(reposts_6h) AS reposts_6h,
      max(quote_authors_6h) AS quote_authors_6h,
      max(reply_authors_6h) AS reply_authors_6h,
      arraySlice(arrayDistinct(arrayFlatten(groupArray(qr_uris))), 1, 35) AS qr_uris,
      arraySlice(arrayDistinct(arrayFlatten(groupArray(qr_dids))), 1, 35) AS qr_dids
    FROM (
      SELECT
        community,
        anchor_uri,
        engagers_6h,
        likes_6h,
        reposts_6h,
        toUInt32(0) AS quote_authors_6h,
        toUInt32(0) AS reply_authors_6h,
        CAST([], 'Array(String)') AS qr_uris,
        CAST([], 'Array(String)') AS qr_dids
      FROM eng_6h
      UNION ALL
      SELECT
        community,
        anchor_uri,
        toUInt32(0) AS engagers_6h,
        toUInt32(0) AS likes_6h,
        toUInt32(0) AS reposts_6h,
        quote_authors_6h,
        reply_authors_6h,
        qr_uris,
        qr_dids
      FROM qr_6h
    )
    GROUP BY community, anchor_uri
    -- Suppress pure reply-only mutual banter ("Good morning friends!" with 0 quotes and <=1 repost).
    HAVING (reposts_6h >= 3 OR quote_authors_6h >= 2)
  ),
  pc AS (
    SELECT uri, sum(replies) AS global_replies, sum(quotes) AS global_quotes
    FROM catbird.post_counts
    WHERE uri IN (SELECT anchor_uri FROM cands)
    GROUP BY uri
  ),
  ap AS (
    SELECT
      did,
      rkey,
      argMax(text, rev) AS text,
      argMax(external_uri, rev) AS ext_uri,
      argMax(indexed_at, rev) AS post_ts,
      argMax(politicalness, rev) AS pol,
      argMax(heat, rev) AS heat,
      argMax(is_deleted, rev) AS del
    FROM catbird.posts
    WHERE (did, rkey) IN (SELECT subject_did, subject_rkey FROM cands)
    GROUP BY did, rkey
    HAVING del = 0 AND lengthUTF8(text) >= 16 AND dateDiff('hour', post_ts, now()) <= 36
  )
SELECT
  c.community,
  'anchor' AS channel,
  c.anchor_uri AS signal_key,
  -- If the anchor links a canonical external URL (e.g. YouTube trailer), key dedup by that URL so
  -- link bursts in sibling clusters deduplicate cleanly with anchor bursts!
  if(
    ap.ext_uri != '' AND startsWith(ap.ext_uri, 'http') AND NOT match(ap.ext_uri, '^https?://(www\\.|m\\.)?(bsky\\.app|tenor\\.com|media\\.tenor\\.com|giphy\\.com)'),
    concat('url:', lower(
      if(match(ap.ext_uri, '^https?://(www\\.|m\\.)?youtube\\.com/watch\\?'),
         concat('youtube.com/watch?v=', extract(ap.ext_uri, '[?&]v=([A-Za-z0-9_-]{11})')),
         if(match(ap.ext_uri, '^https?://youtu\\.be/'),
            concat('youtube.com/watch?v=', extract(ap.ext_uri, 'youtu\\.be/([A-Za-z0-9_-]{11})')),
            replaceRegexpOne(replaceRegexpOne(replaceRegexpOne(ap.ext_uri, '^https?://(www\\.|m\\.|mobile\\.|amp\\.)?', ''), '[?#].*$', ''), '/$', '')
         )
      )
    )),
    concat('anchor:', c.anchor_uri)
  ) AS dedup_key,
  substringUTF8(replaceRegexpAll(ap.text, '[\\r\\n]+', ' '), 1, 96) AS display_label,
  greatest(c.engagers_6h, c.quote_authors_6h + c.reply_authors_6h) AS authors_6h,
  c.engagers_6h + c.quote_authors_6h + c.reply_authors_6h AS posts_6h,
  toFloat32(0.0) AS expected_authors_6h,
  toFloat32((c.reposts_6h * 2.5 + c.quote_authors_6h * 3.0 + c.likes_6h * 0.6 + least(c.reply_authors_6h, 5) * 0.4)
    / sqrt(greatest(coalesce(act.community_authors_6h, 10), 10))) AS burst_z,
  toFloat32((greatest(c.engagers_6h, c.quote_authors_6h + c.reply_authors_6h) + 0.5) / 0.5) AS lift,
  c.engagers_6h,
  c.likes_6h,
  c.reposts_6h,
  c.quote_authors_6h,
  c.reply_authors_6h,
  coalesce(pc.global_replies, toUInt64(0)) AS global_replies,
  coalesce(pc.global_quotes, toUInt64(0)) AS global_quotes,
  toFloat32((c.quote_authors_6h + c.reply_authors_6h) / greatest(c.likes_6h + c.reposts_6h, 1)) AS dunk_ratio,
  toFloat32((coalesce(pc.global_replies, 0) + coalesce(pc.global_quotes, 0) * 1.5) / greatest(c.likes_6h + c.reposts_6h * 2, 1)) AS global_dunk_ratio,
  toFloat32(greatest(ap.pol, if(match(lowerUTF8(ap.text), {pol_regex:String}), 0.85, 0.0))) AS political_share,
  toFloat32(greatest(ap.heat, if(match(lowerUTF8(ap.text), {heat_regex:String}), 0.75, 0.0))) AS heat_mean,
  c.anchor_uri,
  c.subject_did AS anchor_author_did,
  arrayConcat([c.anchor_uri], c.qr_uris) AS post_uris,
  arrayConcat([c.subject_did], c.qr_dids) AS author_dids
FROM cands c
INNER JOIN ap ON c.subject_did = ap.did AND c.subject_rkey = ap.rkey
LEFT JOIN pc ON c.anchor_uri = pc.uri
LEFT JOIN catbird.cluster_trends__activity act ON c.community = act.community;

-- 2. CHANNEL B: Spiking external_uri / facet_links (6h vs 7d 27-bucket baseline, 1 vote/author)
INSERT INTO catbird.cluster_trends__raw
WITH
  kf0 AS (
    SELECT did, community FROM catbird.cluster_trends__kf WHERE rank = 0
  ),
  raw_links AS (
    SELECT
      k.community AS community,
      p.did AS did,
      p.indexed_at AS ts,
      concat('at://', p.did, '/app.bsky.feed.post/', p.rkey) AS post_uri,
      p.text AS text,
      p.politicalness AS pol,
      p.heat AS heat,
      lower(
        if(match(raw_url, '^https?://(www\\.|m\\.)?youtube\\.com/watch\\?'),
           concat('youtube.com/watch?v=', extract(raw_url, '[?&]v=([A-Za-z0-9_-]{11})')),
           if(match(raw_url, '^https?://youtu\\.be/'),
              concat('youtube.com/watch?v=', extract(raw_url, 'youtu\\.be/([A-Za-z0-9_-]{11})')),
              replaceRegexpOne(replaceRegexpOne(replaceRegexpOne(raw_url, '^https?://(www\\.|m\\.|mobile\\.|amp\\.)?', ''), '[?#].*$', ''), '/$', '')
           )
        )
      ) AS canon_url
    FROM catbird.posts p
    INNER JOIN kf0 k ON p.did = k.did
    ARRAY JOIN arrayDistinct(arrayFilter(u -> startsWith(u, 'http'), arrayConcat([p.external_uri], p.facet_links))) AS raw_url
    WHERE p.rkey_date >= toDate(now() - INTERVAL 7 DAY)
      AND p.indexed_at >= now() - INTERVAL 7 DAY
      AND p.is_deleted = 0
      AND (p.external_uri != '' OR notEmpty(p.facet_links))
  )
SELECT
  community,
  'link' AS channel,
  canon_url AS signal_key,
  concat('url:', canon_url) AS dedup_key,
  canon_url AS display_label,
  toUInt32(uniqExactIf(did, ts >= now() - INTERVAL 6 HOUR)) AS authors_6h,
  toUInt32(countIf(ts >= now() - INTERVAL 6 HOUR)) AS posts_6h,
  toFloat32(uniqIf((did, intDiv(toUnixTimestamp(ts), 21600)), ts < now() - INTERVAL 6 HOUR) / 27.0) AS expected_authors_6h,
  toFloat32((authors_6h - expected_authors_6h) / sqrt(greatest(expected_authors_6h, 0.25))) AS burst_z,
  toFloat32((authors_6h + 0.5) / (expected_authors_6h + 0.5)) AS lift,
  toUInt32(0), toUInt32(0), toUInt32(0), toUInt32(0), toUInt32(0),
  toUInt64(0), toUInt64(0), toFloat32(0.0), toFloat32(0.0),
  toFloat32(avgIf(greatest(pol, if(match(lowerUTF8(text), {pol_regex:String}), 0.85, 0.0)), ts >= now() - INTERVAL 6 HOUR)) AS political_share,
  toFloat32(avgIf(greatest(heat, if(match(lowerUTF8(text), {heat_regex:String}), 0.75, 0.0)), ts >= now() - INTERVAL 6 HOUR)) AS heat_mean,
  '' AS anchor_uri,
  '' AS anchor_author_did,
  arraySlice(groupUniqArrayIf(post_uri, ts >= now() - INTERVAL 6 HOUR), 1, 40) AS post_uris,
  arraySlice(groupUniqArrayIf(did, ts >= now() - INTERVAL 6 HOUR), 1, 40) AS author_dids
FROM raw_links
WHERE length(canon_url) >= 8
  AND position(canon_url, '/') > 0
  AND NOT match(canon_url, '^(bsky\\.app|tenor\\.com|media\\.tenor\\.com|giphy\\.com|t\\.co|bit\\.ly|tinyurl\\.com|twitch\\.tv|ko-fi\\.com|patreon\\.com|etsy\\.com|linktr\\.ee|carrd\\.co|discord\\.gg|bsky\\.social|open\\.spotify\\.com|youtube\\.com/watch\\?v=$)')
GROUP BY community, canon_url
HAVING authors_6h >= 2
   AND lift >= 2.5
   AND burst_z >= 3.0;

-- 3. CHANNEL C: Spiking facet_tags (6h vs 7d 27-bucket baseline, 1 vote/author)
INSERT INTO catbird.cluster_trends__raw
WITH
  cand_6h AS (
    SELECT
      k.community AS community,
      lower(replaceRegexpOne(trim(raw_tag), '^#', '')) AS tag,
      toUInt32(uniqExact(p.did)) AS authors_6h,
      toUInt32(count()) AS posts_6h,
      toFloat32(avg(greatest(p.politicalness, if(match(lowerUTF8(p.text), {pol_regex:String}), 0.85, 0.0)))) AS political_share,
      toFloat32(avg(greatest(p.heat, if(match(lowerUTF8(p.text), {heat_regex:String}), 0.75, 0.0)))) AS heat_mean,
      arraySlice(groupUniqArray(concat('at://', p.did, '/app.bsky.feed.post/', p.rkey)), 1, 40) AS post_uris,
      arraySlice(groupUniqArray(p.did), 1, 40) AS author_dids
    FROM catbird.posts p
    INNER JOIN catbird.cluster_trends__kf k ON p.did = k.did
    ARRAY JOIN arrayDistinct(p.facet_tags) AS raw_tag
    WHERE p.rkey_date >= toDate(now() - INTERVAL 6 HOUR)
      AND p.indexed_at >= now() - INTERVAL 6 HOUR
      AND p.is_deleted = 0
      AND notEmpty(p.facet_tags)
    GROUP BY community, tag
    HAVING authors_6h >= 3
       AND lengthUTF8(tag) BETWEEN 2 AND 48
       AND tag NOT IN ('monday','tuesday','wednesday','thursday','friday','saturday','sunday',
                       'goodmorning','humpday','mondaymotivation','throwbackthursday','tbt','ff','followfriday',
                       'artshare','promosky','selfpromo')
  ),
  base_7d AS (
    SELECT
      k.community AS community,
      lower(replaceRegexpOne(trim(raw_tag), '^#', '')) AS tag,
      uniq((p.did, intDiv(toUnixTimestamp(p.indexed_at), 21600))) / 27.0 AS expected_6h
    FROM catbird.posts p
    INNER JOIN catbird.cluster_trends__kf k ON p.did = k.did
    ARRAY JOIN arrayDistinct(p.facet_tags) AS raw_tag
    WHERE p.rkey_date >= toDate(now() - INTERVAL 7 DAY)
      AND p.indexed_at >= now() - INTERVAL 7 DAY
      AND p.indexed_at < now() - INTERVAL 6 HOUR
      AND p.is_deleted = 0
      AND notEmpty(p.facet_tags)
      AND (k.community, lower(replaceRegexpOne(trim(raw_tag), '^#', ''))) IN (SELECT community, tag FROM cand_6h)
    GROUP BY community, tag
  )
SELECT
  c.community,
  'tag' AS channel,
  concat('#', c.tag) AS signal_key,
  concat('tok:', c.tag) AS dedup_key,
  concat('#', c.tag) AS display_label,
  c.authors_6h,
  c.posts_6h,
  toFloat32(coalesce(b.expected_6h, 0.0)) AS expected_authors_6h,
  toFloat32((c.authors_6h - coalesce(b.expected_6h, 0.0)) / sqrt(greatest(coalesce(b.expected_6h, 0.0), 0.5))) AS burst_z,
  toFloat32((c.authors_6h + 0.5) / (coalesce(b.expected_6h, 0.0) + 0.5)) AS lift,
  toUInt32(0), toUInt32(0), toUInt32(0), toUInt32(0), toUInt32(0),
  toUInt64(0), toUInt64(0), toFloat32(0.0), toFloat32(0.0),
  c.political_share,
  c.heat_mean,
  '' AS anchor_uri,
  '' AS anchor_author_did,
  c.post_uris,
  c.author_dids
FROM cand_6h c
LEFT JOIN base_7d b ON c.community = b.community AND c.tag = b.tag
WHERE (c.authors_6h + 0.5) / (coalesce(b.expected_6h, 0.0) + 0.5) >= 2.2
  AND (c.authors_6h - coalesce(b.expected_6h, 0.0)) / sqrt(greatest(coalesce(b.expected_6h, 0.0), 0.5)) >= 2.5;

-- 4. CHANNEL D: Spiking capitalized entity / bigram tokens (two-phase pruned: 6h cands -> 7d baseline)
CREATE TABLE catbird.cluster_trends__ent_cand
(
    community       UInt32,
    norm_tok        String,
    display_tok     String,
    authors_6h      UInt32,
    posts_6h        UInt32,
    political_share Float32,
    heat_mean       Float32,
    post_uris       Array(String),
    author_dids     Array(String)
)
ENGINE = MergeTree
ORDER BY (community, norm_tok);

INSERT INTO catbird.cluster_trends__ent_cand
SELECT
  k.community AS community,
  lower(trim(tok)) AS norm_tok,
  topK(1)(trim(tok))[1] AS display_tok,
  toUInt32(uniqExact(p.did)) AS authors_6h,
  toUInt32(count()) AS posts_6h,
  toFloat32(avg(greatest(p.politicalness, if(match(lowerUTF8(p.text), {pol_regex:String}), 0.85, 0.0)))) AS political_share,
  toFloat32(avg(greatest(p.heat, if(match(lowerUTF8(p.text), {heat_regex:String}), 0.75, 0.0)))) AS heat_mean,
  arraySlice(groupUniqArray(concat('at://', p.did, '/app.bsky.feed.post/', p.rkey)), 1, 40) AS post_uris,
  arraySlice(groupUniqArray(p.did), 1, 40) AS author_dids
FROM catbird.posts p
INNER JOIN catbird.cluster_trends__kf k ON p.did = k.did
ARRAY JOIN arrayDistinct(
  arrayConcat(
    extractAll(replaceRegexpAll(replaceRegexpAll(p.text, 'https?://\\S+', ' '), '@[A-Za-z0-9._-]+', ' '),
      '\\b([A-Z][a-zA-Z0-9\'-]{1,20}(?:\\s+(?:[A-Z][a-zA-Z0-9\'-]{1,20}|[0-9]{1,4})){1,2})\\b'),
    extractAll(replaceRegexpAll(replaceRegexpAll(p.text, 'https?://\\S+', ' '), '@[A-Za-z0-9._-]+', ' '),
      '\\b([A-Z][a-z]{3,20}|[A-Z]{2,6}|[a-z]+[A-Z][a-zA-Z0-9]{1,20})\\b')
  )
) AS tok
WHERE p.rkey_date >= toDate(now() - INTERVAL 6 HOUR)
  AND p.indexed_at >= now() - INTERVAL 6 HOUR
  AND p.is_deleted = 0
  AND length(p.text) >= 12
GROUP BY community, norm_tok
HAVING authors_6h >= 3
   AND lengthUTF8(norm_tok) BETWEEN 3 AND 42
   AND NOT match(norm_tok, '^[0-9]+$')
   AND norm_tok NOT IN (
     'this','that','there','they','them','their','these','those','what','when','where','which','while',
     'with','from','into','just','like','have','been','were','will','would','could','should',
     'about','after','before','still','really','very','more','most','some','many','much','every',
     'also','only','even','here','then','than','well','good','great','best','love','happy',
     'morning','today','tonight','tomorrow','yesterday','week','year','time','people','everyone',
     'thanks','thank','please','sorry','maybe','never','always','think','know','make','makes','going',
     'monday','tuesday','wednesday','thursday','friday','saturday','sunday','whenever','right','left',
     'happy wednesday','good morning','happy birthday','thank you','good morning friends','hump day',
     'yeah','okay','true','sure','actually','literally','honestly','seriously','pretty','another',
     'first','last','next','back','down','over','under','again','because','since','though',
     'someone','something','anything','nothing','everything','anyone','nobody','everybody',
     'look','looks','looking','feel','feels','want','need','work','working','play','playing',
     'watch','watching','read','reading','check','post','posting','thread','quote','reply',
     'bluesky','twitter','lmao','lmfao','omg','wtf','tbh','idk','imo','imho','fyi','psa','til','wip','irl','rn'
   );

INSERT INTO catbird.cluster_trends__raw
WITH
  base_7d AS (
    SELECT
      k.community AS community,
      lower(trim(tok)) AS norm_tok,
      uniq((p.did, intDiv(toUnixTimestamp(p.indexed_at), 21600))) / 27.0 AS expected_6h
    FROM catbird.posts p
    INNER JOIN catbird.cluster_trends__kf k ON p.did = k.did
    ARRAY JOIN arrayDistinct(
      arrayConcat(
        extractAll(replaceRegexpAll(replaceRegexpAll(p.text, 'https?://\\S+', ' '), '@[A-Za-z0-9._-]+', ' '),
          '\\b([A-Z][a-zA-Z0-9\'-]{1,20}(?:\\s+(?:[A-Z][a-zA-Z0-9\'-]{1,20}|[0-9]{1,4})){1,2})\\b'),
        extractAll(replaceRegexpAll(replaceRegexpAll(p.text, 'https?://\\S+', ' '), '@[A-Za-z0-9._-]+', ' '),
          '\\b([A-Z][a-z]{3,20}|[A-Z]{2,6}|[a-z]+[A-Z][a-zA-Z0-9]{1,20})\\b')
      )
    ) AS tok
    WHERE p.rkey_date >= toDate(now() - INTERVAL 7 DAY)
      AND p.indexed_at >= now() - INTERVAL 7 DAY
      AND p.indexed_at < now() - INTERVAL 6 HOUR
      AND p.is_deleted = 0
      AND length(p.text) >= 12
      AND (k.community, lower(trim(tok))) IN (SELECT community, norm_tok FROM catbird.cluster_trends__ent_cand)
    GROUP BY community, norm_tok
  )
SELECT
  c.community,
  'entity' AS channel,
  c.display_tok AS signal_key,
  concat('tok:', c.norm_tok) AS dedup_key,
  c.display_tok AS display_label,
  c.authors_6h,
  c.posts_6h,
  toFloat32(coalesce(b.expected_6h, 0.0)) AS expected_authors_6h,
  toFloat32((c.authors_6h - coalesce(b.expected_6h, 0.0)) / sqrt(greatest(coalesce(b.expected_6h, 0.0), 0.5))) AS burst_z,
  toFloat32((c.authors_6h + 0.5) / (coalesce(b.expected_6h, 0.0) + 0.5)) AS lift,
  toUInt32(0), toUInt32(0), toUInt32(0), toUInt32(0), toUInt32(0),
  toUInt64(0), toUInt64(0), toFloat32(0.0), toFloat32(0.0),
  c.political_share,
  c.heat_mean,
  '' AS anchor_uri,
  '' AS anchor_author_did,
  c.post_uris,
  c.author_dids
FROM catbird.cluster_trends__ent_cand c
LEFT JOIN base_7d b ON c.community = b.community AND c.norm_tok = b.norm_tok
WHERE (c.authors_6h + 0.5) / (coalesce(b.expected_6h, 0.0) + 0.5) >= 2.8
  AND (c.authors_6h - coalesce(b.expected_6h, 0.0)) / sqrt(greatest(coalesce(b.expected_6h, 0.0), 0.5)) >= 3.2;

-- 5. Compute cluster_specificity + composite rank_score and populate catbird.cluster_trend_candidates__stage
INSERT INTO catbird.cluster_trend_candidates__stage
WITH
  spread AS (
    SELECT dedup_key, sum(authors_6h) AS fleet_authors_6h, uniq(community) AS spread_comms
    FROM catbird.cluster_trends__raw
    GROUP BY dedup_key
  ),
  scored AS (
    SELECT
      r.community AS community,
      r.channel AS channel,
      r.signal_key AS signal_key,
      r.dedup_key AS dedup_key,
      r.display_label AS display_label,
      r.authors_6h AS authors_6h,
      r.posts_6h AS posts_6h,
      r.expected_authors_6h AS expected_authors_6h,
      r.burst_z AS burst_z,
      r.lift AS lift,
      r.engagers_6h AS engagers_6h,
      r.likes_6h AS likes_6h,
      r.reposts_6h AS reposts_6h,
      r.quote_authors_6h AS quote_authors_6h,
      r.reply_authors_6h AS reply_authors_6h,
      r.global_replies AS global_replies,
      r.global_quotes AS global_quotes,
      r.dunk_ratio AS dunk_ratio,
      r.global_dunk_ratio AS global_dunk_ratio,
      r.political_share AS political_share,
      r.heat_mean AS heat_mean,
      r.anchor_uri AS anchor_uri,
      r.anchor_author_did AS anchor_author_did,
      r.post_uris AS post_uris,
      r.author_dids AS author_dids,
      m.label AS community_label,
      m.macro_category AS macro_category,
      m.scene_slug AS scene_slug,
      m.is_political AS is_political_comm,
      coalesce(act.community_authors_6h, toUInt32(0)) AS community_authors_6h,
      toFloat32(r.authors_6h / greatest(sp.fleet_authors_6h, 1)) AS cluster_specificity,
      -- Composite rank score: rewards multi-word entities & links, penalizes high dunk_ratio & global sprawl
      toFloat32(
        r.burst_z
        * multiIf(r.channel = 'link', 1.35, r.channel = 'anchor', 1.25, position(r.signal_key, ' ') > 0, 1.20, 1.0)
        * (0.5 + 0.5 * (r.authors_6h / greatest(sp.fleet_authors_6h, 1)))
        / (1.0 + greatest(r.dunk_ratio - 0.5, 0.0) * 2.0)
      ) AS rank_score,
      -- Include channel in trend_hash so anchor + link bursts sharing (community, dedup_key='url:...')
      -- never collide on (version, trend_id, rank) in cluster_trend_posts or clobber byTrendId;
      -- ClusterTrendsEngine.mergeIntraClusterTrends fuses them cleanly at serve time.
      lower(hex(MD5(concat({version:String}, ':', toString(r.community), ':', r.channel, ':', r.dedup_key)))) AS trend_hash,
      lower(hex(MD5(concat(r.dedup_key, ':', arrayStringConcat(arraySlice(arraySort(r.post_uris), 1, 10), ','))))) AS fp
    FROM catbird.cluster_trends__raw r
    INNER JOIN catbird.community_meta m FINAL ON r.community = m.community
    LEFT JOIN catbird.cluster_trends__activity act ON r.community = act.community
    LEFT JOIN spread sp ON r.dedup_key = sp.dedup_key
    WHERE r.dunk_ratio <= 1.5
  ),
  ranked AS (
    SELECT *, row_number() OVER (PARTITION BY community ORDER BY rank_score DESC, authors_6h DESC, dedup_key ASC) AS rnk
    FROM scored
  )
SELECT
  {version:String} AS version,
  community,
  scene_slug,
  macro_category,
  community_label,
  community_authors_6h,
  toUInt16(rnk) AS rank,
  concat('c', toString(community), '_', substring(trend_hash, 1, 12)) AS trend_id,
  dedup_key,
  channel,
  signal_key,
  display_label,
  '' AS summary,
  substring(fp, 1, 16) AS evidence_fingerprint,
  authors_6h,
  posts_6h,
  expected_authors_6h,
  burst_z,
  lift,
  rank_score,
  cluster_specificity,
  engagers_6h,
  likes_6h,
  reposts_6h,
  quote_authors_6h,
  reply_authors_6h,
  global_replies,
  global_quotes,
  dunk_ratio,
  global_dunk_ratio,
  political_share,
  heat_mean,
  is_political_comm,
  anchor_uri,
  anchor_author_did,
  post_uris,
  author_dids,
  now64(3) - INTERVAL 6 HOUR AS window_start,
  now64(3) AS window_end,
  now() AS updated_at
FROM ranked
WHERE rnk <= 20;

-- 6. Build scene_slug rollup candidates for sparse clusters (<40 authors/6h or <3 local trends)
INSERT INTO catbird.scene_trend_candidates__stage
WITH
  scene_agg AS (
    SELECT
      c.scene_slug AS scene_slug,
      any(c.macro_category) AS macro_category,
      c.dedup_key AS dedup_key,
      argMax(c.channel, c.rank_score) AS channel,
      argMax(c.signal_key, c.rank_score) AS signal_key,
      argMax(c.display_label, c.rank_score) AS display_label,
      groupUniqArray(c.community) AS source_communities,
      toUInt16(uniqExact(c.community)) AS distinct_communities,
      toUInt32(sum(c.authors_6h)) AS authors_6h,
      toUInt32(sum(c.posts_6h)) AS posts_6h,
      toFloat32(sum(c.expected_authors_6h)) AS expected_authors_6h,
      toFloat32(max(c.burst_z) + log1p(uniqExact(c.community))) AS burst_z,
      toFloat32(max(c.lift)) AS lift,
      toFloat32(max(c.rank_score) * (1.0 + 0.2 * least(uniqExact(c.community) - 1, 4))) AS rank_score,
      toFloat32(avg(c.cluster_specificity)) AS cluster_specificity,
      toUInt32(sum(c.engagers_6h)) AS engagers_6h,
      toUInt32(sum(c.likes_6h)) AS likes_6h,
      toUInt32(sum(c.reposts_6h)) AS reposts_6h,
      toUInt32(sum(c.quote_authors_6h)) AS quote_authors_6h,
      toUInt32(sum(c.reply_authors_6h)) AS reply_authors_6h,
      max(c.global_replies) AS global_replies,
      max(c.global_quotes) AS global_quotes,
      toFloat32(avg(c.dunk_ratio)) AS dunk_ratio,
      toFloat32(max(c.global_dunk_ratio)) AS global_dunk_ratio,
      toFloat32(avg(c.political_share)) AS political_share,
      toFloat32(avg(c.heat_mean)) AS heat_mean,
      argMax(c.anchor_uri, c.rank_score) AS anchor_uri,
      argMax(c.anchor_author_did, c.rank_score) AS anchor_author_did,
      arraySlice(arrayDistinct(arrayFlatten(groupArray(c.post_uris))), 1, 40) AS post_uris,
      arraySlice(arrayDistinct(arrayFlatten(groupArray(c.author_dids))), 1, 40) AS author_dids
    FROM catbird.cluster_trend_candidates__stage AS c
    WHERE c.scene_slug != '' AND c.dunk_ratio <= 0.75
    GROUP BY c.scene_slug, c.dedup_key
  ),
  ranked AS (
    SELECT
      *,
      lower(hex(MD5(concat({version:String}, ':scene:', scene_slug, ':', dedup_key)))) AS trend_hash,
      lower(hex(MD5(concat(dedup_key, ':', arrayStringConcat(arraySlice(arraySort(post_uris), 1, 10), ','))))) AS fp,
      row_number() OVER (PARTITION BY scene_slug ORDER BY rank_score DESC, authors_6h DESC, dedup_key ASC) AS rnk
    FROM scene_agg
  )
SELECT
  {version:String} AS version,
  scene_slug,
  macro_category,
  toUInt16(rnk) AS rank,
  concat('sc_', substring(trend_hash, 1, 14)) AS trend_id,
  dedup_key,
  channel,
  signal_key,
  display_label,
  '' AS summary,
  substring(fp, 1, 16) AS evidence_fingerprint,
  source_communities,
  distinct_communities,
  authors_6h,
  posts_6h,
  expected_authors_6h,
  burst_z,
  lift,
  rank_score,
  cluster_specificity,
  engagers_6h,
  likes_6h,
  reposts_6h,
  quote_authors_6h,
  reply_authors_6h,
  global_replies,
  global_quotes,
  dunk_ratio,
  global_dunk_ratio,
  political_share,
  heat_mean,
  anchor_uri,
  anchor_author_did,
  post_uris,
  author_dids,
  now64(3) - INTERVAL 6 HOUR AS window_start,
  now64(3) AS window_end,
  now() AS updated_at
FROM ranked
WHERE rnk <= 15;

-- 7. Explode scoped trend-feed skeletons (with !no-unauthenticated & health metadata)
INSERT INTO catbird.cluster_trend_posts__stage
WITH
  no_unauth AS (
    SELECT did FROM catbird.profiles FINAL WHERE is_deleted = 0 AND has(self_labels, '!no-unauthenticated')
  ),
  exploded AS (
    SELECT
      version,
      trend_id,
      community,
      scene_slug,
      uri AS post_uri,
      extract(uri, '^at://([^/]+)/') AS author_did,
      extract(uri, '/([^/]+)$') AS rkey,
      toUInt8(uri = anchor_uri) AS is_anchor,
      idx
    FROM catbird.cluster_trend_candidates__stage
    ARRAY JOIN post_uris AS uri, arrayEnumerate(post_uris) AS idx
    UNION ALL
    SELECT
      version,
      trend_id,
      toUInt32(0) AS community,
      scene_slug,
      uri AS post_uri,
      extract(uri, '^at://([^/]+)/') AS author_did,
      extract(uri, '/([^/]+)$') AS rkey,
      toUInt8(uri = anchor_uri) AS is_anchor,
      idx
    FROM catbird.scene_trend_candidates__stage
    ARRAY JOIN post_uris AS uri, arrayEnumerate(post_uris) AS idx
  ),
  meta AS (
    SELECT
      p.did AS did, p.rkey AS rkey,
      argMax(p.indexed_at, p.rev) AS indexed_at,
      argMax(p.politicalness, p.rev) AS politicalness,
      argMax(p.heat, p.rev) AS heat,
      argMax(p.is_deleted, p.rev) AS del
    FROM catbird.posts AS p
    WHERE p.rkey_date >= today() - 14
      AND (p.did, p.rkey) IN (SELECT author_did, rkey FROM exploded)
    GROUP BY p.did, p.rkey
    HAVING del = 0
  )
SELECT
  e.version,
  e.trend_id,
  e.community,
  e.scene_slug,
  toUInt16(e.idx) AS rank,
  e.post_uri,
  e.author_did,
  coalesce(m.indexed_at, now64(3)) AS indexed_at,
  e.is_anchor,
  toUInt8(e.author_did IN (SELECT did FROM no_unauth)) AS has_no_unauth_label,
  coalesce(m.politicalness, toFloat32(0.0)) AS politicalness,
  coalesce(m.heat, toFloat32(0.0)) AS heat,
  now() AS updated_at
FROM exploded e
INNER JOIN meta m ON e.author_did = m.did AND e.rkey = m.rkey;
SQL

# ---- Check stages before atomic swap ----
problems=0
for t in "${TABLES[@]}"; do
  new_rows="$(ch -q "SELECT count() FROM catbird.${t}__stage")"
  echo "stage ${t}: ${new_rows} rows"
  if (( new_rows == 0 )); then
    echo "  refusing: rebuilt ${t} is empty" >&2
    problems=1
  fi
done
if (( problems )); then
  echo "cluster-trends $RUN_ID: stage check failed; serving tables untouched" >&2
  summary >&2
  exit 1
fi

if [[ "$PUBLISH" != "1" ]]; then
  echo "cluster-trends $RUN_ID: dry-run complete (TRENDS_PUBLISH=0); stages kept as __stage"
  summary
  exit 0
fi

for t in "${TABLES[@]}"; do
  ch -q "DROP TABLE IF EXISTS catbird.${t}__prev SYNC"
done
{
  for t in "${TABLES[@]}"; do
    echo "EXCHANGE TABLES catbird.${t} AND catbird.${t}__stage;"
  done
} | ch --multiquery
for t in "${TABLES[@]}"; do
  ch -q "RENAME TABLE catbird.${t}__stage TO catbird.${t}__prev"
done
for h in "${HELPERS[@]}"; do
  ch -q "DROP TABLE IF EXISTS catbird.${h} SYNC"
done
echo "cluster-trends $RUN_ID: published; prior tables kept as catbird.<table>__prev"
summary
