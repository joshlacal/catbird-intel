-- Unified ClickHouse Historical Query Views across ALL Catbird Data Tiers ($0/mo extra infra)
--
-- Prerequisites (Option A — Mac clickhouse local, 0 GiB disk, 0 netcup RAM risk):
--   1. Start the read-only loopback Drive S3/Range gateway:
--        python3 ops/lakehouse/drive_parquet_gateway.py --gws-auth --port 8787
--      (OR with rclone: `rclone serve s3 catbird-lake: --addr 127.0.0.1:8787 --read-only`)
--   2. Open a read-only SSH tunnel to netcup ClickHouse native port:
--        ssh -N -L 19000:127.0.0.1:9000 netcup
--   3. Query with clean proxy env (`NO_PROXY=127.0.0.1,localhost clickhouse local --queries-file ...`):
--      ALWAYS pass explicit Parquet column schemas so ClickHouse uses 100% HTTP Range
--      requests (0.3%–2% of shard bytes) instead of full-file schema inference GETs!
--
-- Anti-overlap canonical seam boundaries:
--   * Tier 1 (all-extract-20261024): 2023 .. 2026-10-18T23:59:59.999Z  (overlap 2026-10-19..24 excluded)
--   * Tier 2 (hot-export on Drive):  2026-10-19 .. <last_exported_day> (unifies old & new Drive folders)
--   * Tier 3 (netcup live catbird):  <last_exported_day + 1> .. now    (live un-exported tail)

-- Canonical 29-column hot-export posts schema (handles pre-2026-10-28 days missing image_cids/image_mimes
-- via input_format_parquet_allow_missing_columns = 1).
CREATE VIEW IF NOT EXISTS v_hot_export_posts AS
SELECT
    'hot_export' AS tier,
    did,
    rkey,
    rev,
    is_deleted,
    rkey_date,
    seq,
    indexed_at,
    created_at,
    text,
    langs,
    reply_root,
    reply_parent,
    quote_uri,
    embed_type,
    image_count,
    external_uri,
    facet_links,
    facet_tags,
    facet_mentions,
    self_labels
FROM s3(
    'http://127.0.0.1:8787/catbird/hot-export/day=*/posts.parquet',
    'anon', 'anon',
    'Parquet',
    'did String, rkey String, rev UInt64, is_deleted UInt8, rkey_date Date32, seq UInt64, indexed_at DateTime64(3, ''UTC''), created_at DateTime64(3, ''UTC''), cid String, text String, langs Array(String), reply_root String, reply_parent String, quote_uri String, embed_type String, image_count UInt8, has_alt_text UInt8, image_cids Array(String), image_mimes Array(String), has_video UInt8, external_uri String, facet_links Array(String), facet_tags Array(String), facet_mentions Array(String), self_labels Array(String), politicalness Float32, heat Float32, engagement_bait Float32, spam Float32'
)
SETTINGS input_format_parquet_allow_missing_columns = 1;

-- Tier 1: Compacted all-extract-20261024 posts (2.97B rows, 2023 .. 2026-10-24, capped < 2026-10-19
-- when unioned with hot-export to prevent duplicate rows across the 5.4-day overlap window).
CREATE VIEW IF NOT EXISTS v_all_extract_posts AS
SELECT
    'all_extract' AS tier,
    coalesce(did, '') AS did,
    coalesce(rkey, '') AS rkey,
    toUInt64(0) AS rev,
    toUInt8(operation = 'delete') AS is_deleted,
    toDate32(coalesce(parseDateTime64BestEffortOrNull(created_at, 3, 'UTC'), parseDateTime64BestEffortOrNull(time, 3, 'UTC'), toDateTime64('1970-01-01 00:00:00', 3, 'UTC'))) AS rkey_date,
    coalesce(seq, toUInt64(0)) AS seq,
    coalesce(parseDateTime64BestEffortOrNull(time, 3, 'UTC'), toDateTime64('1970-01-01 00:00:00', 3, 'UTC')) AS indexed_at,
    coalesce(parseDateTime64BestEffortOrNull(created_at, 3, 'UTC'), toDateTime64('1970-01-01 00:00:00', 3, 'UTC')) AS created_at,
    coalesce(text, '') AS text,
    arrayMap(x -> coalesce(x, ''), langs) AS langs,
    coalesce(reply_root, '') AS reply_root,
    coalesce(reply_parent, '') AS reply_parent,
    coalesce(quote_uri, '') AS quote_uri,
    coalesce(embed_type, '') AS embed_type,
    toUInt8(greatest(0, coalesce(image_count, 0))) AS image_count,
    coalesce(external_uri, '') AS external_uri,
    arrayMap(x -> coalesce(x, ''), facet_links) AS facet_links,
    arrayMap(x -> coalesce(x, ''), facet_tags) AS facet_tags,
    arrayMap(x -> coalesce(x, ''), facet_mentions) AS facet_mentions,
    arrayMap(x -> coalesce(x, ''), self_labels) AS self_labels
FROM s3(
    'http://127.0.0.1:8787/catbird/all-extract-20261024/posts/posts-shard-*.parquet',
    'anon', 'anon',
    'Parquet',
    'source_id Nullable(String), seq Nullable(UInt64), time Nullable(String), did Nullable(String), rkey Nullable(String), rev Nullable(String), operation Nullable(String), created_at Nullable(String), text Nullable(String), langs Array(Nullable(String)), reply_root Nullable(String), reply_parent Nullable(String), embed_type Nullable(String), quote_uri Nullable(String), external_uri Nullable(String), image_count Nullable(Int32), image_alts Array(Nullable(String)), facet_links Array(Nullable(String)), facet_tags Array(Nullable(String)), facet_mentions Array(Nullable(String)), self_labels Array(Nullable(String))'
)
WHERE parseDateTime64BestEffortOrNull(time, 3, 'UTC') < toDateTime64('2026-10-19 00:00:00', 3, 'UTC');

-- Tier 3: Live netcup ClickHouse tail via read-only SSH tunnel (127.0.0.1:19000 -> netcup 127.0.0.1:9000)
CREATE VIEW IF NOT EXISTS v_netcup_live_posts AS
SELECT
    'netcup_live' AS tier,
    did,
    rkey,
    rev,
    is_deleted,
    toDate32(rkey_date) AS rkey_date,
    seq,
    indexed_at,
    created_at,
    text,
    arrayMap(x -> toString(x), langs) AS langs,
    reply_root,
    reply_parent,
    quote_uri,
    toString(embed_type) AS embed_type,
    image_count,
    external_uri,
    facet_links,
    facet_tags,
    facet_mentions,
    arrayMap(x -> toString(x), self_labels) AS self_labels
FROM remote('127.0.0.1:19000', 'catbird', 'posts')
WHERE indexed_at >= toDateTime64('2026-12-09 00:00:00', 3, 'UTC');

-- Unified 2023-to-present posts view across ALL THREE queryable Parquet/ClickHouse tiers
CREATE VIEW IF NOT EXISTS v_all_posts_history AS
SELECT * FROM v_all_extract_posts
UNION ALL
SELECT * FROM v_hot_export_posts
UNION ALL
SELECT * FROM v_netcup_live_posts;

-- Example bounded netcup-side query (safe within 15 GiB RAM / 0 swap / 135 GiB disk ceiling):
--   clickhouse-client --readonly=1 --max_threads=2 --max_memory_usage=2000000000 \
--     --max_bytes_before_external_group_by=1000000000 --query "
--       SELECT toDate(indexed_at) AS day, count()
--       FROM s3('http://127.0.0.1:8787/catbird/hot-export/day=2026-11-{15,16,17}/posts.parquet',
--               'anon', 'anon', 'Parquet', 'indexed_at DateTime64(3, \'UTC\')')
--       GROUP BY day ORDER BY day"
