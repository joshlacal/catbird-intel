-- Catbird community intelligence: Localized Cluster Trending Topics (cand5-full-matched).
--
-- Pre-computed every 15-30 minutes via ops/refresh-cluster-trends.sh using atomic
-- EXCHANGE TABLES swaps (__stage -> live -> __prev).
--
-- Two serving tables prevent any sentinel collision with real community ID 0
-- (community 0 = "Taylor Swift fandom (Swifties)" in cand5-full-matched):
--   1. catbird.cluster_trend_candidates : per-community 6h bursts vs 7d (162h / 27-bucket) baseline
--   2. catbird.scene_trend_candidates   : per-scene_slug rollups for sparse clusters (<40 authors/6h)
--   3. catbird.cluster_trend_posts      : ranked post skeletons (up to 60/trend) for scoped trend feeds

CREATE TABLE IF NOT EXISTS catbird.cluster_trend_candidates
(
    version              LowCardinality(String),
    community            UInt32,
    scene_slug           LowCardinality(String),
    macro_category       LowCardinality(String),
    community_label      String CODEC(ZSTD(3)),
    community_authors_6h UInt32,
    rank                 UInt16,
    trend_id             String CODEC(ZSTD(3)),
    dedup_key            String CODEC(ZSTD(3)),
    channel              LowCardinality(String), -- 'anchor' | 'link' | 'tag' | 'entity'
    signal_key           String CODEC(ZSTD(3)),
    display_label        String CODEC(ZSTD(3)),
    summary              String DEFAULT '' CODEC(ZSTD(3)),
    evidence_fingerprint String CODEC(ZSTD(3)),
    authors_6h           UInt32,
    posts_6h             UInt32,
    expected_authors_6h  Float32,
    burst_z              Float32,
    lift                 Float32,
    rank_score           Float32,
    cluster_specificity  Float32,
    engagers_6h          UInt32 DEFAULT 0,
    likes_6h             UInt32 DEFAULT 0,
    reposts_6h           UInt32 DEFAULT 0,
    quote_authors_6h     UInt32 DEFAULT 0,
    reply_authors_6h     UInt32 DEFAULT 0,
    global_replies       UInt64 DEFAULT 0,
    global_quotes        UInt64 DEFAULT 0,
    dunk_ratio           Float32 DEFAULT 0.0,
    global_dunk_ratio    Float32 DEFAULT 0.0,
    political_share      Float32 DEFAULT 0.0,
    heat_mean            Float32 DEFAULT 0.0,
    is_political_comm    UInt8 DEFAULT 0,
    anchor_uri           String DEFAULT '' CODEC(ZSTD(3)),
    anchor_author_did    String DEFAULT '' CODEC(ZSTD(3)),
    post_uris            Array(String) CODEC(ZSTD(3)),
    author_dids          Array(String) CODEC(ZSTD(3)),
    window_start         DateTime64(3, 'UTC') CODEC(DoubleDelta, ZSTD(3)),
    window_end           DateTime64(3, 'UTC') CODEC(DoubleDelta, ZSTD(3)),
    updated_at           DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY (version, community, rank)
TTL updated_at + INTERVAL 3 DAY
SETTINGS index_granularity = 4096;

CREATE TABLE IF NOT EXISTS catbird.scene_trend_candidates
(
    version              LowCardinality(String),
    scene_slug           LowCardinality(String),
    macro_category       LowCardinality(String),
    rank                 UInt16,
    trend_id             String CODEC(ZSTD(3)),
    dedup_key            String CODEC(ZSTD(3)),
    channel              LowCardinality(String),
    signal_key           String CODEC(ZSTD(3)),
    display_label        String CODEC(ZSTD(3)),
    summary              String DEFAULT '' CODEC(ZSTD(3)),
    evidence_fingerprint String CODEC(ZSTD(3)),
    source_communities   Array(UInt32),
    distinct_communities UInt16,
    authors_6h           UInt32,
    posts_6h             UInt32,
    expected_authors_6h  Float32,
    burst_z              Float32,
    lift                 Float32,
    rank_score           Float32,
    cluster_specificity  Float32,
    engagers_6h          UInt32 DEFAULT 0,
    likes_6h             UInt32 DEFAULT 0,
    reposts_6h           UInt32 DEFAULT 0,
    quote_authors_6h     UInt32 DEFAULT 0,
    reply_authors_6h     UInt32 DEFAULT 0,
    global_replies       UInt64 DEFAULT 0,
    global_quotes        UInt64 DEFAULT 0,
    dunk_ratio           Float32 DEFAULT 0.0,
    global_dunk_ratio    Float32 DEFAULT 0.0,
    political_share      Float32 DEFAULT 0.0,
    heat_mean            Float32 DEFAULT 0.0,
    anchor_uri           String DEFAULT '' CODEC(ZSTD(3)),
    anchor_author_did    String DEFAULT '' CODEC(ZSTD(3)),
    post_uris            Array(String) CODEC(ZSTD(3)),
    author_dids          Array(String) CODEC(ZSTD(3)),
    window_start         DateTime64(3, 'UTC') CODEC(DoubleDelta, ZSTD(3)),
    window_end           DateTime64(3, 'UTC') CODEC(DoubleDelta, ZSTD(3)),
    updated_at           DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY (version, scene_slug, rank)
TTL updated_at + INTERVAL 3 DAY
SETTINGS index_granularity = 4096;

-- Scoped post skeleton table backing blue.catbird.intel.getClusterTrendFeed and
-- app.bsky.feed.getFeedSkeleton?feed=at://.../app.bsky.feed.generator/trend-<trendId>.
CREATE TABLE IF NOT EXISTS catbird.cluster_trend_posts
(
    version             LowCardinality(String),
    trend_id            String CODEC(ZSTD(3)),
    community           UInt32,
    scene_slug          LowCardinality(String),
    rank                UInt16,
    post_uri            String CODEC(ZSTD(3)),
    author_did          String CODEC(ZSTD(3)),
    indexed_at          DateTime64(3, 'UTC') CODEC(DoubleDelta, ZSTD(3)),
    is_anchor           UInt8 DEFAULT 0,
    has_no_unauth_label UInt8 DEFAULT 0,
    politicalness       Float32 DEFAULT 0.0,
    heat                Float32 DEFAULT 0.0,
    updated_at          DateTime DEFAULT now()
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY (version, trend_id, rank)
TTL updated_at + INTERVAL 3 DAY
SETTINGS index_granularity = 4096;
