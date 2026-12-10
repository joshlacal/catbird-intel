# Localized Cluster Trending Topics & `cand5-full-matched` Production Fix Plan

This document specifies Catbird's localized cluster trending topics pipeline on `netcup` ClickHouse + `catbird-intel-api` (`blue.catbird.intel.getClusterTrends` + scoped trend-feed skeletons) and documents the root cause and safe rollout plan for the three live `cand5-full-matched` / `refreshCache` production bugs discovered on `netcup`.

---

## 1. Live `netcup` ClickHouse Benchmarks (Read-Only, `cand5-full-matched`)

All prototype queries were executed strictly read-only on `netcup` ClickHouse (`--readonly=1 --max_threads=4 --max_memory_usage=2000000000`, `8 vCPU`, `15 GiB RAM`, `0 swap`, `136 GiB` free disk) against `catbird.known_for FINAL WHERE version = 'cand5-full-matched'` (2.05M producers across 8,500 communities; 548 S17-clean communities).

### 1.1 Per-Channel Benchmark Summary (Measured from `system.query_log`)

| Benchmark Scope | Channel / Query | Wall Time | Peak RAM | Read Rows | Read Bytes | Output |
|---|---|---:|---:|---:|---:|---|
| 8–12 diverse clusters (`105, 497, 1033, 1234, 178, 248, 0, 165, 442, 140, 432, 33`) | Anchors v1 (quotes+replies refs 7d) | 7.193s | 116.38 MiB | 153.1M | 10.52 GiB | Quotes/replies + `post_counts` |
| 8–12 diverse clusters | Anchors v2 (6h engagements + quotes/replies + `post_counts`) | 2.364s | 658.99 MiB | 59.4M | 3.54 GiB | Ranked cluster anchors + dunk ratio |
| 12 diverse clusters | Spiking `external_uri` / `facet_links` (6h vs 7d/27 buckets) | 3.590s | 86.02 MiB | 32.3M | 4.94 GiB | Clean article & YouTube video bursts |
| 12 diverse clusters | Spiking `facet_tags` (6h vs 7d/27 buckets) | 2.175s | 45.43 MiB | 32.3M | 3.20 GiB | Spiking hashtags (`#chrome`, `#css`, `#wednesday`) |
| 12 diverse clusters | Capitalized entity/bigram tokens (unpruned 7d) | OOM (>1.86 GiB) | >1.86 GiB | — | — | Confirmed hapax explosion across 7d |
| 12 diverse clusters | **Capitalized entity/bigram tokens (two-phase pruned)** | **3.456s** | **310.14 MiB** | 40.5M | 5.10 GiB | 6x+ lower memory; razor-sharp entities |
| **All 548 S17-clean communities** | **Anchors (`rank=0` + `post_counts` PK lookup)** | **4.136s** | **1.14 GiB** | 26.2M | 1.83 GiB | **2,814 anchors across 253 communities** (2,070 with `post_counts`) |
| **All 548 S17-clean communities** | **Links (single-pass `partial_merge` + external GROUP BY)** | **9.729s** | **1.27 GiB** | 32.3M | 2.38 GiB | **166 link bursts across 84 communities** |
| **All 548 S17-clean communities** | **Tags (`rank < 3`)** | **3.431s** | **512.53 MiB** | 40.5M | 2.09 GiB | **344 tag bursts across 136 communities** |
| **All 548 S17-clean communities** | **Entities/Bigrams (two-phase pruned `rank < 3`)** | **10.055s** | **730.42 MiB** | 40.5M | 5.10 GiB | **2,192 entity bursts across 355 communities** |
| **Full-Fleet Total (548 S17-clean)** | **All 4 channels sequential** | **27.351s** | **≤ 1.27 GiB** | — | — | Fits comfortably inside 20-min refresh & 2 GiB cap |

### 1.2 Key Findings from Live Data
1. **Two-phase pruning is mandatory for entity/bigram bursts**: Scanning 7d of all tokens blows ClickHouse's 2 GiB safety cap on hapax legomena. Extracting 6h candidates first (`HAVING authors_6h >= 3`) and filtering the 7d baseline strictly to `(community, norm_tok) IN cand_6h` cuts peak RAM from >1.86 GiB (OOM) to **310 MiB** (12 clusters) and **730 MiB** (all 548 S17-clean clusters in 10.05s).
2. **Materializing `cluster_trends__kf` once eliminates duplicate right-side hash-join RAM**: Inline `WITH kf AS (...)` referenced twice in one query builds two right-hand hash tables simultaneously (~1.87 GiB). Staging `kf` once in `ops/refresh-cluster-trends.sh` plus `--join_algorithm=partial_merge` keeps peak RAM at **≤ 1.27 GiB**.
3. **Pure reply-count anchors are dominated by mutual good-morning check-ins**: In close-knit hobby clusters (e.g. `c178` Gamer streamers), `"Good morning friends! Happy Wednesday!"` hits 34 likes / 10 replies / 1 repost / 0 quotes. Requiring `reposts_6h >= 3 OR quote_authors_6h >= 2` (plus banter gating in `passesTrendQualityGate`) suppresses mutual check-ins while preserving real stories (`dtcg` release, `Sonic 4` trailer, `Nanbeige 4.3 3B`, `Euclid vs NASA Roman`).
4. **Anti-pile-on (`post_counts`) + `cluster_specificity` catch global dunk storms cleanly**: Live `netcup` data immediately surfaced `"Pride and Prejudice just got given a new ending"` (`dunk_ratio = 3.0–4.0`, `global_replies = 208`, `global_quotes = 1,250`, simultaneously hitting 4+ unrelated fandom clusters). Combining `dunk_ratio <= 0.75` and `cluster_specificity` filters it automatically.
5. **Never use `community = 0` as a scene-rollup sentinel**: In `cand5-full-matched`, `community = 0` is a real community (`Taylor Swift fandom (Swifties)`). Scene rollups therefore live in a dedicated `catbird.scene_trend_candidates` table keyed by `(version, scene_slug, rank)`.

---

## 2. Implemented Cluster Trends Architecture (Isolated Workspace)

- **Schema**: `sql/007_cluster_trends.sql`
  - `catbird.cluster_trend_candidates` (`ORDER BY (version, community, rank)`, 3d TTL)
  - `catbird.scene_trend_candidates` (`ORDER BY (version, scene_slug, rank)`, 3d TTL)
  - `catbird.cluster_trend_posts` (`ORDER BY (version, trend_id, rank)`, 3d TTL)
- **Staged Refresh**: `ops/refresh-cluster-trends.sh` + `deploy/catbird-intel-cluster-trends.{service,timer}` (every 20 min, flock-locked, `EXCHANGE TABLES` atomic swap, `evidence_fingerprint` for downstream Gemini Decision 1 / naming cache skip).
- **Serving Engine**: `src/cluster_trends.ts` + `src/api.ts`:
  - `GET /xrpc/blue.catbird.intel.getClusterTrends` — supports `communityIds`/`communityId`, `sceneSlug`, `scope=auto|community|scene`, `dedup=true|false`, `excludePolitical=true|false`, `maxDunkRatio`, `includePosts`, `limit`, `cursor`.
  - **Intra-cluster merge**: merges corroborating link + entity/tag bursts sharing post URIs into `channel: "multi"`.
  - **Cross-cluster dedup**: collapses shared canonical URLs / anchor URIs / overlapping post sets across requested communities (recording `alsoTrendingInCommunityIds`).
  - **Sparse-cluster `scene_slug` rollup**: when `scope=auto` and a community has `<40` active authors/6h or `<3` local trends (e.g. `497` iOS & Swift developers, 33 authors/6h), fills from `catbird.scene_trend_candidates` (`software-systems-design`) and reports exact `rollupsApplied` metadata.
  - **Scoped Trend-Feed Skeletons**: served via BOTH `GET /xrpc/blue.catbird.intel.getClusterTrendFeed?trendId=...` AND native `GET /xrpc/app.bsky.feed.getFeedSkeleton?feed=at://did:web:intel.catbird.blue/app.bsky.feed.generator/trend-<trendId>` with cursor pagination, optional `baseline_score_cutoff`, and strict A1 (`hideFromRecs` + `!no-unauthenticated`) enforcement.

---

## 3. Root-Cause Forensics & Safe Fix Plan for the 3 Live `netcup` Bugs

### Bug A: `ops/refresh-phase2.sh:30` and `src/api.ts:224` select `v20261019` instead of `cand5-full-matched`
- **Root Cause**: Both files ran `SELECT toString(version) FROM ... ORDER BY version DESC LIMIT 1`. Lexicographically, `'v20261019' > 'cand5-full-matched'`. Verified live on `netcup`: `interested_in`, `producer_influence`, `author_mode_mix`, `item_communities`, `community_items`, and `community_directory` all cap at `max(community) = 1499` (`96,092` producers from `v20261019`) instead of `8499` (`2,050,863` producers from `cand5-full-matched`).
- **Code Fix Applied**:
  - `ops/refresh-phase2.sh:30` now respects `$1` → `INTEL_COMMUNITY_VERSION` → deterministic cardinality query `GROUP BY version ORDER BY uniq(community) DESC, count() DESC, version DESC LIMIT 1`.
  - `src/cluster_trends.ts` (`selectCommunityVersion` + `COMMUNITY_VERSION_SQL`) + `src/api.ts` (`refreshServingCache`) now use the exact same deterministic selection.
- **CRITICAL Memory Guardrail Discovered Before Enabling `cand5-full-matched` on `netcup`**:
  - `catbird-intel-api` currently holds **~1.8 GiB RSS** (inside a `3 GiB MemoryMax` cgroup on a `15 GiB`, `0 swap` box).
  - Under `v20261019`, `author_mode_mix` has 96,092 rows. Under `cand5-full-matched`, `author_mode_mix` grows **21x** to **~2.05M rows**.
  - Unmodified `src/api.ts:refreshServingCache()` loaded every single `author_mode_mix` row into a JavaScript `Map<string, AuthorModeMix>` every 120 seconds (briefly holding old + new maps simultaneously = **+2–4 GiB heap spike → instant OOM-kill**).
  - **Fix applied in `src/api.ts`**: when `activeCatalogEngine || activeVectorStore` is active (all production v4/live-onboarding deployments), `refreshServingCache()` skips loading 2M `AuthorModeMix` JS objects and instead fetches only aggregate counts (`SELECT count(), countIf(total_events_14d > 0) FROM catbird.author_mode_mix FINAL`) plus `hide_from_recs = true` DIDs from `catbird.known_for`. Full legacy map loading remains opt-in via `INTEL_LOAD_LEGACY_MODES=1`.
  - **Additional ~5.7x heap growth to monitor**: under `cand5-full-matched` (8,500 vs 1,500 communities), `catbird.community_items` (~142K → ~800K rows) and `catbird.community_directory` (~39K → ~220K rows) also grow ~5.7x inside `refreshServingCache()`'s in-memory maps (`itemsByCommunity` / `directoryByCommunity`). Watch `catbird-intel-api` RSS against its 3 GiB `MemoryMax` cgroup during Step 4 rollout; if RSS approaches ~2.3 GiB during swap, cap or move `community_items`/`community_directory` to on-demand ClickHouse lookup with a bounded LRU cache.

### Bug B: `src/api.ts:1980` (`topicClusters`) joins `v20261019` `author_mode_mix` IDs against `cand5` `IntelVectorStore` IDs
- **Root Cause**: `topicClusters()` joined `catbird.posts` against `catbird.author_mode_mix` (which carries `v20261019` community IDs `0..1499`) and then looked up `volumes.get(community.communityId)` against `IntelVectorStore` (which uses `cand5-full-matched` IDs `0..8499`), silently mismatching community IDs `0..1499` and zeroing `1500..8499`. It also used an unordered `LIMIT 250000` sample over 48h (~7M posts).
- **Code Fix Applied**: `src/api.ts:topicClusters()` now joins directly against `catbird.known_for FINAL WHERE version = '<activeVersion>' AND rank = 0 AND hide_from_recs = false` without the unordered `LIMIT 250000`.

### Bug C: `catbird-intel-refresh.service` `ExecStartPost` curl fails with `401` on every hourly run
- **Root Cause (3 stacked blockers)**:
  1. `catbird-intel-api.service.d/40-intel-v4-20261109.conf` sets `INTEL_REQUIRE_AUTH=1`, so unauthenticated `curl -X POST http://127.0.0.1:3210/xrpc/blue.catbird.intel.refreshCache` fails immediately with `401 AuthRequired`.
  2. Even with auth, `src/api.ts:2112` restricts `POST` to `postRoute`, so `POST .../refreshCache` would return `405 MethodNotAllowed`.
  3. Even with `GET` + auth, `src/api.ts:2428` intentionally blocks it (`return json({ error: "InternalOperationOnly" }, 403)`).
  4. Meanwhile, `src/api.ts:2494` **already** runs `setInterval(refreshServingCache, 120_000)` automatically every 2 minutes.
- **Code Fix Applied**: Removed the dead `ExecStartPost` curl in `deploy/catbird-intel-refresh.service` and pinned `Environment=INTEL_COMMUNITY_VERSION=cand5-full-matched`. (Note: live `netcup` also has systemd drop-in `/etc/systemd/system/catbird-intel-refresh.service.d/10-staged-refresh-20261201.conf` pointing to `/home/josh/releases/intel-refresh-20261201-bcb2d3a9/ops/refresh-phase2.sh`, which must be updated/replaced during deploy.)

---

## 4. Safe Production Rollout Sequence (Requires Red-Tier Deploy Approval)

**Do NOT flip `refresh-phase2.sh` to `cand5-full-matched` before deploying the `src/api.ts` RAM guardrail.**

1. **Deploy `catbird-intel-api` first** (with `src/api.ts` RAM guardrail + `src/cluster_trends.ts` + `topicClusters` fix + `INTEL_COMMUNITY_VERSION=cand5-full-matched`), verify `/health` RSS stays ~1.8 GiB across two 120s cache-refresh cycles.
2. **Apply `sql/007_cluster_trends.sql`** on `netcup` ClickHouse (additive only, zero impact on live tables).
3. **Dry-run `ops/refresh-cluster-trends.sh`** with `TRENDS_PUBLISH=0`, confirm ClickHouse peak RAM ≤ 1.5 GiB and wall time ~30s, then run with `TRENDS_PUBLISH=1` and enable `catbird-intel-cluster-trends.timer`.
4. **Dry-run `ops/refresh-phase2.sh cand5-full-matched`** with `REFRESH_PUBLISH=0` first! Monitor `system.query_log` peak memory and duration on steps 1–6 (21x more `known_for` producers: confirm `REFRESH_MAX_MEMORY_BYTES=3500000000` and `REFRESH_VOTE_PASSES=16` hold cleanly under 15 GiB RAM with 0 swap), AND verify `catbird-intel-api` RSS stays comfortably under its `3 GiB MemoryMax` once `community_items` (~142K → ~800K rows, ~5.7x) and `community_directory` (~39K → ~220K rows, ~5.7x) are loaded alongside the `author_mode_mix` guardrail, before enabling `REFRESH_PUBLISH=1`.
5. **Update live systemd unit + drop-in** on `netcup` (`catbird-intel-refresh.service` & `10-staged-refresh-20261201.conf`) to remove the dead `ExecStartPost` curl and point `ExecStart` at the new release with `INTEL_COMMUNITY_VERSION=cand5-full-matched`.
