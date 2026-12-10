import {
  controlReport,
  InvalidRequest,
  passesControls,
  type ServingControls,
} from "./serving_contract.ts";
import {
  type ActiveTrendHint,
  type ClusterTrendsNamer,
  type NamerBatchResult,
  type TrendCategory,
  type TrendNamerInput,
} from "./cluster_trends_namer.ts";
import {
  cosineI8,
  fetchSidecarEmbeddings,
  meanQuantizedVectors,
  quantizedBytes,
  type QuantizedVector256,
} from "./vector_store.ts";

// Calibrated on live sample_bursts.json via eg2_m2v_bsky_256d_int8.onnx (#53):
// deterministic semantic merge WITHOUT Decision 1 requires >= 0.85 so distinct same-brand
// stories (e.g. Apple Jony Ive iPhone vs Vision Pro at 0.8252) never falsely merge, while
// clean paraphrases (Sonic 4 at 0.8912) merge cleanly. Stage-1 D1 uses >= 0.65 as a candidate hint.
export const DEFAULT_SEMANTIC_DEDUP_COSINE = 0.85;

export type TrendChannel = "anchor" | "link" | "tag" | "entity" | "multi";
export type TrendScopeMode = "auto" | "community" | "scene";
export type TrendItemScope = "community" | "scene_rollup" | "scene";

export const DEFAULT_COMMUNITY_VERSION = "cand5-full-matched";
export const TREND_FEED_SERVICE_DID = "did:web:intel.catbird.blue";
export const TREND_FEED_PREFIX = `at://${TREND_FEED_SERVICE_DID}/app.bsky.feed.generator/trend-`;

/**
 * Deterministic version selection query for ClickHouse.
 * Never use `ORDER BY version DESC LIMIT 1` because lexicographically
 * `'v20261019' > 'cand5-full-matched'`, which caused hourly refreshes and API cache
 * loads to remain pinned to the stale 1,500-community v20261019 snapshot.
 */
export const COMMUNITY_VERSION_SQL = `
  SELECT
    toString(version) AS version,
    uniq(community) AS community_count,
    count() AS row_count
  FROM catbird.communities FINAL
  GROUP BY version
  ORDER BY community_count DESC, row_count DESC, version DESC
`;

export interface CommunityVersionStat {
  version: string;
  communityCount: number;
  rowCount?: number;
}

/**
 * Pick the active community taxonomy version deterministically:
 * 1. Explicit override (e.g. INTEL_COMMUNITY_VERSION) if set and present (or when stats are empty).
 * 2. Otherwise highest community cardinality, breaking ties by row count then version string.
 */
export function selectCommunityVersion(
  stats: readonly CommunityVersionStat[],
  override?: string | null,
): string | null {
  const trimmed = override?.trim();
  if (trimmed) {
    if (stats.length === 0 || stats.some((s) => s.version === trimmed)) {
      return trimmed;
    }
  }
  if (stats.length === 0) return null;
  const sorted = [...stats].sort(
    (a, b) =>
      b.communityCount - a.communityCount ||
      (b.rowCount ?? 0) - (a.rowCount ?? 0) ||
      b.version.localeCompare(a.version),
  );
  return sorted[0]!.version;
}

export interface ClusterTrendCandidateRow {
  version: string;
  community: number;
  scene_slug: string;
  macro_category: string;
  community_label: string;
  community_authors_6h: number;
  rank: number;
  trend_id: string;
  dedup_key: string;
  channel: Exclude<TrendChannel, "multi">;
  signal_key: string;
  display_label: string;
  summary?: string;
  category?: TrendCategory;
  embedding?: QuantizedVector256 | null;
  merge_group_key?: string;
  evidence_fingerprint: string;
  authors_6h: number;
  posts_6h: number;
  expected_authors_6h: number;
  burst_z: number;
  lift: number;
  rank_score: number;
  cluster_specificity: number;
  engagers_6h: number;
  likes_6h: number;
  reposts_6h: number;
  quote_authors_6h: number;
  reply_authors_6h: number;
  global_replies: number;
  global_quotes: number;
  dunk_ratio: number;
  global_dunk_ratio?: number;
  political_share: number;
  heat_mean: number;
  is_political_comm: number;
  anchor_uri: string;
  anchor_author_did: string;
  post_uris: string[];
  author_dids: string[];
  window_start?: string;
  window_end?: string;
  updated_at?: string;
}

export interface SceneTrendCandidateRow {
  version: string;
  scene_slug: string;
  macro_category: string;
  rank: number;
  trend_id: string;
  dedup_key: string;
  channel: Exclude<TrendChannel, "multi">;
  signal_key: string;
  display_label: string;
  summary?: string;
  category?: TrendCategory;
  embedding?: QuantizedVector256 | null;
  merge_group_key?: string;
  evidence_fingerprint: string;
  source_communities: number[];
  distinct_communities: number;
  authors_6h: number;
  posts_6h: number;
  expected_authors_6h: number;
  burst_z: number;
  lift: number;
  rank_score: number;
  cluster_specificity: number;
  engagers_6h: number;
  likes_6h: number;
  reposts_6h: number;
  quote_authors_6h: number;
  reply_authors_6h: number;
  global_replies: number;
  global_quotes: number;
  dunk_ratio: number;
  global_dunk_ratio?: number;
  political_share: number;
  heat_mean: number;
  anchor_uri: string;
  anchor_author_did: string;
  post_uris: string[];
  author_dids: string[];
  window_start?: string;
  window_end?: string;
  updated_at?: string;
}

export interface ClusterTrendPostRow {
  version: string;
  trend_id: string;
  community: number;
  scene_slug: string;
  rank: number;
  post_uri: string;
  author_did: string;
  indexed_at: string;
  is_anchor: number;
  has_no_unauth_label: number;
  politicalness: number;
  heat: number;
}

export interface CommunityLookupMeta {
  communityId: number;
  label: string;
  sceneSlug: string;
  macroCategory: string;
  isPolitical?: boolean;
  authors6h?: number;
}

export interface ClusterTrendMetrics {
  authors6h: number;
  posts6h: number;
  expectedAuthors6h: number;
  burstZ: number;
  lift: number;
  rankScore: number;
  clusterSpecificity: number;
  engagers6h: number;
  likes6h: number;
  reposts6h: number;
  quoteAuthors6h: number;
  replyAuthors6h: number;
  globalReplies: number;
  globalQuotes: number;
  dunkRatio: number;
}

export interface ClusterTrendItem {
  trendId: string;
  dedupKey: string;
  scope: TrendItemScope;
  communityId: number;
  communityLabel: string;
  sceneSlug?: string;
  macroCategory?: string;
  alsoTrendingInCommunityIds: number[];
  sourceCommunityIds?: number[];
  channel: TrendChannel;
  signalKey: string;
  displayName: string;
  description?: string;
  category?: TrendCategory;
  label: string;
  summary?: string;
  feedUri: string;
  evidenceFingerprint: string;
  metrics: ClusterTrendMetrics;
  anchorPost?: { post: string };
  samplePosts: { post: string }[];
  feedParams: {
    feed: string;
    trendId: string;
    communityId: number;
  };
}

export interface RollupApplied {
  communityId: number;
  sceneSlug: string;
  reason: "sparse_activity" | "insufficient_local_trends";
  addedCount: number;
}

export interface ClusterTrendsResponse {
  sourceVersion: string;
  windowHours: number;
  baselineHours: number;
  refreshedAt: string;
  rollupsApplied: RollupApplied[];
  trends: ClusterTrendItem[];
  cursor?: string;
}

export interface ClusterTrendFeedResponse {
  trendId: string;
  trend?: Omit<ClusterTrendItem, "samplePosts">;
  feed: { post: string }[];
  cursor?: string;
  unauthenticated: boolean;
  meta: {
    control_policy: ReturnType<typeof controlReport>;
  };
}

export interface ClusterTrendsSnapshot {
  version: string;
  refreshedAt: string;
  communityTrends: ClusterTrendCandidateRow[];
  sceneTrends: SceneTrendCandidateRow[];
  trendPosts?: ClusterTrendPostRow[];
  communityMeta?: CommunityLookupMeta[];
}

export interface ClusterTrendsQueryOptions {
  communityIds?: number[];
  sceneSlug?: string | null;
  scope?: TrendScopeMode;
  dedup?: boolean;
  excludePolitical?: boolean;
  maxDunkRatio?: number;
  maxGlobalDunkRatio?: number;
  minSpecificity?: number;
  maxPoliticalShare?: number;
  sparseAuthorThreshold?: number;
  minLocalTrends?: number;
  rollupTargetPerCommunity?: number;
  semanticCosineThreshold?: number;
  includePosts?: boolean;
  samplePostLimit?: number;
  limit?: number;
  cursor?: number;
  unauthenticated: boolean;
  isEligibleOwner: (uriOrDid: string, unauthenticated: boolean, hasNoUnauthLabel?: number) => boolean;
}

export interface ClusterTrendFeedOptions {
  trendId: string;
  limit?: number;
  cursor?: number;
  controls?: ServingControls;
  unauthenticated: boolean;
  isEligibleOwner: (uriOrDid: string, unauthenticated: boolean, hasNoUnauthLabel?: number) => boolean;
}

const ROUTINE_NOISE_TAGS = new Set([
  "monday",
  "tuesday",
  "wednesday",
  "thursday",
  "friday",
  "saturday",
  "sunday",
  "goodmorning",
  "humpday",
  "mondaymotivation",
  "throwbackthursday",
  "tbt",
  "ff",
  "followfriday",
  "artshare",
  "promosky",
  "selfpromo",
]);

const LABEL_STOPWORDS = new Set([
  "the", "and", "for", "with", "from", "that", "this", "into", "over", "about",
  "just", "news", "post", "http", "https", "www", "com", "org", "net", "html",
  "watch", "index", "article", "2026", "2027",
]);

/** Canonicalize external URLs identically to ops/refresh-cluster-trends.sh. */
export function normalizeCanonicalUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim();
  if (!/^https?:\/\//i.test(trimmed)) return "";
  try {
    const parsed = new URL(trimmed);
    const host = parsed.hostname.toLowerCase().replace(/^(www|m|mobile|amp)\./, "");
    if (host === "youtube.com" && parsed.pathname === "/watch") {
      const v = parsed.searchParams.get("v");
      if (v && /^[A-Za-z0-9_-]{11}$/.test(v)) return `youtube.com/watch?v=${v.toLowerCase()}`;
      return "";
    }
    if (host === "youtu.be") {
      const v = parsed.pathname.replace(/^\/+/, "").split("/")[0] ?? "";
      if (/^[A-Za-z0-9_-]{11}$/.test(v)) return `youtube.com/watch?v=${v.toLowerCase()}`;
      return "";
    }
    const path = parsed.pathname.replace(/\/+$/, "").toLowerCase();
    if (!path || path === "/") return "";
    return `${host}${path}`;
  } catch {
    return "";
  }
}

export function buildTrendFeedUri(trendId: string): string {
  return `${TREND_FEED_PREFIX}${trendId}`;
}

/**
 * Parse a trendId from either a raw trendId (`c105_...`, `sc_...`) or a scoped
 * ATProto feed generator URI (`at://did:web:intel.catbird.blue/app.bsky.feed.generator/trend-<id>`).
 */
export function parseTrendFeedParam(feedOrTrendId: string | null | undefined): string | null {
  if (!feedOrTrendId) return null;
  const trimmed = feedOrTrendId.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith("at://")) {
    const match = /^at:\/\/[^/]+\/app\.bsky\.feed\.generator\/trend-([A-Za-z0-9_-]{3,80})$/.exec(trimmed);
    return match ? match[1]! : null;
  }
  if (/^[A-Za-z0-9_-]{3,80}$/.test(trimmed)) return trimmed;
  return null;
}

export function computeDedupKey(candidate: {
  dedup_key?: string;
  channel: string;
  signal_key: string;
  anchor_uri?: string;
}): string {
  const explicit = candidate.dedup_key?.trim().toLowerCase();
  if (explicit) return explicit;
  if (candidate.channel === "link") {
    const canon = normalizeCanonicalUrl(candidate.signal_key) || candidate.signal_key.trim().toLowerCase();
    return `url:${canon}`;
  }
  if (candidate.channel === "anchor") {
    return `anchor:${(candidate.anchor_uri || candidate.signal_key).trim()}`;
  }
  return `tok:${candidate.signal_key.trim().toLowerCase().replace(/^#/, "")}`;
}

function normalizedTokens(text: string): Set<string> {
  const parts = text
    .toLowerCase()
    .replace(/^https?:\/\//, "")
    .replace(/[^a-z0-9]+/g, " ")
    .split(/\s+/)
    .filter((tok) => tok.length >= 3 && !LABEL_STOPWORDS.has(tok));
  return new Set(parts);
}

function jaccard<T>(a: ReadonlySet<T>, b: ReadonlySet<T>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let inter = 0;
  for (const item of a) if (b.has(item)) inter++;
  const union = a.size + b.size - inter;
  return union > 0 ? inter / union : 0;
}

function overlapMin<T>(a: ReadonlySet<T>, b: ReadonlySet<T>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let inter = 0;
  for (const item of a) if (b.has(item)) inter++;
  return inter / Math.min(a.size, b.size);
}

function dedupeStrings(values: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const value of values) {
    if (!value || seen.has(value)) continue;
    seen.add(value);
    out.push(value);
  }
  return out;
}

export interface TrendGateOptions {
  excludePolitical: boolean;
  maxDunkRatio: number;
  maxGlobalDunkRatio: number;
  minSpecificity: number;
  maxPoliticalShare: number;
  isSceneRollup?: boolean;
}

/**
 * Deterministic quality gate preventing:
 * - high-dunk clickbait/pile-on storms (e.g. Pride & Prejudice dunk_ratio=3.0, global_quotes=1250),
 * - reply-only mutual check-in banter ("Good morning friends!" reposts<2, quotes=0, replies>=4),
 * - routine calendar/promo tags (#wednesday, #humpday, #artshare),
 * - political spillover inside non-political hobby clusters (e.g. Labour in Liverpool FC),
 * - non-local global viral sprawl (clusterSpecificity < minSpecificity when globalQuotes >= 250).
 */
export function passesTrendQualityGate(
  candidate: {
    channel: string;
    signal_key: string;
    reposts_6h: number;
    quote_authors_6h: number;
    reply_authors_6h: number;
    global_quotes: number;
    dunk_ratio: number;
    global_dunk_ratio?: number;
    political_share: number;
    is_political_comm?: number;
    cluster_specificity: number;
  },
  opts: TrendGateOptions,
): { ok: boolean; reason?: string } {
  if (candidate.dunk_ratio > opts.maxDunkRatio) {
    return { ok: false, reason: "high_dunk_ratio" };
  }
  // Only treat global quote/reply storms as a pile-on when local cluster members are also
  // quoting/replying without endorsing (dunk_ratio >= 0.55); popular articles with strong
  // local likes+reposts (e.g. dunk_ratio 0.15) are genuine viral stories, not pile-ons.
  if (
    candidate.global_quotes >= 200 &&
    candidate.dunk_ratio >= 0.55 &&
    (candidate.global_dunk_ratio ?? 0) > opts.maxGlobalDunkRatio
  ) {
    return { ok: false, reason: "global_pileon" };
  }
  if (
    candidate.channel === "anchor" &&
    candidate.reposts_6h < 2 &&
    candidate.quote_authors_6h === 0 &&
    candidate.reply_authors_6h >= 4
  ) {
    return { ok: false, reason: "social_checkin_banter" };
  }
  if (candidate.channel === "tag") {
    const cleanTag = candidate.signal_key.trim().toLowerCase().replace(/^#/, "");
    if (ROUTINE_NOISE_TAGS.has(cleanTag)) {
      return { ok: false, reason: "routine_noise_tag" };
    }
  }
  if (
    opts.excludePolitical &&
    (candidate.is_political_comm ?? 0) === 0 &&
    candidate.political_share >= opts.maxPoliticalShare
  ) {
    return { ok: false, reason: "political_spillover" };
  }
  if (
    !opts.isSceneRollup &&
    candidate.global_quotes >= 250 &&
    candidate.cluster_specificity < opts.minSpecificity
  ) {
    return { ok: false, reason: "non_local_viral_sprawl" };
  }
  return { ok: true };
}

interface InternalTrend {
  trendId: string;
  dedupKey: string;
  scope: TrendItemScope;
  communityId: number;
  communityLabel: string;
  sceneSlug: string;
  macroCategory: string;
  alsoTrendingInCommunityIds: number[];
  sourceCommunityIds?: number[];
  channel: TrendChannel;
  signalKey: string;
  label: string;
  summary: string;
  category?: TrendCategory;
  evidenceFingerprint: string;
  metrics: ClusterTrendMetrics;
  anchorUri: string;
  postUris: string[];
  labelTokens: Set<string>;
  embedding?: QuantizedVector256 | null;
  mergeGroupKey?: string;
}

function candidateToInternal(
  row: ClusterTrendCandidateRow,
  scope: TrendItemScope = "community",
): InternalTrend {
  const dedupKey = computeDedupKey(row);
  const postUris = dedupeStrings([
    ...(row.anchor_uri ? [row.anchor_uri] : []),
    ...(row.post_uris ?? []),
  ]);
  const labelTokens = normalizedTokens(`${row.display_label} ${row.signal_key}`);
  return {
    trendId: row.trend_id,
    dedupKey,
    scope,
    communityId: row.community,
    communityLabel: row.community_label,
    sceneSlug: row.scene_slug,
    macroCategory: row.macro_category,
    alsoTrendingInCommunityIds: [],
    channel: row.channel,
    signalKey: row.signal_key,
    label: row.display_label,
    summary: row.summary ?? "",
    ...(row.category ? { category: row.category } : {}),
    evidenceFingerprint: row.evidence_fingerprint,
    metrics: {
      authors6h: row.authors_6h,
      posts6h: row.posts_6h,
      expectedAuthors6h: Number(row.expected_authors_6h.toFixed(3)),
      burstZ: Number(row.burst_z.toFixed(2)),
      lift: Number(row.lift.toFixed(2)),
      rankScore: Number(row.rank_score.toFixed(3)),
      clusterSpecificity: Number(row.cluster_specificity.toFixed(3)),
      engagers6h: row.engagers_6h,
      likes6h: row.likes_6h,
      reposts6h: row.reposts_6h,
      quoteAuthors6h: row.quote_authors_6h,
      replyAuthors6h: row.reply_authors_6h,
      globalReplies: row.global_replies,
      globalQuotes: row.global_quotes,
      dunkRatio: Number(row.dunk_ratio.toFixed(3)),
    },
    anchorUri: row.anchor_uri,
    postUris,
    labelTokens,
    ...(row.embedding ? { embedding: row.embedding } : {}),
    ...(row.merge_group_key ? { mergeGroupKey: row.merge_group_key } : {}),
  };
}

function sceneRowToInternal(
  row: SceneTrendCandidateRow,
  targetCommunityId: number,
  targetCommunityLabel: string,
  scope: TrendItemScope,
): InternalTrend {
  const dedupKey = computeDedupKey(row);
  const postUris = dedupeStrings([
    ...(row.anchor_uri ? [row.anchor_uri] : []),
    ...(row.post_uris ?? []),
  ]);
  const labelTokens = normalizedTokens(`${row.display_label} ${row.signal_key}`);
  return {
    trendId: row.trend_id,
    dedupKey,
    scope,
    communityId: targetCommunityId,
    communityLabel: targetCommunityLabel,
    sceneSlug: row.scene_slug,
    macroCategory: row.macro_category,
    alsoTrendingInCommunityIds: [],
    sourceCommunityIds: [...row.source_communities],
    channel: row.channel,
    signalKey: row.signal_key,
    label: row.display_label,
    summary: row.summary ?? "",
    ...(row.category ? { category: row.category } : {}),
    evidenceFingerprint: row.evidence_fingerprint,
    metrics: {
      authors6h: row.authors_6h,
      posts6h: row.posts_6h,
      expectedAuthors6h: Number(row.expected_authors_6h.toFixed(3)),
      burstZ: Number(row.burst_z.toFixed(2)),
      lift: Number(row.lift.toFixed(2)),
      rankScore: Number(row.rank_score.toFixed(3)),
      clusterSpecificity: Number(row.cluster_specificity.toFixed(3)),
      engagers6h: row.engagers_6h,
      likes6h: row.likes_6h,
      reposts6h: row.reposts_6h,
      quoteAuthors6h: row.quote_authors_6h,
      replyAuthors6h: row.reply_authors_6h,
      globalReplies: row.global_replies,
      globalQuotes: row.global_quotes,
      dunkRatio: Number(row.dunk_ratio.toFixed(3)),
    },
    anchorUri: row.anchor_uri,
    postUris,
    labelTokens,
    ...(row.embedding ? { embedding: row.embedding } : {}),
    ...(row.merge_group_key ? { mergeGroupKey: row.merge_group_key } : {}),
  };
}

function areTrendsDuplicate(
  a: InternalTrend,
  b: InternalTrend,
  sameCommunity: boolean,
  semanticCosineThreshold = DEFAULT_SEMANTIC_DEDUP_COSINE,
): boolean {
  if (a.mergeGroupKey && b.mergeGroupKey && a.mergeGroupKey === b.mergeGroupKey) return true;
  if (a.dedupKey === b.dedupKey) return true;
  if (a.anchorUri && b.anchorUri && a.anchorUri === b.anchorUri) return true;
  const setA = new Set(a.postUris);
  const setB = new Set(b.postUris);
  const uriOverlap = sameCommunity ? overlapMin(setA, setB) : jaccard(setA, setB);
  if (uriOverlap >= (sameCommunity ? 0.35 : 0.30)) return true;
  const tokJaccard = jaccard(a.labelTokens, b.labelTokens);
  if (tokJaccard >= 0.65) return true;
  if (a.embedding && b.embedding && cosineI8(quantizedBytes(a.embedding), quantizedBytes(b.embedding)) >= semanticCosineThreshold) {
    return true;
  }
  return false;
}

/** Merge corroborating multi-channel bursts inside one community (e.g. link + entity/tag or semantic match). */
export function mergeIntraClusterTrends(
  items: InternalTrend[],
  semanticCosineThreshold = DEFAULT_SEMANTIC_DEDUP_COSINE,
): InternalTrend[] {
  const sorted = [...items].sort(
    (a, b) =>
      b.metrics.rankScore - a.metrics.rankScore ||
      b.metrics.authors6h - a.metrics.authors6h ||
      a.trendId.localeCompare(b.trendId),
  );
  const merged: InternalTrend[] = [];
  for (const item of sorted) {
    const existing = merged.find((prev) => areTrendsDuplicate(prev, item, true, semanticCosineThreshold));
    if (!existing) {
      merged.push({ ...item, postUris: [...item.postUris], alsoTrendingInCommunityIds: [...item.alsoTrendingInCommunityIds] });
      continue;
    }
    if (existing.channel !== item.channel) {
      existing.channel = "multi";
    }
    existing.postUris = dedupeStrings([...existing.postUris, ...item.postUris]);
    existing.metrics = {
      ...existing.metrics,
      authors6h: Math.max(existing.metrics.authors6h, item.metrics.authors6h),
      posts6h: Math.max(existing.metrics.posts6h, item.metrics.posts6h),
      burstZ: Number(Math.max(existing.metrics.burstZ, item.metrics.burstZ).toFixed(2)),
      lift: Number(Math.max(existing.metrics.lift, item.metrics.lift).toFixed(2)),
      // Multi-channel corroboration earns a modest 15% confidence boost.
      rankScore: Number((Math.max(existing.metrics.rankScore, item.metrics.rankScore) * 1.15).toFixed(3)),
    };
    if (!existing.anchorUri && item.anchorUri) existing.anchorUri = item.anchorUri;
    if (!existing.embedding && item.embedding) existing.embedding = item.embedding;
    if (!existing.category && item.category) existing.category = item.category;
    for (const tok of item.labelTokens) existing.labelTokens.add(tok);
  }
  return merged;
}

/** Deduplicate identical stories across multiple requested communities, preserving cross-cluster provenance. */
export function dedupCrossClusterTrends(
  items: InternalTrend[],
  semanticCosineThreshold = DEFAULT_SEMANTIC_DEDUP_COSINE,
): InternalTrend[] {
  const sorted = [...items].sort(
    (a, b) =>
      b.metrics.rankScore - a.metrics.rankScore ||
      b.metrics.clusterSpecificity - a.metrics.clusterSpecificity ||
      b.metrics.authors6h - a.metrics.authors6h ||
      a.trendId.localeCompare(b.trendId),
  );
  const kept: InternalTrend[] = [];
  for (const item of sorted) {
    const existing = kept.find((prev) => areTrendsDuplicate(prev, item, false, semanticCosineThreshold));
    if (!existing) {
      kept.push({ ...item, postUris: [...item.postUris], alsoTrendingInCommunityIds: [...item.alsoTrendingInCommunityIds] });
      continue;
    }
    if (
      item.communityId !== existing.communityId &&
      item.scope === "community" &&
      !existing.alsoTrendingInCommunityIds.includes(item.communityId)
    ) {
      existing.alsoTrendingInCommunityIds.push(item.communityId);
      existing.alsoTrendingInCommunityIds.sort((x, y) => x - y);
    }
    for (const cid of item.alsoTrendingInCommunityIds) {
      if (cid !== existing.communityId && !existing.alsoTrendingInCommunityIds.includes(cid)) {
        existing.alsoTrendingInCommunityIds.push(cid);
        existing.alsoTrendingInCommunityIds.sort((x, y) => x - y);
      }
    }
    existing.postUris = dedupeStrings([...existing.postUris, ...item.postUris]);
    if (!existing.anchorUri && item.anchorUri) existing.anchorUri = item.anchorUri;
  }
  return kept;
}

function finalizeTrendItem(
  internal: InternalTrend,
  opts: {
    includePosts: boolean;
    samplePostLimit: number;
    unauthenticated: boolean;
    isEligibleOwner: (uriOrDid: string, unauthenticated: boolean, hasNoUnauthLabel?: number) => boolean;
    noUnauthByUri: ReadonlyMap<string, number>;
  },
): ClusterTrendItem | null {
  const visiblePostUris = internal.postUris.filter((uri) =>
    opts.isEligibleOwner(uri, opts.unauthenticated, opts.noUnauthByUri.get(uri) ?? 0),
  );
  const anchorVisible =
    internal.anchorUri &&
    opts.isEligibleOwner(internal.anchorUri, opts.unauthenticated, opts.noUnauthByUri.get(internal.anchorUri) ?? 0)
      ? internal.anchorUri
      : "";
  // If every single post backing a trend belongs to hidden/unauth-restricted accounts, suppress the trend.
  if (internal.postUris.length > 0 && visiblePostUris.length === 0 && !anchorVisible) {
    return null;
  }
  const feedUri = buildTrendFeedUri(internal.trendId);
  return {
    trendId: internal.trendId,
    dedupKey: internal.dedupKey,
    scope: internal.scope,
    communityId: internal.communityId,
    communityLabel: internal.communityLabel,
    ...(internal.sceneSlug ? { sceneSlug: internal.sceneSlug } : {}),
    ...(internal.macroCategory ? { macroCategory: internal.macroCategory } : {}),
    alsoTrendingInCommunityIds: internal.alsoTrendingInCommunityIds,
    ...(internal.sourceCommunityIds ? { sourceCommunityIds: internal.sourceCommunityIds } : {}),
    channel: internal.channel,
    signalKey: internal.signalKey,
    displayName: internal.label,
    ...(internal.summary ? { description: internal.summary } : {}),
    ...(internal.category ? { category: internal.category } : {}),
    label: internal.label,
    ...(internal.summary ? { summary: internal.summary } : {}),
    feedUri,
    evidenceFingerprint: internal.evidenceFingerprint,
    metrics: internal.metrics,
    ...(anchorVisible ? { anchorPost: { post: anchorVisible } } : {}),
    samplePosts: opts.includePosts
      ? visiblePostUris.slice(0, opts.samplePostLimit).map((post) => ({ post }))
      : [],
    feedParams: {
      feed: feedUri,
      trendId: internal.trendId,
      communityId: internal.communityId,
    },
  };
}

export class ClusterTrendsEngine {
  private readonly byCommunity = new Map<number, ClusterTrendCandidateRow[]>();
  private readonly byScene = new Map<string, SceneTrendCandidateRow[]>();
  private readonly byTrendId = new Map<string, InternalTrend>();
  private readonly postsByTrendId = new Map<string, ClusterTrendPostRow[]>();
  private readonly noUnauthByUri = new Map<string, number>();
  private readonly metaByCommunity = new Map<number, CommunityLookupMeta>();
  private readonly rejectedTrendIds = new Set<string>();
  private sidecarEmbeddingsLoaded = 0;
  readonly version: string;
  readonly refreshedAt: string;

  constructor(snapshot: ClusterTrendsSnapshot) {
    this.version = snapshot.version;
    this.refreshedAt = snapshot.refreshedAt;

    for (const meta of snapshot.communityMeta ?? []) {
      this.metaByCommunity.set(meta.communityId, meta);
    }

    for (const row of snapshot.communityTrends) {
      const list = this.byCommunity.get(row.community) ?? [];
      list.push(row);
      this.byCommunity.set(row.community, list);
      if (!this.metaByCommunity.has(row.community)) {
        this.metaByCommunity.set(row.community, {
          communityId: row.community,
          label: row.community_label,
          sceneSlug: row.scene_slug,
          macroCategory: row.macro_category,
          isPolitical: row.is_political_comm === 1,
          authors6h: row.community_authors_6h,
        });
      }
      this.byTrendId.set(row.trend_id, candidateToInternal(row, "community"));
    }

    for (const row of snapshot.sceneTrends) {
      const list = this.byScene.get(row.scene_slug) ?? [];
      list.push(row);
      this.byScene.set(row.scene_slug, list);
      if (!this.byTrendId.has(row.trend_id)) {
        this.byTrendId.set(
          row.trend_id,
          sceneRowToInternal(row, row.source_communities[0] ?? 0, row.scene_slug, "scene"),
        );
      }
    }

    for (const post of snapshot.trendPosts ?? []) {
      const list = this.postsByTrendId.get(post.trend_id) ?? [];
      list.push(post);
      this.postsByTrendId.set(post.trend_id, list);
      if (post.has_no_unauth_label) {
        this.noUnauthByUri.set(post.post_uri, post.has_no_unauth_label);
      }
    }
    for (const posts of this.postsByTrendId.values()) {
      posts.sort((a, b) => a.rank - b.rank || a.post_uri.localeCompare(b.post_uri));
    }
  }

  describe() {
    return {
      version: this.version,
      refreshedAt: this.refreshedAt,
      communitiesWithTrends: this.byCommunity.size,
      scenesWithTrends: this.byScene.size,
      totalIndexedTrends: this.byTrendId.size,
      sidecarEmbeddingsLoaded: this.sidecarEmbeddingsLoaded,
      namerRejectedTrends: this.rejectedTrendIds.size,
    };
  }

  /**
   * Enrich indexed community & scene trends with:
   * 1) 256d INT8 embeddings from the local ONNX CPU sidecar (127.0.0.1:3211) for semantic dedup, and
   * 2) Optional Gemini Decision 1 gating + Flash-Lite naming via ClusterTrendsNamer.
   * Graceful no-op when sidecar is offline or GEMINI_API_KEY is unset.
   */
  async enrichWithNamerAndSidecar(options: {
    namer?: ClusterTrendsNamer | null;
    sidecarUrl?: string;
    fetchImpl?: typeof fetch;
    activeTrends?: readonly ActiveTrendHint[];
    sampleTextsByTrendId?: ReadonlyMap<string, { anchorText?: string; samplePostTexts?: string[] }>;
    timeoutMs?: number;
  } = {}): Promise<{ embeddedCount: number; namerResult: NamerBatchResult | null }> {
    const allCommunityRows: ClusterTrendCandidateRow[] = [];
    for (const rows of this.byCommunity.values()) allCommunityRows.push(...rows);
    const allSceneRows: SceneTrendCandidateRow[] = [];
    for (const rows of this.byScene.values()) allSceneRows.push(...rows);

    // Embed each burst's individual post texts in one /embed_batch call and average per burst
    // (`post_mean_unit`), which empirically beats raw concatenated text on live bursts (#53).
    const textsToEmbed: string[] = [];
    const targetSpans: { row: ClusterTrendCandidateRow | SceneTrendCandidateRow; start: number; count: number }[] = [];
    for (const row of [...allCommunityRows, ...allSceneRows]) {
      if (row.embedding) continue;
      const extra = options.sampleTextsByTrendId?.get(row.trend_id);
      const postTexts = [
        ...(extra?.anchorText ? [extra.anchorText] : []),
        ...(extra?.samplePostTexts ?? []).slice(0, 4),
      ]
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      const fallbackText = [row.display_label, row.summary ?? ""]
        .map((s) => s.trim())
        .filter((s) => s.length > 0)
        .join(" — ");
      const unitTexts = postTexts.length > 0 ? postTexts : fallbackText ? [fallbackText] : [];
      if (unitTexts.length === 0) continue;
      targetSpans.push({ row, start: textsToEmbed.length, count: unitTexts.length });
      textsToEmbed.push(...unitTexts);
    }

    let embeddedCount = 0;
    if (textsToEmbed.length > 0 && (options.sidecarUrl || process.env.EG2_SIDECAR_URL !== "disabled")) {
      const vectors = await fetchSidecarEmbeddings(textsToEmbed, {
        sidecarUrl: options.sidecarUrl,
        fetchImpl: options.fetchImpl,
        timeoutMs: options.timeoutMs ?? Math.max(400, Math.min(4000, textsToEmbed.length * 4)),
      });
      for (const span of targetSpans) {
        const slice = vectors.slice(span.start, span.start + span.count).filter((v): v is QuantizedVector256 => v !== null);
        const pooled = meanQuantizedVectors(slice);
        if (!pooled) continue;
        span.row.embedding = pooled;
        const indexed = this.byTrendId.get(span.row.trend_id);
        if (indexed) indexed.embedding = pooled;
        embeddedCount++;
      }
      this.sidecarEmbeddingsLoaded += embeddedCount;
    }

    if (!options.namer || allCommunityRows.length === 0) {
      return { embeddedCount, namerResult: null };
    }

    const prioritizedCommunityRows = [...allCommunityRows].sort(
      (a, b) => a.rank - b.rank || b.rank_score - a.rank_score,
    );
    const inputs: TrendNamerInput[] = prioritizedCommunityRows.map((row) => {
      const extra = options.sampleTextsByTrendId?.get(row.trend_id);
      return {
        burstId: row.trend_id,
        dedupKey: computeDedupKey(row),
        communityId: row.community,
        communityLabel: row.community_label,
        sceneSlug: row.scene_slug || undefined,
        isPoliticalCommunity: row.is_political_comm === 1,
        channel: row.channel,
        signalKey: row.signal_key,
        displayLabel: row.display_label,
        summary: row.summary,
        evidenceFingerprint: row.evidence_fingerprint,
        authors6h: row.authors_6h,
        posts6h: row.posts_6h,
        lift: row.lift,
        burstZ: row.burst_z,
        globalReplies: row.global_replies,
        globalQuotes: row.global_quotes,
        dunkRatio: row.dunk_ratio,
        anchorUri: row.anchor_uri || undefined,
        anchorText: extra?.anchorText,
        postUris: row.post_uris,
        samplePostTexts: extra?.samplePostTexts,
        embedding: row.embedding ?? null,
      };
    });

    const namerResult = await options.namer.processBursts(inputs, options.activeTrends ?? []);
    const groupKeyByBurstId = new Map<string, string>();
    for (let g = 0; g < namerResult.mergeGroups.length; g++) {
      const group = namerResult.mergeGroups[g]!;
      const groupKey = `merge:${[...group].sort().join("+")}`;
      for (const id of group) groupKeyByBurstId.set(id, groupKey);
    }

    for (const row of allCommunityRows) {
      const entry = namerResult.entries.get(row.trend_id);
      if (!entry) continue;
      this.applyNamerEntry(row, entry, groupKeyByBurstId.get(row.trend_id));
    }
    for (const srow of allSceneRows) {
      const cached = options.namer.getCachedEntry(computeDedupKey(srow));
      if (!cached) continue;
      this.applyNamerEntry(srow, cached);
    }

    return { embeddedCount, namerResult };
  }

  private applyNamerEntry(
    row: ClusterTrendCandidateRow | SceneTrendCandidateRow,
    entry: { gatePass: boolean; displayName: string; description: string; category?: TrendCategory },
    mergeGroupKey?: string,
  ): void {
    if (!entry.gatePass) {
      this.rejectedTrendIds.add(row.trend_id);
      return;
    }
    this.rejectedTrendIds.delete(row.trend_id);
    if (entry.displayName) row.display_label = entry.displayName;
    if (entry.description) row.summary = entry.description;
    row.category = entry.category;
    if (mergeGroupKey) row.merge_group_key = mergeGroupKey;

    const indexed = this.byTrendId.get(row.trend_id);
    if (indexed) {
      if (entry.displayName) indexed.label = entry.displayName;
      if (entry.description) indexed.summary = entry.description;
      indexed.category = entry.category;
      if (mergeGroupKey) indexed.mergeGroupKey = mergeGroupKey;
    }
  }

  /**
   * Lazily gate & name any uncached candidate bursts across the requested communities
   * (and their scene_slug rollups) on demand, bounded to <= 24 candidates per request.
   */
  async enrichCommunitiesOnDemand(
    communityIds: readonly number[],
    namer: ClusterTrendsNamer,
    sampleTextsByTrendId?: ReadonlyMap<string, { anchorText?: string; samplePostTexts?: string[] }>,
  ): Promise<void> {
    if (!namer.isActive || communityIds.length === 0) return;
    const uncachedInputs: TrendNamerInput[] = [];
    const targetRows: (ClusterTrendCandidateRow | SceneTrendCandidateRow)[] = [];
    const seenIds = new Set<string>();
    const scenesToCheck = new Set<string>();

    for (const cid of communityIds) {
      const meta = this.metaByCommunity.get(cid);
      if (meta?.sceneSlug) scenesToCheck.add(meta.sceneSlug);
      const rows = (this.byCommunity.get(cid) ?? []).slice(0, 6);
      for (const row of rows) {
        if (seenIds.has(row.trend_id)) continue;
        seenIds.add(row.trend_id);
        const dkey = computeDedupKey(row);
        const cached = namer.getCachedEntry(dkey);
        if (cached) {
          this.applyNamerEntry(row, cached);
          continue;
        }
        targetRows.push(row);
        if (uncachedInputs.length < 24) {
          const extra = sampleTextsByTrendId?.get(row.trend_id);
          uncachedInputs.push({
            burstId: row.trend_id,
            dedupKey: dkey,
            communityId: row.community,
            communityLabel: row.community_label,
            sceneSlug: row.scene_slug || undefined,
            isPoliticalCommunity: row.is_political_comm === 1,
            channel: row.channel,
            signalKey: row.signal_key,
            displayLabel: row.display_label,
            summary: row.summary,
            evidenceFingerprint: row.evidence_fingerprint,
            authors6h: row.authors_6h,
            posts6h: row.posts_6h,
            lift: row.lift,
            burstZ: row.burst_z,
            globalReplies: row.global_replies,
            globalQuotes: row.global_quotes,
            dunkRatio: row.dunk_ratio,
            anchorUri: row.anchor_uri || undefined,
            anchorText: extra?.anchorText,
            postUris: row.post_uris,
            samplePostTexts: extra?.samplePostTexts,
            embedding: row.embedding ?? null,
          });
        }
      }
    }

    for (const slug of scenesToCheck) {
      const srows = (this.byScene.get(slug) ?? []).slice(0, 5);
      for (const srow of srows) {
        if (seenIds.has(srow.trend_id)) continue;
        seenIds.add(srow.trend_id);
        const dkey = computeDedupKey(srow);
        const cached = namer.getCachedEntry(dkey);
        if (cached) {
          this.applyNamerEntry(srow, cached);
          continue;
        }
        targetRows.push(srow);
        if (uncachedInputs.length < 24) {
          const extra = sampleTextsByTrendId?.get(srow.trend_id);
          const primaryCid = srow.source_communities[0] ?? 0;
          uncachedInputs.push({
            burstId: srow.trend_id,
            dedupKey: dkey,
            communityId: primaryCid,
            communityLabel: this.metaByCommunity.get(primaryCid)?.label ?? srow.scene_slug,
            sceneSlug: srow.scene_slug,
            isPoliticalCommunity: false,
            channel: srow.channel,
            signalKey: srow.signal_key,
            displayLabel: srow.display_label,
            summary: srow.summary,
            evidenceFingerprint: srow.evidence_fingerprint,
            authors6h: srow.authors_6h,
            posts6h: srow.posts_6h,
            lift: srow.lift,
            burstZ: srow.burst_z,
            globalReplies: srow.global_replies,
            globalQuotes: srow.global_quotes,
            dunkRatio: srow.dunk_ratio,
            anchorUri: srow.anchor_uri || undefined,
            anchorText: extra?.anchorText,
            postUris: srow.post_uris,
            samplePostTexts: extra?.samplePostTexts,
            embedding: srow.embedding ?? null,
          });
        }
      }
    }

    if (uncachedInputs.length === 0) return;
    const namerResult = await namer.processBursts(uncachedInputs);
    const groupKeyByBurstId = new Map<string, string>();
    for (const group of namerResult.mergeGroups) {
      const groupKey = `merge:${[...group].sort().join("+")}`;
      for (const id of group) groupKeyByBurstId.set(id, groupKey);
    }
    for (const row of targetRows) {
      const entry = namerResult.entries.get(row.trend_id) ?? namer.getCachedEntry(computeDedupKey(row));
      if (entry) this.applyNamerEntry(row, entry, groupKeyByBurstId.get(row.trend_id));
    }
  }

  getClusterTrends(options: ClusterTrendsQueryOptions): ClusterTrendsResponse {
    const scope = options.scope ?? "auto";
    const dedup = options.dedup !== false;
    const excludePolitical = options.excludePolitical !== false;
    const maxDunkRatio = options.maxDunkRatio ?? 0.75;
    const maxGlobalDunkRatio = options.maxGlobalDunkRatio ?? 25.0;
    const minSpecificity = options.minSpecificity ?? 0.15;
    const maxPoliticalShare = options.maxPoliticalShare ?? 0.5;
    const sparseAuthorThreshold = options.sparseAuthorThreshold ?? 40;
    const minLocalTrends = options.minLocalTrends ?? 3;
    const rollupTargetPerCommunity = options.rollupTargetPerCommunity ?? 5;
    const semanticCosineThreshold = options.semanticCosineThreshold ?? DEFAULT_SEMANTIC_DEDUP_COSINE;
    const includePosts = options.includePosts !== false;
    const samplePostLimit = Math.max(1, Math.min(20, options.samplePostLimit ?? 5));
    const limit = Math.max(1, Math.min(50, options.limit ?? 15));
    const cursor = Math.max(0, options.cursor ?? 0);

    const gateOpts: TrendGateOptions = {
      excludePolitical,
      maxDunkRatio,
      maxGlobalDunkRatio,
      minSpecificity,
      maxPoliticalShare,
    };

    const rollupsApplied: RollupApplied[] = [];
    let collected: InternalTrend[] = [];

    if (scope === "scene" || (options.sceneSlug && (!options.communityIds || options.communityIds.length === 0))) {
      const targetScenes = options.sceneSlug
        ? [options.sceneSlug]
        : dedupeStrings(
            (options.communityIds ?? [])
              .map((cid) => this.metaByCommunity.get(cid)?.sceneSlug ?? "")
              .filter(Boolean),
          );
      for (const sceneSlug of targetScenes) {
        const sceneRows = (this.byScene.get(sceneSlug) ?? []).filter(
          (row) => passesTrendQualityGate(row, { ...gateOpts, isSceneRollup: true }).ok,
        );
        for (const row of sceneRows) {
          collected.push(
            sceneRowToInternal(row, row.source_communities[0] ?? 0, sceneSlug, "scene"),
          );
        }
      }
    } else {
      const requestedCommunityIds =
        options.communityIds && options.communityIds.length > 0
          ? [...new Set(options.communityIds)]
          : [...this.byCommunity.keys()].slice(0, 12);

      for (const cid of requestedCommunityIds) {
        const rawRows = this.byCommunity.get(cid) ?? [];
        const meta = this.metaByCommunity.get(cid);
        const gated = rawRows
          .filter((row) => !this.rejectedTrendIds.has(row.trend_id) && passesTrendQualityGate(row, gateOpts).ok)
          .map((row) => candidateToInternal(row, "community"));
        const localTrends = mergeIntraClusterTrends(gated, semanticCosineThreshold);
        collected.push(...localTrends);

        // Sparse-cluster scene_slug rollup when scope === 'auto'
        const authors6h = rawRows[0]?.community_authors_6h ?? meta?.authors6h ?? 0;
        const sceneSlug = rawRows[0]?.scene_slug || meta?.sceneSlug || "";
        const isSparse = authors6h < sparseAuthorThreshold;
        const tooFewLocal = localTrends.length < minLocalTrends;

        if (scope === "auto" && sceneSlug && (isSparse || tooFewLocal)) {
          const needed = Math.max(0, rollupTargetPerCommunity - localTrends.length);
          if (needed > 0) {
            const sceneCandidates = (this.byScene.get(sceneSlug) ?? [])
              .filter((row) => passesTrendQualityGate(row, { ...gateOpts, isSceneRollup: true }).ok)
              .map((row) =>
                sceneRowToInternal(
                  row,
                  cid,
                  meta?.label || rawRows[0]?.community_label || sceneSlug,
                  "scene_rollup",
                ),
              );
            let added = 0;
            for (const sc of sceneCandidates) {
              if (added >= needed) break;
              if (localTrends.some((loc) => areTrendsDuplicate(loc, sc, false, semanticCosineThreshold))) continue;
              collected.push(sc);
              added++;
            }
            if (added > 0) {
              rollupsApplied.push({
                communityId: cid,
                sceneSlug,
                reason: isSparse ? "sparse_activity" : "insufficient_local_trends",
                addedCount: added,
              });
            }
          }
        }
      }
    }

    if (dedup) {
      collected = dedupCrossClusterTrends(collected, semanticCosineThreshold);
    } else {
      collected.sort(
        (a, b) =>
          b.metrics.rankScore - a.metrics.rankScore ||
          b.metrics.authors6h - a.metrics.authors6h ||
          a.trendId.localeCompare(b.trendId),
      );
    }

    const visibleTrends: ClusterTrendItem[] = [];
    for (const item of collected) {
      const finalized = finalizeTrendItem(item, {
        includePosts,
        samplePostLimit,
        unauthenticated: options.unauthenticated,
        isEligibleOwner: options.isEligibleOwner,
        noUnauthByUri: this.noUnauthByUri,
      });
      if (finalized) visibleTrends.push(finalized);
    }

    const page = visibleTrends.slice(cursor, cursor + limit);
    const nextCursor = cursor + page.length < visibleTrends.length ? String(cursor + page.length) : undefined;
    return {
      sourceVersion: this.version,
      windowHours: 6,
      baselineHours: 162,
      refreshedAt: this.refreshedAt,
      rollupsApplied,
      trends: page,
      ...(nextCursor ? { cursor: nextCursor } : {}),
    };
  }

  getClusterTrendFeed(options: ClusterTrendFeedOptions): ClusterTrendFeedResponse | null {
    const trendId = parseTrendFeedParam(options.trendId);
    if (!trendId) throw new InvalidRequest("Invalid trendId");
    const internal = this.byTrendId.get(trendId);
    const postRows = this.postsByTrendId.get(trendId);
    if (!internal && !postRows) return null;

    const limit = Math.max(1, Math.min(100, options.limit ?? 30));
    const cursor = Math.max(0, options.cursor ?? 0);
    const controls = options.controls ?? {};

    const candidates: { post_uri: string; author_did: string; has_no_unauth_label: number; politicalness: number; heat: number }[] =
      postRows && postRows.length > 0
        ? postRows
        : (internal?.postUris ?? []).map((uri) => ({
            post_uri: uri,
            author_did: /^at:\/\/(did:[^/]+)\//.exec(uri)?.[1] ?? "",
            has_no_unauth_label: this.noUnauthByUri.get(uri) ?? 0,
            politicalness: 0,
            heat: 0,
          }));

    const eligible = candidates.filter(
      (row) =>
        options.isEligibleOwner(row.post_uri, options.unauthenticated, row.has_no_unauth_label) &&
        passesControls({ politicalness: row.politicalness, heat: row.heat }, controls),
    );
    const page = eligible.slice(cursor, cursor + limit);
    const nextCursor = cursor + page.length < eligible.length ? String(cursor + page.length) : undefined;

    const finalizedTrend = internal
      ? finalizeTrendItem(internal, {
          includePosts: false,
          samplePostLimit: 0,
          unauthenticated: options.unauthenticated,
          isEligibleOwner: options.isEligibleOwner,
          noUnauthByUri: this.noUnauthByUri,
        })
      : null;

    const trendSummary = finalizedTrend
      ? (({ samplePosts: _ignored, ...rest }) => rest)(finalizedTrend)
      : undefined;

    return {
      trendId,
      ...(trendSummary ? { trend: trendSummary } : {}),
      feed: page.map((row) => ({ post: row.post_uri })),
      ...(nextCursor ? { cursor: nextCursor } : {}),
      unauthenticated: options.unauthenticated,
      meta: {
        control_policy: controlReport(page, controls),
      },
    };
  }
}

export async function loadClusterTrendsFromClickHouse(
  queryJson: <T>(sql: string) => Promise<T[]>,
  preferredVersion?: string | null,
): Promise<ClusterTrendsEngine | null> {
  const versionRows = await queryJson<{ version: string; community_count: number; row_count: number }>(
    `SELECT toString(version) AS version, uniq(community) AS community_count, count() AS row_count
     FROM catbird.cluster_trend_candidates FINAL
     GROUP BY version`,
  );
  const version = selectCommunityVersion(
    versionRows.map((r) => ({
      version: String(r.version),
      communityCount: Number(r.community_count),
      rowCount: Number(r.row_count),
    })),
    preferredVersion ?? DEFAULT_COMMUNITY_VERSION,
  );
  if (!version) return null;

  const safeVersion = version.replace(/[^a-zA-Z0-9._-]/g, "");
  const [communityTrends, sceneTrends, trendPosts, metaRows] = await Promise.all([
    queryJson<ClusterTrendCandidateRow>(
      `SELECT version, community, scene_slug, macro_category, community_label, community_authors_6h,
              rank, trend_id, dedup_key, channel, signal_key, display_label, summary, evidence_fingerprint,
              authors_6h, posts_6h, expected_authors_6h, burst_z, lift, rank_score, cluster_specificity,
              engagers_6h, likes_6h, reposts_6h, quote_authors_6h, reply_authors_6h,
              global_replies, global_quotes, dunk_ratio, global_dunk_ratio,
              political_share, heat_mean, is_political_comm,
              anchor_uri, anchor_author_did, post_uris, author_dids,
              toString(window_start) AS window_start, toString(window_end) AS window_end, toString(updated_at) AS updated_at
       FROM catbird.cluster_trend_candidates FINAL
       WHERE version = '${safeVersion}'
       ORDER BY community ASC, rank ASC`,
    ),
    queryJson<SceneTrendCandidateRow>(
      `SELECT version, scene_slug, macro_category, rank, trend_id, dedup_key, channel,
              signal_key, display_label, summary, evidence_fingerprint,
              source_communities, distinct_communities,
              authors_6h, posts_6h, expected_authors_6h, burst_z, lift, rank_score, cluster_specificity,
              engagers_6h, likes_6h, reposts_6h, quote_authors_6h, reply_authors_6h,
              global_replies, global_quotes, dunk_ratio, global_dunk_ratio,
              political_share, heat_mean, anchor_uri, anchor_author_did, post_uris, author_dids,
              toString(window_start) AS window_start, toString(window_end) AS window_end, toString(updated_at) AS updated_at
       FROM catbird.scene_trend_candidates FINAL
       WHERE version = '${safeVersion}'
       ORDER BY scene_slug ASC, rank ASC`,
    ),
    queryJson<ClusterTrendPostRow>(
      `SELECT version, trend_id, community, scene_slug, rank, post_uri, author_did,
              toString(indexed_at) AS indexed_at, is_anchor, has_no_unauth_label, politicalness, heat
       FROM catbird.cluster_trend_posts FINAL
       WHERE version = '${safeVersion}'
       ORDER BY trend_id ASC, rank ASC`,
    ),
    queryJson<{
      community: number;
      label: string;
      scene_slug: string;
      macro_category: string;
      is_political: number;
    }>(
      `SELECT community, label, scene_slug, macro_category, is_political
       FROM catbird.community_meta FINAL
       WHERE is_junk = 0 AND is_adult = 0`,
    ),
  ]);

  const toNum = (v: unknown) => Number(v ?? 0);
  return new ClusterTrendsEngine({
    version: safeVersion,
    refreshedAt: new Date().toISOString(),
    communityTrends: communityTrends.map((r) => ({
      ...r,
      community: toNum(r.community),
      community_authors_6h: toNum(r.community_authors_6h),
      rank: toNum(r.rank),
      authors_6h: toNum(r.authors_6h),
      posts_6h: toNum(r.posts_6h),
      expected_authors_6h: toNum(r.expected_authors_6h),
      burst_z: toNum(r.burst_z),
      lift: toNum(r.lift),
      rank_score: toNum(r.rank_score),
      cluster_specificity: toNum(r.cluster_specificity),
      engagers_6h: toNum(r.engagers_6h),
      likes_6h: toNum(r.likes_6h),
      reposts_6h: toNum(r.reposts_6h),
      quote_authors_6h: toNum(r.quote_authors_6h),
      reply_authors_6h: toNum(r.reply_authors_6h),
      global_replies: toNum(r.global_replies),
      global_quotes: toNum(r.global_quotes),
      dunk_ratio: toNum(r.dunk_ratio),
      global_dunk_ratio: toNum(r.global_dunk_ratio),
      political_share: toNum(r.political_share),
      heat_mean: toNum(r.heat_mean),
      is_political_comm: toNum(r.is_political_comm),
    })),
    sceneTrends: sceneTrends.map((r) => ({
      ...r,
      rank: toNum(r.rank),
      source_communities: (r.source_communities ?? []).map(toNum),
      distinct_communities: toNum(r.distinct_communities),
      authors_6h: toNum(r.authors_6h),
      posts_6h: toNum(r.posts_6h),
      expected_authors_6h: toNum(r.expected_authors_6h),
      burst_z: toNum(r.burst_z),
      lift: toNum(r.lift),
      rank_score: toNum(r.rank_score),
      cluster_specificity: toNum(r.cluster_specificity),
      engagers_6h: toNum(r.engagers_6h),
      likes_6h: toNum(r.likes_6h),
      reposts_6h: toNum(r.reposts_6h),
      quote_authors_6h: toNum(r.quote_authors_6h),
      reply_authors_6h: toNum(r.reply_authors_6h),
      global_replies: toNum(r.global_replies),
      global_quotes: toNum(r.global_quotes),
      dunk_ratio: toNum(r.dunk_ratio),
      global_dunk_ratio: toNum(r.global_dunk_ratio),
      political_share: toNum(r.political_share),
      heat_mean: toNum(r.heat_mean),
    })),
    trendPosts: trendPosts.map((r) => ({
      ...r,
      community: toNum(r.community),
      rank: toNum(r.rank),
      is_anchor: toNum(r.is_anchor),
      has_no_unauth_label: toNum(r.has_no_unauth_label),
      politicalness: toNum(r.politicalness),
      heat: toNum(r.heat),
    })),
    communityMeta: metaRows.map((m) => ({
      communityId: toNum(m.community),
      label: String(m.label),
      sceneSlug: String(m.scene_slug ?? ""),
      macroCategory: String(m.macro_category ?? ""),
      isPolitical: toNum(m.is_political) === 1,
    })),
  });
}

export async function loadClusterTrendSampleTextsFromClickHouse(
  queryJson: <T>(sql: string) => Promise<T[]>,
  version: string,
): Promise<Map<string, { anchorText?: string; samplePostTexts?: string[] }>> {
  const out = new Map<string, { anchorText?: string; samplePostTexts: string[] }>();
  const safeVersion = version.replace(/[^a-zA-Z0-9._-]/g, "");
  if (!safeVersion) return out;
  try {
    const rows = await queryJson<{
      trend_id: string;
      is_anchor: number;
      rank: number;
      text: string;
    }>(
      `SELECT tp.trend_id AS trend_id, tp.is_anchor AS is_anchor, tp.rank AS rank,
              substringUTF8(replaceRegexpAll(p.text, '\\\\s+', ' '), 1, 280) AS text
       FROM (
         SELECT trend_id, post_uri, author_did, is_anchor, rank
         FROM catbird.cluster_trend_posts FINAL
         WHERE version = '${safeVersion}' AND (is_anchor = 1 OR rank <= 4)
       ) AS tp
       INNER JOIN (
         SELECT did, rkey, argMax(text, rev) AS text, argMax(is_deleted, rev) AS is_del
         FROM catbird.posts
         WHERE rkey_date >= today() - 3
           AND (did, rkey) IN (
             SELECT author_did, splitByChar('/', post_uri)[-1]
             FROM catbird.cluster_trend_posts FINAL
             WHERE version = '${safeVersion}' AND (is_anchor = 1 OR rank <= 4)
           )
         GROUP BY did, rkey
         HAVING is_del = 0
       ) AS p ON p.did = tp.author_did AND p.rkey = splitByChar('/', tp.post_uri)[-1]
       ORDER BY tp.trend_id ASC, tp.is_anchor DESC, tp.rank ASC`,
    );
    for (const r of rows) {
      const txt = String(r.text ?? "").trim();
      if (!txt) continue;
      let bucket = out.get(r.trend_id);
      if (!bucket) {
        bucket = { samplePostTexts: [] };
        out.set(r.trend_id, bucket);
      }
      if (Number(r.is_anchor) === 1 && !bucket.anchorText) {
        bucket.anchorText = txt;
      } else if (bucket.samplePostTexts.length < 4 && !bucket.samplePostTexts.includes(txt)) {
        bucket.samplePostTexts.push(txt);
      }
    }
  } catch {
    // Graceful degradation if posts table is unavailable or empty.
  }
  return out;
}
