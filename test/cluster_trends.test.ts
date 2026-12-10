import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { createHmac, randomUUID } from "node:crypto";
import { createApiHandler, installServingSnapshot } from "../src/api.ts";
import {
  buildTrendFeedUri,
  ClusterTrendsEngine,
  normalizeCanonicalUrl,
  parseTrendFeedParam,
  passesTrendQualityGate,
  selectCommunityVersion,
  type ClusterTrendCandidateRow,
  type ClusterTrendPostRow,
  type SceneTrendCandidateRow,
} from "../src/cluster_trends.ts";
import { createServiceAuthenticator } from "../src/service_auth.ts";
import { IntelVectorStore, quantizeFloat32ToQ8 } from "../src/vector_store.ts";

const AUDIENCE = "did:web:intel.test#catbird_intel";
const BFF_SECRET = "cluster-trends-test-secret-0123456789";
const VIEWER_DID = "did:plc:trendsviewer0000000000001";
const AUTHOR_A = "did:plc:trendsauthora000000000001";
const AUTHOR_B = "did:plc:trendsauthorb000000000002";
const AUTHOR_C = "did:plc:trendsauthorc000000000003";
const HIDDEN_DID = "did:plc:trendshidden0000000000001";
const NO_UNAUTH_DID = "did:plc:trendsnounauth00000000001";

const uri = (did: string, rkey: string) => `at://${did}/app.bsky.feed.post/${rkey}`;

function makeCandidate(overrides: Partial<ClusterTrendCandidateRow>): ClusterTrendCandidateRow {
  return {
    version: "cand5-full-matched",
    community: 105,
    scene_slug: "software-systems-design",
    macro_category: "software_ai_tech",
    community_label: "Web developers and frontend tech",
    community_authors_6h: 118,
    rank: 1,
    trend_id: "c105_default_trend",
    dedup_key: "url:chrome.dev/css-wrapped-2026",
    channel: "link",
    signal_key: "chrome.dev/css-wrapped-2026",
    display_label: "Chrome CSS Wrapped 2026",
    summary: "",
    evidence_fingerprint: "fp_css_wrapped",
    authors_6h: 6,
    posts_6h: 7,
    expected_authors_6h: 0.15,
    burst_z: 6.4,
    lift: 10.0,
    rank_score: 8.6,
    cluster_specificity: 0.82,
    engagers_6h: 0,
    likes_6h: 0,
    reposts_6h: 0,
    quote_authors_6h: 0,
    reply_authors_6h: 0,
    global_replies: 0,
    global_quotes: 0,
    dunk_ratio: 0.0,
    global_dunk_ratio: 0.0,
    political_share: 0.0,
    heat_mean: 0.05,
    is_political_comm: 0,
    anchor_uri: "",
    anchor_author_did: "",
    post_uris: [uri(AUTHOR_A, "3css1"), uri(AUTHOR_B, "3css2")],
    author_dids: [AUTHOR_A, AUTHOR_B],
    ...overrides,
  };
}

function makeSceneCandidate(overrides: Partial<SceneTrendCandidateRow>): SceneTrendCandidateRow {
  return {
    version: "cand5-full-matched",
    scene_slug: "software-systems-design",
    macro_category: "software_ai_tech",
    rank: 1,
    trend_id: "sc_kodak_microfilm",
    dedup_key: "anchor:at://did:plc:trendsauthora000000000001/app.bsky.feed.post/3kodak1",
    channel: "anchor",
    signal_key: uri(AUTHOR_A, "3kodak1"),
    display_label: "Kodak resurrects microfilm for archival storage",
    summary: "",
    evidence_fingerprint: "fp_kodak",
    source_communities: [105, 2294],
    distinct_communities: 2,
    authors_6h: 22,
    posts_6h: 30,
    expected_authors_6h: 0,
    burst_z: 6.48,
    lift: 45.0,
    rank_score: 7.5,
    cluster_specificity: 0.65,
    engagers_6h: 22,
    likes_6h: 18,
    reposts_6h: 8,
    quote_authors_6h: 2,
    reply_authors_6h: 2,
    global_replies: 204,
    global_quotes: 959,
    dunk_ratio: 0.154,
    global_dunk_ratio: 48.0,
    political_share: 0.0,
    heat_mean: 0.08,
    anchor_uri: uri(AUTHOR_A, "3kodak1"),
    anchor_author_did: AUTHOR_A,
    post_uris: [uri(AUTHOR_A, "3kodak1"), uri(AUTHOR_B, "3kodak2"), uri(AUTHOR_C, "3kodak3")],
    author_dids: [AUTHOR_A, AUTHOR_B, AUTHOR_C],
    ...overrides,
  };
}

function signBffHeaders(method: string, viewer = VIEWER_DID): Record<string, string> {
  const iat = Math.floor(Date.now() / 1000);
  const bodyPart = Buffer.from(
    JSON.stringify({ iss: viewer, aud: AUDIENCE, lxm: method, iat, exp: iat + 30, jti: randomUUID() }),
  ).toString("base64url");
  const sig = createHmac("sha256", Buffer.from(BFF_SECRET, "utf8")).update(bodyPart).digest("base64url");
  return { authorization: `Bearer bff.${bodyPart}.${sig}` };
}

describe("community version selection and URL/feed helpers", () => {
  test("selectCommunityVersion picks cand5-full-matched over lexicographically larger v20261019", () => {
    const versions = [
      { version: "v20261019", communityCount: 1500, rowCount: 162390 },
      { version: "cand5-full-matched", communityCount: 8500, rowCount: 3178495 },
    ];
    expect(selectCommunityVersion(versions)).toBe("cand5-full-matched");
    expect(selectCommunityVersion(versions, "v20261019")).toBe("v20261019");
    expect(selectCommunityVersion([], "cand5-full-matched")).toBe("cand5-full-matched");
    expect(selectCommunityVersion([])).toBeNull();
  });

  test("normalizeCanonicalUrl preserves YouTube video IDs and strips tracking noise", () => {
    expect(normalizeCanonicalUrl("https://youtu.be/lbnbHkpQRPw?si=abc123")).toBe(
      "youtube.com/watch?v=lbnbhkpqrpw",
    );
    expect(normalizeCanonicalUrl("https://m.youtube.com/watch?v=lbnbHkpQRPw&feature=share")).toBe(
      "youtube.com/watch?v=lbnbhkpqrpw",
    );
    expect(normalizeCanonicalUrl("https://www.MacRumors.com/2026/12/09/apple-jony-ive/?utm_source=bsky#top")).toBe(
      "macrumors.com/2026/12/09/apple-jony-ive",
    );
    expect(normalizeCanonicalUrl("https://example.com/")).toBe("");
    expect(normalizeCanonicalUrl("not-a-url")).toBe("");
  });

  test("parseTrendFeedParam parses both raw trendIds and scoped ATProto feed generator URIs", () => {
    expect(parseTrendFeedParam("c105_css_wrapped")).toBe("c105_css_wrapped");
    expect(parseTrendFeedParam(buildTrendFeedUri("c105_css_wrapped"))).toBe("c105_css_wrapped");
    expect(parseTrendFeedParam("at://did:plc:other/app.bsky.feed.generator/discover")).toBeNull();
    expect(parseTrendFeedParam("bad id with spaces")).toBeNull();
  });
});

describe("quality gating on live-derived burst profiles", () => {
  const defaultGate = {
    excludePolitical: true,
    maxDunkRatio: 0.75,
    maxGlobalDunkRatio: 25.0,
    minSpecificity: 0.15,
    maxPoliticalShare: 0.5,
  };

  test("rejects high-dunk clickbait storms, good-morning banter, weekday tags, and political spillover", () => {
    // Live Pride & Prejudice dunk storm (c337: dunk=3.0, gq=1250)
    expect(
      passesTrendQualityGate(
        {
          channel: "anchor",
          signal_key: uri(AUTHOR_A, "3dunk"),
          reposts_6h: 0,
          quote_authors_6h: 3,
          reply_authors_6h: 0,
          global_quotes: 1250,
          dunk_ratio: 3.0,
          global_dunk_ratio: 1000,
          political_share: 0.0,
          is_political_comm: 0,
          cluster_specificity: 0.04,
        },
        defaultGate,
      ),
    ).toEqual({ ok: false, reason: "high_dunk_ratio" });

    // Live c178 good-morning check-in banter (rp=1, q=0, r=10)
    expect(
      passesTrendQualityGate(
        {
          channel: "anchor",
          signal_key: uri(AUTHOR_A, "3gm"),
          reposts_6h: 1,
          quote_authors_6h: 0,
          reply_authors_6h: 10,
          global_quotes: 0,
          dunk_ratio: 0.286,
          political_share: 0.0,
          is_political_comm: 0,
          cluster_specificity: 1.0,
        },
        defaultGate,
      ),
    ).toEqual({ ok: false, reason: "social_checkin_banter" });

    // Live c178 #wednesday tag
    expect(
      passesTrendQualityGate(
        {
          channel: "tag",
          signal_key: "#wednesday",
          reposts_6h: 0,
          quote_authors_6h: 0,
          reply_authors_6h: 0,
          global_quotes: 0,
          dunk_ratio: 0,
          political_share: 0.0,
          is_political_comm: 0,
          cluster_specificity: 0.5,
        },
        defaultGate,
      ),
    ).toEqual({ ok: false, reason: "routine_noise_tag" });

    // Live c33 Labour political spillover in non-political sports cluster
    expect(
      passesTrendQualityGate(
        {
          channel: "entity",
          signal_key: "Labour",
          reposts_6h: 0,
          quote_authors_6h: 0,
          reply_authors_6h: 0,
          global_quotes: 0,
          dunk_ratio: 0,
          political_share: 0.85,
          is_political_comm: 0,
          cluster_specificity: 0.4,
        },
        defaultGate,
      ),
    ).toEqual({ ok: false, reason: "political_spillover" });

    // Same political topic is allowed inside an explicitly political community or when excludePolitical=false
    expect(
      passesTrendQualityGate(
        {
          channel: "entity",
          signal_key: "Labour",
          reposts_6h: 0,
          quote_authors_6h: 0,
          reply_authors_6h: 0,
          global_quotes: 0,
          dunk_ratio: 0,
          political_share: 0.85,
          is_political_comm: 1,
          cluster_specificity: 0.4,
        },
        defaultGate,
      ).ok,
    ).toBe(true);
  });
});

describe("ClusterTrendsEngine: intra-merge, cross-cluster dedup, sparse scene rollup, and HTTP serving", () => {
  const sonicAnchorUri = uri(AUTHOR_A, "3sonic_anchor");
  const sonicLinkPostUri = uri(AUTHOR_B, "3sonic_link");
  const appleLinkPost1 = uri(AUTHOR_A, "3apple_eu_1");
  const appleLinkPost2 = uri(AUTHOR_B, "3apple_eu_2");
  const appleEntityPost3 = uri(AUTHOR_C, "3apple_eu_3");

  const communityTrends: ClusterTrendCandidateRow[] = [
    // Community 105: genuine trend + one hidden-author post mixed in
    makeCandidate({
      community: 105,
      trend_id: "c105_css_wrapped",
      dedup_key: "url:chrome.dev/css-wrapped-2026",
      rank_score: 9.2,
      post_uris: [uri(AUTHOR_A, "3css1"), uri(HIDDEN_DID, "3css_hidden"), uri(NO_UNAUTH_DID, "3css_nounauth")],
      author_dids: [AUTHOR_A, HIDDEN_DID, NO_UNAUTH_DID],
    }),
    // Community 1033: intra-cluster link + entity pair sharing post URIs -> merges into channel='multi'
    makeCandidate({
      community: 1033,
      community_label: "Tech journalists and Apple news",
      scene_slug: "",
      community_authors_6h: 73,
      trend_id: "c1033_apple_eu_link",
      dedup_key: "url:macrumors.com/2026/12/09/apple-fights-2-billion-eu-antitrust-fine",
      channel: "link",
      signal_key: "macrumors.com/2026/12/09/apple-fights-2-billion-eu-antitrust-fine",
      display_label: "Apple Fights $2B EU Antitrust Fine",
      rank_score: 8.1,
      authors_6h: 4,
      post_uris: [appleLinkPost1, appleLinkPost2],
      author_dids: [AUTHOR_A, AUTHOR_B],
    }),
    makeCandidate({
      community: 1033,
      community_label: "Tech journalists and Apple news",
      scene_slug: "",
      community_authors_6h: 73,
      rank: 2,
      trend_id: "c1033_apple_eu_entity",
      dedup_key: "tok:app store",
      channel: "entity",
      signal_key: "App Store",
      display_label: "App Store",
      rank_score: 5.5,
      authors_6h: 5,
      post_uris: [appleLinkPost1, appleEntityPost3],
      author_dids: [AUTHOR_A, AUTHOR_C],
    }),
    // Cross-cluster dedup pair: Sonic 4 trailer spiking in BOTH c178 (anchor) and c248 (link)
    makeCandidate({
      community: 178,
      community_label: "Gamer streamers and RPG fans",
      scene_slug: "jrpg-streamers",
      macro_category: "games_interactive",
      community_authors_6h: 342,
      trend_id: "c178_sonic4_anchor",
      dedup_key: "url:youtube.com/watch?v=lbnbhkpqrpw",
      channel: "anchor",
      signal_key: sonicAnchorUri,
      display_label: "Sonic the Hedgehog 4 Official Trailer",
      rank_score: 10.4,
      authors_6h: 7,
      reposts_6h: 4,
      quote_authors_6h: 2,
      likes_6h: 7,
      global_quotes: 121,
      dunk_ratio: 0.182,
      cluster_specificity: 0.55,
      anchor_uri: sonicAnchorUri,
      anchor_author_did: AUTHOR_A,
      post_uris: [sonicAnchorUri, uri(AUTHOR_C, "3sonic_quote1")],
      author_dids: [AUTHOR_A, AUTHOR_C],
    }),
    makeCandidate({
      community: 248,
      community_label: "Video game journalists and critics",
      scene_slug: "games-critics",
      macro_category: "games_interactive",
      community_authors_6h: 148,
      trend_id: "c248_sonic4_link",
      dedup_key: "url:youtube.com/watch?v=lbnbhkpqrpw",
      channel: "link",
      signal_key: "youtube.com/watch?v=lbnbhkpqrpw",
      display_label: "Sonic 4 Trailer (YouTube)",
      rank_score: 7.4,
      authors_6h: 5,
      cluster_specificity: 0.45,
      post_uris: [sonicLinkPostUri],
      author_dids: [AUTHOR_B],
    }),
    // Noise candidates in c178 that MUST be gated out (good-morning banter + #wednesday tag)
    makeCandidate({
      community: 178,
      community_label: "Gamer streamers and RPG fans",
      scene_slug: "jrpg-streamers",
      macro_category: "games_interactive",
      community_authors_6h: 342,
      rank: 2,
      trend_id: "c178_gm_banter",
      dedup_key: "anchor:at://did:plc:trendsauthora000000000001/app.bsky.feed.post/3gm",
      channel: "anchor",
      signal_key: uri(AUTHOR_A, "3gm"),
      display_label: "Good morning friends! Happy Wednesday!",
      rank_score: 12.0,
      reposts_6h: 1,
      quote_authors_6h: 0,
      reply_authors_6h: 10,
      likes_6h: 34,
      dunk_ratio: 0.286,
      anchor_uri: uri(AUTHOR_A, "3gm"),
      anchor_author_did: AUTHOR_A,
      post_uris: [uri(AUTHOR_A, "3gm")],
      author_dids: [AUTHOR_A],
    }),
    makeCandidate({
      community: 178,
      community_label: "Gamer streamers and RPG fans",
      scene_slug: "jrpg-streamers",
      macro_category: "games_interactive",
      community_authors_6h: 342,
      rank: 3,
      trend_id: "c178_wednesday_tag",
      dedup_key: "tok:wednesday",
      channel: "tag",
      signal_key: "#wednesday",
      display_label: "#wednesday",
      rank_score: 11.0,
    }),
  ];

  const sceneTrends: SceneTrendCandidateRow[] = [
    makeSceneCandidate({
      trend_id: "sc_kodak_microfilm",
      scene_slug: "software-systems-design",
      rank_score: 8.4,
    }),
    makeSceneCandidate({
      trend_id: "sc_youtube_shorts_off",
      scene_slug: "software-systems-design",
      rank: 2,
      dedup_key: "anchor:at://did:plc:trendsauthorb000000000002/app.bsky.feed.post/3ytshorts",
      signal_key: uri(AUTHOR_B, "3ytshorts"),
      display_label: "YouTube adds option to hide Shorts feed",
      rank_score: 7.2,
      anchor_uri: uri(AUTHOR_B, "3ytshorts"),
      anchor_author_did: AUTHOR_B,
      post_uris: [uri(AUTHOR_B, "3ytshorts"), uri(AUTHOR_C, "3ytshorts2")],
      author_dids: [AUTHOR_B, AUTHOR_C],
    }),
  ];

  const trendPosts: ClusterTrendPostRow[] = [
    {
      version: "cand5-full-matched",
      trend_id: "c105_css_wrapped",
      community: 105,
      scene_slug: "software-systems-design",
      rank: 1,
      post_uri: uri(AUTHOR_A, "3css1"),
      author_did: AUTHOR_A,
      indexed_at: "2026-12-09T14:00:00.000Z",
      is_anchor: 0,
      has_no_unauth_label: 0,
      politicalness: 0.0,
      heat: 0.05,
    },
    {
      version: "cand5-full-matched",
      trend_id: "c105_css_wrapped",
      community: 105,
      scene_slug: "software-systems-design",
      rank: 2,
      post_uri: uri(HIDDEN_DID, "3css_hidden"),
      author_did: HIDDEN_DID,
      indexed_at: "2026-12-09T14:01:00.000Z",
      is_anchor: 0,
      has_no_unauth_label: 0,
      politicalness: 0.0,
      heat: 0.05,
    },
    {
      version: "cand5-full-matched",
      trend_id: "c105_css_wrapped",
      community: 105,
      scene_slug: "software-systems-design",
      rank: 3,
      post_uri: uri(NO_UNAUTH_DID, "3css_nounauth"),
      author_did: NO_UNAUTH_DID,
      indexed_at: "2026-12-09T14:02:00.000Z",
      is_anchor: 0,
      has_no_unauth_label: 1,
      politicalness: 0.0,
      heat: 0.05,
    },
    {
      version: "cand5-full-matched",
      trend_id: "c105_css_wrapped",
      community: 105,
      scene_slug: "software-systems-design",
      rank: 4,
      post_uri: uri(AUTHOR_C, "3css_hot"),
      author_did: AUTHOR_C,
      indexed_at: "2026-12-09T14:03:00.000Z",
      is_anchor: 0,
      has_no_unauth_label: 0,
      politicalness: 0.7,
      heat: 0.8,
    },
  ];

  const engine = new ClusterTrendsEngine({
    version: "cand5-full-matched",
    refreshedAt: "2026-12-09T15:00:00.000Z",
    communityTrends,
    sceneTrends,
    trendPosts,
    communityMeta: [
      {
        communityId: 497,
        label: "iOS and Swift developers",
        sceneSlug: "software-systems-design",
        macroCategory: "software_ai_tech",
        authors6h: 33, // sparse (<40 authors/6h) and 0 local trends -> triggers scene rollup!
      },
    ],
  });

  const qvec = quantizeFloat32ToQ8(Array.from({ length: 256 }, (_, i) => (i === 0 ? 1 : 0)));
  const vectorStore = IntelVectorStore.fromFixtures({
    generation: "cand5-full-matched-test",
    actors: [
      { did: VIEWER_DID, topCommunityIds: [105], all: Array.from({ length: 256 }, (_, i) => (i === 0 ? 1 : 0)) },
      { did: HIDDEN_DID, hiddenFromRecommendations: true, topCommunityIds: [105] },
    ],
    communities: [
      {
        communityId: 105,
        label: "Web developers and frontend tech",
        description: "CSS and web engineering",
        sceneSlug: "software-systems-design",
        macroCategory: "software_ai_tech",
        samplePostUris: [uri(AUTHOR_A, "3css1")],
        sampleAccountDids: [AUTHOR_A],
        centPostsQ8B64: qvec.q8Bytes.$bytes,
        centPostsScaleFp16: qvec.scaleFp16,
        centFusedQ8B64: qvec.q8Bytes.$bytes,
        centFusedScaleFp16: qvec.scaleFp16,
        centT1Q8B64: qvec.q8Bytes.$bytes,
        centT1ScaleFp16: qvec.scaleFp16,
      },
    ],
  });

  const capturedSql: string[] = [];
  let server: ReturnType<typeof Bun.serve>;

  beforeAll(() => {
    installServingSnapshot({
      communities: [],
      items: [],
      directory: [],
      hiddenDids: [HIDDEN_DID],
      noUnauthDids: [NO_UNAUTH_DID],
      version: "cand5-full-matched",
    });
    const authenticate = createServiceAuthenticator({
      audience: AUDIENCE,
      resolveAtprotoKey: async () => {
        throw new Error("unexpected DID key resolution in BFF test");
      },
      internalBffSecret: BFF_SECRET,
    });
    server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: createApiHandler({
        authenticate,
        clusterTrends: engine,
        vectorStore,
        queryClickHouse: async (sql) => {
          capturedSql.push(sql);
          return [{ communityId: 105, currentCount: 40, previousCount: 10, authorCount: 25 }];
        },
      }),
    });
  });

  afterAll(() => {
    server.stop(true);
  });

  const get = async (path: string, headers?: HeadersInit) => {
    const res = await fetch(new URL(path, server.url), { headers });
    return { status: res.status, body: (await res.json()) as any };
  };

  test("cross-cluster dedup collapses Sonic 4 across c178+c248 and records alsoTrendingInCommunityIds", async () => {
    const res = await get("/xrpc/blue.catbird.intel.getClusterTrends?communityIds=178,248&scope=community");
    expect(res.status).toBe(200);
    expect(res.body.sourceVersion).toBe("cand5-full-matched");
    // Good-morning banter + #wednesday tag in c178 were gated out; Sonic 4 deduplicated across 178+248 -> 1 trend!
    expect(res.body.trends).toHaveLength(1);
    const sonic = res.body.trends[0];
    expect(sonic.trendId).toBe("c178_sonic4_anchor");
    expect(sonic.communityId).toBe(178);
    expect(sonic.alsoTrendingInCommunityIds).toEqual([248]);
    expect(sonic.anchorPost).toEqual({ post: sonicAnchorUri });
    // Post URIs from both communities are unioned into samplePosts
    const sampleUris = sonic.samplePosts.map((p: any) => p.post);
    expect(sampleUris).toContain(sonicAnchorUri);
    expect(sampleUris).toContain(sonicLinkPostUri);
    expect(sonic.feedParams.feed).toBe(buildTrendFeedUri("c178_sonic4_anchor"));

    // With dedup=false, both cluster entries remain distinct
    const undeduped = await get(
      "/xrpc/blue.catbird.intel.getClusterTrends?communityIds=178,248&scope=community&dedup=false",
    );
    expect(undeduped.status).toBe(200);
    expect(undeduped.body.trends).toHaveLength(2);
  });

  test("intra-cluster merge fuses corroborating link + entity bursts in c1033 into channel='multi'", async () => {
    const res = await get("/xrpc/blue.catbird.intel.getClusterTrends?communityId=1033&scope=community");
    expect(res.status).toBe(200);
    expect(res.body.trends).toHaveLength(1);
    const apple = res.body.trends[0];
    expect(apple.channel).toBe("multi");
    expect(apple.metrics.authors6h).toBe(5);
    expect(apple.metrics.rankScore).toBeGreaterThan(8.1);
    const uris = apple.samplePosts.map((p: any) => p.post);
    expect(uris).toContain(appleLinkPost1);
    expect(uris).toContain(appleLinkPost2);
    expect(uris).toContain(appleEntityPost3);
  });

  test("same-community anchor + link sharing identical dedup_key keep distinct trendIds and merge into multi", async () => {
    const sharedDedupKey = "url:youtube.com/watch?v=sharedvid11";
    const anchorPost = uri(AUTHOR_A, "3shared_anc");
    const linkPost = uri(AUTHOR_B, "3shared_lnk");
    const multiEngine = new ClusterTrendsEngine({
      version: "cand5-full-matched",
      refreshedAt: "2026-12-09T15:00:00.000Z",
      communityTrends: [
        makeCandidate({
          community: 178,
          trend_id: "c178_anchor_111111111111",
          dedup_key: sharedDedupKey,
          channel: "anchor",
          signal_key: anchorPost,
          display_label: "Shared trailer anchor",
          rank_score: 9.0,
          reposts_6h: 5,
          quote_authors_6h: 2,
          likes_6h: 12,
          anchor_uri: anchorPost,
          anchor_author_did: AUTHOR_A,
          post_uris: [anchorPost],
          author_dids: [AUTHOR_A],
        }),
        makeCandidate({
          community: 178,
          rank: 2,
          trend_id: "c178_link_222222222222",
          dedup_key: sharedDedupKey,
          channel: "link",
          signal_key: "youtube.com/watch?v=sharedvid11",
          display_label: "youtube.com/watch?v=sharedvid11",
          rank_score: 7.0,
          post_uris: [linkPost],
          author_dids: [AUTHOR_B],
        }),
      ],
      sceneTrends: [],
      trendPosts: [],
    });
    const res = multiEngine.getClusterTrends({
      communityIds: [178],
      scope: "community",
      unauthenticated: false,
      isEligibleOwner: () => true,
    });
    expect(res.trends).toHaveLength(1);
    expect(res.trends[0]!.channel).toBe("multi");
    expect(res.trends[0]!.trendId).toBe("c178_anchor_111111111111");
    expect(res.trends[0]!.samplePosts.map((p) => p.post)).toEqual([anchorPost, linkPost]);
    // Both underlying channel-scoped trendIds remain independently addressable without clobbering
    expect(
      multiEngine.getClusterTrendFeed({
        trendId: "c178_anchor_111111111111",
        unauthenticated: false,
        isEligibleOwner: () => true,
      })?.feed,
    ).toEqual([{ post: anchorPost }]);
    expect(
      multiEngine.getClusterTrendFeed({
        trendId: "c178_link_222222222222",
        unauthenticated: false,
        isEligibleOwner: () => true,
      })?.feed,
    ).toEqual([{ post: linkPost }]);
  });

  test("sparse cluster c497 (iOS/Swift) rolls up to scene_slug='software-systems-design' in auto scope", async () => {
    const res = await get("/xrpc/blue.catbird.intel.getClusterTrends?communityId=497");
    expect(res.status).toBe(200);
    expect(res.body.rollupsApplied).toEqual([
      {
        communityId: 497,
        sceneSlug: "software-systems-design",
        reason: "sparse_activity",
        addedCount: 2,
      },
    ]);
    expect(res.body.trends).toHaveLength(2);
    expect(res.body.trends[0].scope).toBe("scene_rollup");
    expect(res.body.trends[0].communityId).toBe(497);
    expect(res.body.trends[0].sceneSlug).toBe("software-systems-design");
    expect(res.body.trends[0].trendId).toBe("sc_kodak_microfilm");

    // scope=community disables scene rollup strictly
    const strict = await get("/xrpc/blue.catbird.intel.getClusterTrends?communityId=497&scope=community");
    expect(strict.status).toBe(200);
    expect(strict.body.rollupsApplied).toEqual([]);
    expect(strict.body.trends).toHaveLength(0);

    // Direct sceneSlug query serves scene-scoped trends
    const byScene = await get("/xrpc/blue.catbird.intel.getClusterTrends?sceneSlug=software-systems-design");
    expect(byScene.status).toBe(200);
    expect(byScene.body.trends).toHaveLength(2);
    expect(byScene.body.trends[0].scope).toBe("scene");
  });

  test("A1 visibility filters hidden authors always and !no-unauthenticated only when unauthenticated", async () => {
    const unauth = await get("/xrpc/blue.catbird.intel.getClusterTrends?communityId=105&scope=community");
    expect(unauth.status).toBe(200);
    expect(unauth.body.unauthenticated).toBe(true);
    const unauthUris = unauth.body.trends[0].samplePosts.map((p: any) => p.post);
    expect(unauthUris).toEqual([uri(AUTHOR_A, "3css1")]);
    expect(JSON.stringify(unauth.body)).not.toContain(HIDDEN_DID);
    expect(JSON.stringify(unauth.body)).not.toContain(NO_UNAUTH_DID);

    const auth = await get(
      "/xrpc/blue.catbird.intel.getClusterTrends?communityId=105&scope=community",
      signBffHeaders("blue.catbird.intel.getClusterTrends"),
    );
    expect(auth.status).toBe(200);
    expect(auth.body.unauthenticated).toBe(false);
    const authUris = auth.body.trends[0].samplePosts.map((p: any) => p.post);
    expect(authUris).toContain(uri(AUTHOR_A, "3css1"));
    expect(authUris).toContain(uri(NO_UNAUTH_DID, "3css_nounauth"));
    expect(authUris).not.toContain(uri(HIDDEN_DID, "3css_hidden"));
  });

  test("scoped trend-feed skeleton works via both getClusterTrendFeed and app.bsky.feed.getFeedSkeleton", async () => {
    // Dedicated XRPC endpoint with cursor pagination (authenticated so AUTHOR_A, NO_UNAUTH_DID, AUTHOR_C are eligible; HIDDEN_DID excluded)
    const p1 = await get(
      "/xrpc/blue.catbird.intel.getClusterTrendFeed?trendId=c105_css_wrapped&limit=2",
      signBffHeaders("blue.catbird.intel.getClusterTrendFeed"),
    );
    expect(p1.status).toBe(200);
    expect(p1.body.trendId).toBe("c105_css_wrapped");
    expect(p1.body.feed).toEqual([{ post: uri(AUTHOR_A, "3css1") }, { post: uri(NO_UNAUTH_DID, "3css_nounauth") }]);
    expect(p1.body.cursor).toBe("2");

    const p2 = await get(
      "/xrpc/blue.catbird.intel.getClusterTrendFeed?trendId=c105_css_wrapped&limit=2&cursor=2",
      signBffHeaders("blue.catbird.intel.getClusterTrendFeed"),
    );
    expect(p2.status).toBe(200);
    expect(p2.body.feed).toEqual([{ post: uri(AUTHOR_C, "3css_hot") }]);
    expect(p2.body.cursor).toBeUndefined();

    // Native app.bsky.feed.getFeedSkeleton with scoped feed AT-URI + optional baseline_score_cutoff
    const feedUri = encodeURIComponent(buildTrendFeedUri("c105_css_wrapped"));
    const cutoff = encodeURIComponent(JSON.stringify({ politicalness: 0.3, heat: 0.3 }));
    const skel = await get(
      `/xrpc/app.bsky.feed.getFeedSkeleton?feed=${feedUri}&baseline_score_cutoff=${cutoff}`,
      signBffHeaders("app.bsky.feed.getFeedSkeleton"),
    );
    expect(skel.status).toBe(200);
    expect(skel.body.trendId).toBe("c105_css_wrapped");
    // AUTHOR_C (pol=0.7, heat=0.8) filtered by cutoff; HIDDEN_DID always excluded
    expect(skel.body.feed).toEqual([
      { post: uri(AUTHOR_A, "3css1") },
      { post: uri(NO_UNAUTH_DID, "3css_nounauth") },
    ]);

    // Unknown trend returns 404
    const missing = await get("/xrpc/blue.catbird.intel.getClusterTrendFeed?trendId=does_not_exist");
    expect(missing.status).toBe(404);
  });

  test("getTopicClusters joins known_for (cand5-full-matched) instead of stale author_mode_mix", async () => {
    capturedSql.length = 0;
    const res = await get(
      "/xrpc/blue.catbird.intel.getTopicClusters?windowHours=24",
      signBffHeaders("blue.catbird.intel.getTopicClusters"),
    );
    expect(res.status).toBe(200);
    expect(capturedSql).toHaveLength(1);
    expect(capturedSql[0]).toContain("catbird.known_for FINAL");
    expect(capturedSql[0]).toContain("version = 'cand5-full-matched'");
    expect(capturedSql[0]).not.toContain("author_mode_mix");
    expect(res.body.clusters[0].clusterId).toBe(105);
    expect(res.body.clusters[0].postCount).toBe(40);
  });

  test("authenticated getClusterTrends without communityIds personalizes to viewer followed cand5 communities", async () => {
    capturedSql.length = 0;
    const res = await get(
      "/xrpc/blue.catbird.intel.getClusterTrends?scope=community",
      signBffHeaders("blue.catbird.intel.getClusterTrends"),
    );
    expect(res.status).toBe(200);
    expect(capturedSql).toHaveLength(1);
    expect(capturedSql[0]).toContain("catbird.follows FINAL");
    expect(capturedSql[0]).toContain("catbird.known_for AS k FINAL");
    expect(capturedSql[0]).toContain(VIEWER_DID);
    expect(res.body.trends.map((t: any) => t.trendId)).toEqual(["c105_css_wrapped"]);
  });

  test("/health exposes cluster_trends counts and unloaded engine returns 503", async () => {
    const health = await get("/health");
    expect(health.status).toBe(200);
    expect(health.body.cluster_trends).toMatchObject({
      version: "cand5-full-matched",
      communitiesWithTrends: 4,
      scenesWithTrends: 1,
    });

    const emptyServer = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: createApiHandler({ clusterTrends: null }),
    });
    try {
      const r = await fetch(new URL("/xrpc/blue.catbird.intel.getClusterTrends?communityId=105", emptyServer.url));
      expect(r.status).toBe(503);
    } finally {
      emptyServer.stop(true);
    }
  });
});
