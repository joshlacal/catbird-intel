import { existsSync } from "node:fs";
import { describe, expect, test } from "bun:test";
import { createApiHandler } from "../src/api.ts";
import {
  S17CatalogEngine,
  shouldRecommendOriginalsOnlyForMember,
  type IntelCommunityEntry,
  type IntelMemberEntry,
  type IntelServingBundleV2,
} from "../src/intel_catalog.ts";
import { LIVE_ONBOARDING_DEFAULTS, LiveOnboardingEngine } from "../src/onboarding_live.ts";
import {
  CANONICAL_TOPIC_LENSES,
  TOPIC_LENS_PUBLISHER_DID,
  matchTopicLensesForQuery,
} from "../src/onboarding_topics.ts";

const CANDIDATE_BUNDLE_PATH =
  "/Users/joshlacalamito/catbird-lake-local/s17-picker-v1-20261030/intel_serving_v2.candidate-20261201.json";

function makeMember(cid: number, idx: number, overrides: Partial<IntelMemberEntry> = {}): IntelMemberEntry {
  const did = `did:plc:t${cid}m${String(idx).padStart(3, "0")}`;
  return {
    did,
    role: idx === 0 ? "anchor_creator" : idx === 1 ? "visual_maker" : idx === 2 ? "scene_curator" : "conversationalist",
    recommendedMode: "follow_all",
    whyPicked: idx === 3 ? "Shares field notes, articles and links" : `Voice ${idx} in community ${cid}`,
    rankScoreBps: 9400 - idx * 120,
    repostShareBps: 1200,
    mediaShareBps: 2500,
    estimatedPostsPerWeek: idx === 1 ? 49 : 14,
    followers: 4_000 + idx * 500,
    samplePostUri: `at://${did}/app.bsky.feed.post/3ltopic${cid}${idx}`,
    ...overrides,
  };
}

function makeCommunity(
  cid: number,
  title: string,
  description: string,
  sceneId: number,
  sceneSlug: string,
  sceneTitle: string,
  macroCategory: string,
  curatedListTags: string[],
  searchTerms: string[],
): IntelCommunityEntry {
  const vec = new Int8Array(256);
  vec[cid % 256] = 90;
  const members = Array.from({ length: 12 }, (_, i) => makeMember(cid, i));
  return {
    communityId: cid,
    title,
    description,
    sceneId,
    sceneSlug,
    sceneTitle,
    macroCategory,
    symbolName: "sparkles",
    eligibleCount: 42,
    postCoherenceBps: 7600,
    socialCoherenceBps: 7200,
    curatedListTags,
    searchTerms,
    centPostsInt8B64: Buffer.from(vec.buffer).toString("base64"),
    neighborCommunityIds: [],
    samplePostUris: members.slice(0, 3).map((m) => m.samplePostUri!),
    previewPostUris: members.slice(3, 6).map((m) => m.samplePostUri!),
    sampleAccountDids: members.slice(0, 6).map((m) => m.did),
    feedGeneratorUris: [`at://${members[0]!.did}/app.bsky.feed.generator/scene-${cid}`],
    starterPackUris: [],
    members,
  };
}

function buildTopicsSyntheticBundle(): IntelServingBundleV2 {
  const communities: IntelCommunityEntry[] = [
    makeCommunity(
      4155,
      "Interior design and architecture",
      "Interior designers, architectural digest readers, mid-century furniture, and home renovation projects.",
      74,
      "interior-design-home",
      "Interior Design & Home",
      "cities_craft_food",
      ["interior design", "home decor"],
      ["architecture", "interiors"],
    ),
    makeCommunity(
      6068,
      "Beekeepers and home growers",
      "Backyard chickens, laying hens, apiaries, beekeeping, and small-scale homesteaders.",
      72,
      "homestead-bees-chickens",
      "Homesteading, Bees & Chickens",
      "science_nature",
      ["beekeeping", "backyard chickens"],
      ["apiary", "hens"],
    ),
    makeCommunity(
      1639,
      "Bridgerton Polin fandom",
      "Bridgerton, Netflix period romance, Stranger Things crossovers, and streaming TV recaps.",
      31,
      "streaming-tv-fandom",
      "Streaming TV & Fandom",
      "film_tv_anime",
      ["bridgerton", "netflix"],
      ["polin", "tv"],
    ),
    makeCommunity(
      6146,
      "UK reality TV fans",
      "Great British Bake Off, Strictly Come Dancing, The Traitors, and cozy British reality television.",
      32,
      "reality-cozy-tv",
      "Cozy & Reality TV",
      "film_tv_anime",
      ["bake off", "strictly"],
      ["gbbo", "traitors"],
    ),
    makeCommunity(
      4607,
      "Orchid, succulent & houseplant growers",
      "Indoor houseplants, orchids, succulents, and flower gardening.",
      28,
      "houseplants-gardening",
      "Houseplants & Gardening",
      "science_nature",
      ["houseplants", "orchids"],
      ["succulents", "plants"],
    ),
    makeCommunity(
      2473,
      "Home sewing and dressmaking",
      "Garment sewing, quilting, knitting, and handmade textiles.",
      75,
      "fiber-arts-sewing",
      "Sewing & Fiber Arts",
      "cities_craft_food",
      ["sewing", "dressmaking"],
      ["sewists", "quilting"],
    ),
    // Polysemy / noise traps that used to pollute "chicken news" and "netflix"
    makeCommunity(
      9001,
      "Rooster Teeth & RWBY animation fans",
      "Rooster Teeth podcasts, Red vs Blue, and RWBY.",
      90,
      "rooster-teeth",
      "Web Animation",
      "games_interactive",
      ["rooster teeth", "chicken"],
      ["rooster", "chicken", "news"],
    ),
    makeCommunity(
      9002,
      "Pro wrestling news & dirt sheets",
      "Daily wrestling news, promos, and PPV recaps.",
      91,
      "pro-wrestling",
      "Pro Wrestling",
      "sports_motorsport",
      ["wrestling news"],
      ["news", "netflix", "raw"],
    ),
    makeCommunity(
      9003,
      "Boston sports radio & Red Sox",
      "Boston sports talk, Celtics, and Netflix sports docs.",
      92,
      "boston-sports",
      "North American Sports",
      "sports_motorsport",
      ["boston sports"],
      ["netflix", "news"],
    ),
  ];

  return {
    catalogVersion: "synthetic_topics_v1",
    generatedAt: "2026-12-01T00:00:00Z",
    sourceCardsSha256: "f".repeat(64),
    totalScenes: 9,
    totalCommunities: communities.length,
    totalUniqueAccounts: communities.length * 12,
    noUnauthDids: [],
    hideFromRecsDids: [],
    highHostilityPairs: [],
    warmStartIndex: {},
    scenes: communities.map((c) => ({
      sceneId: c.sceneId,
      sceneSlug: c.sceneSlug,
      sceneTitle: c.sceneTitle,
      macroCategory: c.macroCategory,
      symbolName: c.symbolName,
      cardCount: 1,
      totalEligibleAccounts: c.eligibleCount,
      topCommunityIds: [c.communityId],
    })),
    communities,
    tasteDuels: [],
  };
}

describe("Canonical Topic Lenses & mainstream query resolution", () => {
  test("defines the exact 7 feed-proto Topic Lens AT-URIs on did:plc:xg4h4n7w5mh3m4uoi27me4hh", () => {
    expect(TOPIC_LENS_PUBLISHER_DID).toBe("did:plc:xg4h4n7w5mh3m4uoi27me4hh");
    expect(CANONICAL_TOPIC_LENSES.map((l) => l.slug)).toEqual([
      "topic-interior-home",
      "topic-houseplants-garden",
      "topic-chickens-homestead",
      "topic-streaming-tv",
      "topic-cozy-tv",
      "topic-crafts-makers",
      "topic-home-cooking",
    ]);
    for (const lens of CANONICAL_TOPIC_LENSES) {
      expect(lens.uri).toBe(`at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/${lens.slug}`);
    }
  });

  test("matches mainstream queries to Topic Lenses while blocking polysemy traps", () => {
    expect(matchTopicLensesForQuery("interior decorators").map((l) => l.slug)).toContain("topic-interior-home");
    expect(matchTopicLensesForQuery("chicken news").map((l) => l.slug)).toEqual(["topic-chickens-homestead"]);
    expect(matchTopicLensesForQuery("chickens").map((l) => l.slug)).toEqual(["topic-chickens-homestead"]);
    expect(matchTopicLensesForQuery("netflix").map((l) => l.slug)).toEqual(["topic-streaming-tv"]);
    expect(matchTopicLensesForQuery("stranger things").map((l) => l.slug)).toEqual(["topic-streaming-tv"]);
    expect(matchTopicLensesForQuery("bridgerton").map((l) => l.slug)).toEqual(["topic-streaming-tv"]);
    expect(matchTopicLensesForQuery("bake off").map((l) => l.slug)).toContain("topic-cozy-tv");
    expect(matchTopicLensesForQuery("houseplants").map((l) => l.slug)).toEqual(["topic-houseplants-garden"]);

    // Polysemy exclusions
    expect(matchTopicLensesForQuery("Rooster Teeth")).toEqual([]);
    expect(matchTopicLensesForQuery("chicken nuggets")).toEqual([]);
    expect(matchTopicLensesForQuery("fried chicken sandwich")).toEqual([]);
    expect(matchTopicLensesForQuery("Anaheim Ducks")).toEqual([]);
    expect(matchTopicLensesForQuery("AWS cloud architect")).toEqual([]);
    expect(matchTopicLensesForQuery("Olive Garden")).toEqual([]);
    expect(matchTopicLensesForQuery("yarn lock workspace")).toEqual([]);
  });

  test("query-only lineups keep matches and omit unrelated default scenes", async () => {
    const football = makeCommunity(
      100, "Football tactics", "Formation analysis and match reports.",
      100, "football", "Football", "sports_motorsport", [], ["football", "tactics"],
    );
    const seedDid = "did:plc:seed-for-football";
    const catalog = new S17CatalogEngine({
      ...buildTopicsSyntheticBundle(),
      communities: [football],
      warmStartIndex: { [seedDid]: [[100, 10_000]] },
    });
    const live = new LiveOnboardingEngine({ catalog, random: () => 0.25 });
    const viewer = { did: null, unauthenticated: true } as const;
    const explicit = { selections: [], queries: ["chicken news"], seedFollowDids: [seedDid] };
    const lineups = [
      catalog.solveBundle({ ...explicit, unauthenticated: true }),
      await live.solveBundle(explicit, viewer),
    ];
    for (const lineup of lineups) {
      expect(lineup.follows).toEqual([]);
      expect(lineup.feeds.map((feed) => feed.uri)).toEqual([
        `at://${TOPIC_LENS_PUBLISHER_DID}/app.bsky.feed.generator/topic-chickens-homestead`,
      ]);
    }

    const unmatched = { selections: [], q: "!!!" };
    expect(catalog.solveBundle({ ...unmatched, unauthenticated: true }).follows).toEqual([]);
    expect((await live.solveBundle(unmatched, viewer)).follows).toEqual([]);
    expect(catalog.solveBundle({ selections: [], unauthenticated: true }).follows.length).toBeGreaterThan(0);
    expect((await live.solveBundle({ selections: [] }, viewer)).follows.length).toBeGreaterThan(0);
  });

  test("getCatalog, listCommunities, and solveBundle wire Topic Lenses first and suppress polysemy noise", async () => {
    const bundle = buildTopicsSyntheticBundle();
    const catalog = new S17CatalogEngine(bundle);
    const live = new LiveOnboardingEngine({ catalog, random: () => 0.25 });
    const handler = createApiHandler({
      authenticate: async () => "did:plc:viewer-topics-test",
      catalogEngine: catalog,
      liveOnboarding: live,
      vectorStore: null,
    });

    // 1. "interior decorators" -> #4155 + topic-interior-home
    const interiorRes = await (
      await handler(new Request("http://intel.local/xrpc/blue.catbird.onboarding.getCatalog?q=interior%20decorators"))
    ).json() as {
      featuredCommunities: { communityId: number; feedGeneratorUris: string[] }[];
      topicFeeds?: { uri: string; communityId: number }[];
    };
    expect(interiorRes.featuredCommunities[0]?.communityId).toBe(4155);
    expect(interiorRes.featuredCommunities[0]?.feedGeneratorUris[0]).toBe(
      "at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/topic-interior-home",
    );
    expect(interiorRes.topicFeeds?.[0]?.uri).toBe(
      "at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/topic-interior-home",
    );

    // 2. "chicken news" -> #6068 + topic-chickens-homestead; NEVER Rooster Teeth (#9001) or Pro wrestling (#9002)!
    const chickenRes = await (
      await handler(new Request("http://intel.local/xrpc/blue.catbird.intel.listCommunities?q=chicken%20news"))
    ).json() as {
      communities: { communityId: number; title: string }[];
      topicFeeds?: { uri: string }[];
    };
    expect(chickenRes.communities.map((c) => c.communityId)).toContain(6068);
    expect(chickenRes.communities.map((c) => c.communityId)).not.toContain(9001);
    expect(chickenRes.communities.map((c) => c.communityId)).not.toContain(9002);
    expect(chickenRes.topicFeeds?.[0]?.uri).toBe(
      "at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/topic-chickens-homestead",
    );

    // 3. "netflix" -> #1639 + topic-streaming-tv; NEVER Boston sports (#9003) or Pro wrestling (#9002)!
    const netflixRes = await (
      await handler(new Request("http://intel.local/xrpc/blue.catbird.intel.listCommunities?q=netflix"))
    ).json() as {
      communities: { communityId: number }[];
      topicFeeds?: { uri: string }[];
    };
    expect(netflixRes.communities[0]?.communityId).toBe(1639);
    expect(netflixRes.communities.map((c) => c.communityId)).not.toContain(9002);
    expect(netflixRes.communities.map((c) => c.communityId)).not.toContain(9003);
    expect(netflixRes.topicFeeds?.[0]?.uri).toBe(
      "at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/topic-streaming-tv",
    );

    // 4. solveBundle with picked scenes + free-text queries puts Topic Lenses at the front of `feeds`
    // and enforces 3/6 lineup sizing + automatic originals_only on balanced pace!
    expect(LIVE_ONBOARDING_DEFAULTS.defaultLineup).toBe(3);
    expect(LIVE_ONBOARDING_DEFAULTS.boostedLineup).toBe(6);

    const solved = await (
      await handler(
        new Request("http://intel.local/xrpc/blue.catbird.onboarding.solveBundle", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            selections: [
              { communityId: 4155, weight: 1 },
              { communityId: 1639, weight: 2 },
            ],
            queries: ["chicken news"],
            controls: { pace: "balanced", originalsOnlyForHeavyReposters: true },
          }),
        }),
      )
    ).json() as {
      follows: {
        did: string;
        role: string;
        estimatedPostsPerWeek: number;
        whyPicked: string;
        hideReposts: boolean;
        recommendOriginalsOnly: boolean;
        deliveryMode: string;
      }[];
      feeds: { uri: string; communityId: number; communityTitle: string }[];
    };

    // 1 default scene (3) + 1 boosted scene (6) = 9 accounts
    expect(solved.follows).toHaveLength(9);
    expect(solved.feeds.slice(0, 3).map((f) => f.uri)).toEqual([
      "at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/topic-chickens-homestead",
      "at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/topic-interior-home",
      "at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/topic-streaming-tv",
    ]);

    // Every high-cadence (>= 42/wk = 6/day), curator, or link-heavy follow gets originals_only on balanced pace
    for (const f of solved.follows) {
      if (
        f.estimatedPostsPerWeek >= 42 ||
        f.role === "scene_curator" ||
        f.whyPicked.toLowerCase().includes("articles and links")
      ) {
        expect(f.recommendOriginalsOnly).toBe(true);
        expect(f.hideReposts).toBe(true);
        expect(f.deliveryMode).toBe("originals_only");
      }
    }

    // 5. On `lively` pace, <45%-repost high-cadence, curator, and link-heavy accounts stay `follow_all`!
    const livelySolved = await (
      await handler(
        new Request("http://intel.local/xrpc/blue.catbird.onboarding.solveBundle", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            selections: [
              { communityId: 4155, weight: 1 },
              { communityId: 1639, weight: 2 },
            ],
            controls: { pace: "lively", originalsOnlyForHeavyReposters: true },
          }),
        }),
      )
    ).json() as {
      follows: {
        role: string;
        estimatedPostsPerWeek: number;
        whyPicked: string;
        hideReposts: boolean;
        recommendOriginalsOnly: boolean;
        deliveryMode: string;
      }[];
    };
    const livelyTarget = livelySolved.follows.filter(
      (f) =>
        f.estimatedPostsPerWeek >= 42 ||
        f.role === "scene_curator" ||
        f.whyPicked.toLowerCase().includes("articles and links"),
    );
    expect(livelyTarget.length).toBeGreaterThan(0);
    for (const f of livelyTarget) {
      expect(f.recommendOriginalsOnly).toBe(false);
      expect(f.hideReposts).toBe(false);
      expect(f.deliveryMode).toBe("follow_all");
    }
  });

  test("shouldRecommendOriginalsOnlyForMember marks >=6/day, curators, and link sharers on balanced pace", () => {
    expect(
      shouldRecommendOriginalsOnlyForMember(
        {
          recommendedMode: "follow_all",
          role: "anchor_creator",
          estimatedPostsPerWeek: 42,
          repostShareBps: 800,
          whyPicked: "Writes architecture threads",
        },
        "balanced",
      ),
    ).toBe(true);
    expect(
      shouldRecommendOriginalsOnlyForMember(
        {
          recommendedMode: "follow_all",
          role: "scene_curator",
          estimatedPostsPerWeek: 12,
          repostShareBps: 1800,
          whyPicked: "Curates neighborhood projects",
        },
        "balanced",
      ),
    ).toBe(true);
    expect(
      shouldRecommendOriginalsOnlyForMember(
        {
          recommendedMode: "follow_all",
          role: "anchor_creator",
          estimatedPostsPerWeek: 14,
          repostShareBps: 500,
          whyPicked: "Shares daily articles and links",
        },
        "balanced",
      ),
    ).toBe(true);
    expect(
      shouldRecommendOriginalsOnlyForMember(
        {
          recommendedMode: "follow_all",
          role: "conversationalist",
          estimatedPostsPerWeek: 14,
          repostShareBps: 900,
          whyPicked: "Talks with other gardeners",
        },
        "balanced",
      ),
    ).toBe(false);
  });

  test.if(existsSync(CANDIDATE_BUNDLE_PATH))(
    "candidate serving bundle rescues lifestyle/TV boutique scenes and resolves mainstream queries cleanly",
    () => {
      const engine = S17CatalogEngine.fromFile(CANDIDATE_BUNDLE_PATH);
      const rescuedIds = [4155, 1469, 2473, 2560, 6068, 1639, 2309, 1711, 1102, 6146, 4607, 5630];
      for (const cid of rescuedIds) {
        expect(engine.hasCommunity(cid)).toBe(true);
      }

      const checkQuery = (q: string, expectedSlug: string, expectedAnyCids: number[], bannedTitleSubstr?: RegExp) => {
        const res = engine.listCommunities({ q, limit: 10, unauthenticated: true });
        expect(res.communities.length).toBeGreaterThan(0);
        expect(res.topicFeeds?.[0]?.uri).toBe(
          `at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/${expectedSlug}`,
        );
        const topIds = res.communities.map((c) => c.communityId);
        expect(expectedAnyCids.some((cid) => topIds.includes(cid))).toBe(true);
        if (bannedTitleSubstr) {
          for (const c of res.communities) {
            expect(bannedTitleSubstr.test(c.title)).toBe(false);
          }
        }
        const solved = engine.solveBundle({ selections: [], queries: [q], unauthenticated: true });
        expect(solved.feeds[0]?.uri).toBe(
          `at://did:plc:xg4h4n7w5mh3m4uoi27me4hh/app.bsky.feed.generator/${expectedSlug}`,
        );
      };

      checkQuery("interior decorators", "topic-interior-home", [4155, 1469]);
      checkQuery("chicken news", "topic-chickens-homestead", [6068], /rooster teeth|wrestling|horror/i);
      checkQuery("netflix", "topic-streaming-tv", [1639, 2309, 1711], /boston sports|wrestling/i);
      checkQuery("stranger things", "topic-streaming-tv", [1639, 2309, 1711]);
      checkQuery("bridgerton", "topic-streaming-tv", [1639]);
      checkQuery("bake off", "topic-cozy-tv", [6146]);
      checkQuery("houseplants", "topic-houseplants-garden", [4607, 2560, 5630]);

      // Verify generated candidate bundle keeps <45%-repost high-cadence/curator accounts at `follow_all`
      // on `lively` pace while recommending `originals_only` on `balanced` pace!
      for (const comm of engine.bundle.communities) {
        for (const m of comm.members) {
          if (m.repostShareBps < 4500) {
            expect(m.recommendedMode).toBe("follow_all");
          } else {
            expect(m.recommendedMode).toBe("originals_only");
          }
        }
      }
      const commWithCuratorOrFast = engine.bundle.communities.find((c) =>
        c.members.some((m) => m.repostShareBps < 4500 && (m.estimatedPostsPerWeek >= 42 || m.role === "scene_curator")),
      )!;
      expect(commWithCuratorOrFast).toBeDefined();
      const targetMember = commWithCuratorOrFast.members.find(
        (m) => m.repostShareBps < 4500 && (m.estimatedPostsPerWeek >= 42 || m.role === "scene_curator"),
      )!;
      const solvedBalanced = engine.solveBundle({
        selections: [{ communityId: commWithCuratorOrFast.communityId, weight: 1 }],
        pinnedDids: [targetMember.did],
        controls: { pace: "balanced", originalsOnlyForHeavyReposters: true },
        unauthenticated: false,
      });
      const solvedLively = engine.solveBundle({
        selections: [{ communityId: commWithCuratorOrFast.communityId, weight: 1 }],
        pinnedDids: [targetMember.did],
        controls: { pace: "lively", originalsOnlyForHeavyReposters: true },
        unauthenticated: false,
      });
      expect(solvedBalanced.follows.find((f) => f.did === targetMember.did)?.deliveryMode).toBe("originals_only");
      expect(solvedLively.follows.find((f) => f.did === targetMember.did)?.deliveryMode).toBe("follow_all");
    },
  );
});
