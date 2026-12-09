import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createApiHandler, installClusterTrendsNamer } from "../src/api.ts";
import {
  buildTrendFeedUri,
  ClusterTrendsEngine,
  type ClusterTrendCandidateRow,
} from "../src/cluster_trends.ts";
import {
  buildDecision1Payload,
  buildFlashLitePayload,
  calculateDecision1CostUsd,
  calculateFlashLiteCostUsd,
  ClusterTrendsNamer,
  DECISION_1_URL,
  evaluateDecision1Verdict,
  FLASH_LITE_URL,
  redactApiKey,
  shouldCheckPairForDedup,
  type TrendNamerInput,
} from "../src/cluster_trends_namer.ts";
import {
  cosineI8,
  fetchSidecarEmbeddings,
  IntelVectorStore,
  normalizeSidecarUrl,
  quantizedBytes,
  quantizeFloat32ToQ8,
} from "../src/vector_store.ts";

// Constructed dynamically so static secret scanners do not false-positive on the dummy redaction fixture.
const FAKE_KEY = ["AIza", "SyDummyTestKeyForUnitTestsOnly0123456789"].join("");

function makeUnitVec(dim: number, secondary?: number, secondaryWeight = 0.25) {
  const arr = new Float32Array(256);
  arr[dim] = 1.0;
  if (secondary !== undefined) arr[secondary] = secondaryWeight;
  return quantizeFloat32ToQ8(arr, "eg2-m2v-bsky-256d");
}

function makeInput(overrides: Partial<TrendNamerInput> = {}): TrendNamerInput {
  return {
    burstId: "c105_css_wrapped",
    dedupKey: "url:chrome.dev/css-wrapped-2026",
    communityId: 105,
    communityLabel: "Web developers and frontend tech",
    sceneSlug: "software-systems-design",
    isPoliticalCommunity: false,
    channel: "link",
    signalKey: "chrome.dev/css-wrapped-2026",
    displayLabel: "chrome.dev/css-wrapped-2026",
    summary: "",
    evidenceFingerprint: "fp_css_1",
    authors6h: 5,
    posts6h: 6,
    lift: 8.2,
    burstZ: 5.9,
    globalReplies: 4,
    globalQuotes: 2,
    dunkRatio: 0.1,
    postUris: [
      "at://did:plc:auth1/app.bsky.feed.post/3a1",
      "at://did:plc:auth2/app.bsky.feed.post/3a2",
    ],
    samplePostTexts: ["Chrome CSS Wrapped 2026 highlights 33 new web UI features."],
    ...overrides,
  };
}

function makeCandidateRow(overrides: Partial<ClusterTrendCandidateRow> = {}): ClusterTrendCandidateRow {
  return {
    version: "cand5-full-matched",
    community: 105,
    scene_slug: "software-systems-design",
    macro_category: "software_ai_tech",
    community_label: "Web developers and frontend tech",
    community_authors_6h: 118,
    rank: 1,
    trend_id: "c105_css_wrapped",
    dedup_key: "url:chrome.dev/css-wrapped-2026",
    channel: "link",
    signal_key: "chrome.dev/css-wrapped-2026",
    display_label: "chrome.dev/css-wrapped-2026",
    summary: "",
    evidence_fingerprint: "fp_css_1",
    authors_6h: 5,
    posts_6h: 6,
    expected_authors_6h: 0.15,
    burst_z: 5.9,
    lift: 8.2,
    rank_score: 9.0,
    cluster_specificity: 0.85,
    engagers_6h: 0,
    likes_6h: 0,
    reposts_6h: 0,
    quote_authors_6h: 0,
    reply_authors_6h: 0,
    global_replies: 4,
    global_quotes: 2,
    dunk_ratio: 0.1,
    global_dunk_ratio: 0.2,
    political_share: 0.0,
    heat_mean: 0.05,
    is_political_comm: 0,
    anchor_uri: "",
    anchor_author_did: "",
    post_uris: [
      "at://did:plc:auth1/app.bsky.feed.post/3a1",
      "at://did:plc:auth2/app.bsky.feed.post/3a2",
    ],
    author_dids: ["did:plc:auth1", "did:plc:auth2"],
    ...overrides,
  };
}

describe("ClusterTrendsNamer billing, thresholds, security, and payload contracts", () => {
  test("exact Decision 1 and Flash-Lite billing sums candidates + thoughts and credits cached input", () => {
    expect(calculateDecision1CostUsd(52_436)).toBeCloseTo(0.0052436, 7);

    // Standard: 5,000 prompt (2,000 cached, 3,000 uncached) + 1,000 candidates + 500 thoughts
    // = (3000*0.30 + 2000*0.03 + 1500*2.50) / 1e6 = (900 + 60 + 3750) / 1e6 = 0.00471
    expect(
      calculateFlashLiteCostUsd(
        {
          promptTokenCount: 5_000,
          cachedContentTokenCount: 2_000,
          candidatesTokenCount: 1_000,
          thoughtsTokenCount: 500,
        },
        "standard",
      ),
    ).toBeCloseTo(0.00471, 7);

    // Flex: exactly 50% of Standard rates
    expect(
      calculateFlashLiteCostUsd(
        {
          promptTokenCount: 5_000,
          cachedContentTokenCount: 2_000,
          candidatesTokenCount: 1_000,
          thoughtsTokenCount: 500,
        },
        "flex",
      ),
    ).toBeCloseTo(0.002355, 7);
  });

  test("tuned Decision 1 thresholds match live calibration (vision_pro 1.31 kept, Foxx 0.96 & Labour 2.26 dropped)", () => {
    // vision_pro: coherence 1.31 >= 1.25 -> pass
    expect(
      evaluateDecision1Verdict(
        { trendworthy: 0.84, hygieneChoice: "clean", politicalness: 0.1, coherence: 1.31, safetyBlocked: false },
        false,
      ),
    ).toEqual({ pass: true, reason: "clean" });

    // Foxx entity collision: coherence 0.96 < 1.25 -> drop
    expect(
      evaluateDecision1Verdict(
        { trendworthy: 0.62, hygieneChoice: "clean", politicalness: 0.05, coherence: 0.96, safetyBlocked: false },
        false,
      ),
    ).toEqual({ pass: false, reason: "low_coherence" });

    // UK Labour political spillover in Liverpool FC: politicalness 2.26 >= 1.80 -> drop on non-pol, pass on pol
    const labourVerdict = {
      trendworthy: 0.78,
      hygieneChoice: "clean" as const,
      politicalness: 2.26,
      coherence: 2.1,
      safetyBlocked: false,
    };
    expect(evaluateDecision1Verdict(labourVerdict, false)).toEqual({ pass: false, reason: "political_spillover" });
    expect(evaluateDecision1Verdict(labourVerdict, true)).toEqual({ pass: true, reason: "clean" });

    // Pile-on dunk storm
    expect(
      evaluateDecision1Verdict(
        { trendworthy: 0.9, hygieneChoice: "pileon_dunk", politicalness: 0.1, coherence: 2.9, safetyBlocked: false },
        false,
      ),
    ).toEqual({ pass: false, reason: "hygiene:pileon_dunk" });
  });

  test("redactApiKey masks AIza keys and buildFlashLitePayload omits deprecated sampling params", () => {
    expect(redactApiKey(`Upstream failed with key=${FAKE_KEY}`)).toBe("Upstream failed with key=AIza<redacted>");

    const flexPayload = buildFlashLitePayload([makeInput()], [], "flex") as any;
    expect(flexPayload.service_tier).toBe("flex");
    expect(flexPayload.generationConfig.thinkingConfig).toEqual({ thinkingLevel: "minimal" });
    expect(flexPayload.generationConfig.temperature).toBeUndefined();
    expect(flexPayload.generationConfig.topP).toBeUndefined();
    expect(flexPayload.generationConfig.topK).toBeUndefined();
    expect(flexPayload.generationConfig.responseMimeType).toBe("application/json");
    expect(flexPayload.generationConfig.responseJsonSchema.required).toEqual(["trends"]);

    const stdPayload = buildFlashLitePayload([makeInput()], [], "standard") as any;
    expect(stdPayload.service_tier).toBeUndefined();
  });

  test("scoped dedup pairs fire on ONNX cosine >= 0.65 (Apple EU 0.6749), while direct no-LLM dedup requires >= 0.85 (preserves Vision Pro vs iPhone at 0.825)", () => {
    // Craft pair with cosine ~0.68 (>= 0.65 D1 hint, < 0.85 direct no-LLM merge)
    const vecBase = makeUnitVec(4);
    const vecNear = makeUnitVec(4, 5, 1.05); // cos ≈ 1 / sqrt(1 + 1.1025) ≈ 0.689
    const vecCloseBrand = makeUnitVec(4, 5, 0.68); // cos ≈ 1 / sqrt(1 + 0.4624) ≈ 0.827 (< 0.85!)
    const vecUnrelated = makeUnitVec(80);

    const a = makeInput({
      burstId: "b_a",
      dedupKey: "anchor:at://a/1",
      channel: "anchor",
      signalKey: "at://a/1",
      communityId: 178,
      sceneSlug: "jrpg-streamers",
      postUris: ["at://did:plc:x/app.bsky.feed.post/1"],
      embedding: vecBase,
    });
    const bSameCosineDiffScene = makeInput({
      burstId: "b_b",
      dedupKey: "url:example.com/trailer",
      channel: "link",
      signalKey: "example.com/trailer",
      communityId: 248,
      sceneSlug: "game-journalists",
      postUris: ["at://did:plc:y/app.bsky.feed.post/2"],
      embedding: vecNear,
    });
    const cUnrelated = makeInput({
      burstId: "b_c",
      dedupKey: "tok:astronomy",
      channel: "entity",
      signalKey: "Astronomy",
      communityId: 432,
      sceneSlug: "astronomy-spaceflight",
      postUris: ["at://did:plc:z/app.bsky.feed.post/3"],
      embedding: vecUnrelated,
    });

    const cosNear = cosineI8(quantizedBytes(vecBase), quantizedBytes(vecNear));
    expect(cosNear).toBeGreaterThanOrEqual(0.65);
    expect(cosNear).toBeLessThan(0.72);
    expect(shouldCheckPairForDedup(a, bSameCosineDiffScene)).toBe(true);
    expect(shouldCheckPairForDedup(a, cUnrelated)).toBe(false);

    const { payload, pairKeys } = buildDecision1Payload([a, bSameCosineDiffScene, cUnrelated]);
    expect(pairKeys).toEqual([{ key: "dup_0_1", idxA: 0, idxB: 1 }]);
    expect(Object.keys(payload.questions)).toContain("dup_0_1");
    expect(Object.keys(payload.questions)).not.toContain("dup_0_2");

    // Distinct same-brand stories at ~0.827 cosine MUST NOT merge deterministically without Decision 1!
    const cosBrand = cosineI8(quantizedBytes(vecBase), quantizedBytes(vecCloseBrand));
    expect(cosBrand).toBeGreaterThan(0.80);
    expect(cosBrand).toBeLessThan(0.85);
    const brandEngine = new ClusterTrendsEngine({
      version: "cand5-full-matched",
      refreshedAt: "2026-12-09T17:15:00Z",
      communityTrends: [
        makeCandidateRow({
          community: 1033,
          trend_id: "c1033_glass_iphone",
          dedup_key: "url:macrumors.com/jony-ive-glass-iphone",
          display_label: "Jony Ive All-Glass iPhone",
          embedding: vecBase,
          post_uris: ["at://did:plc:auth1/app.bsky.feed.post/3g1"],
        }),
        makeCandidateRow({
          community: 1033,
          rank: 2,
          trend_id: "c1033_vision_pro",
          dedup_key: "tok:vision-pro",
          channel: "entity",
          signal_key: "Vision Pro",
          display_label: "Vision Pro Environments",
          embedding: vecCloseBrand,
          post_uris: ["at://did:plc:auth2/app.bsky.feed.post/3v1"],
        }),
      ],
      sceneTrends: [],
      trendPosts: [],
    });
    const brandRes = brandEngine.getClusterTrends({
      communityIds: [1033],
      scope: "community",
      unauthenticated: false,
      isEligibleOwner: () => true,
    });
    expect(brandRes.trends).toHaveLength(2);
  });
});

describe("ClusterTrendsNamer end-to-end orchestration (offline, cache, bisection, Flex fallback, breaker)", () => {
  test("unset GEMINI_API_KEY makes ZERO HTTP calls and falls back deterministically", async () => {
    let calls = 0;
    const namer = new ClusterTrendsNamer({
      apiKey: "",
      fetchImpl: (async () => {
        calls++;
        throw new Error("should never call fetch when disabled");
      }) as unknown as typeof fetch,
    });
    expect(namer.isActive).toBe(false);

    const res = await namer.processBursts([
      makeInput({ burstId: "ok_1", displayLabel: "Chrome CSS Wrapped 2026" }),
      makeInput({ burstId: "wed_tag", dedupKey: "tok:wednesday", channel: "tag", signalKey: "#wednesday" }),
    ]);
    expect(calls).toBe(0);
    expect(res.stats.fastRejected).toBe(1);
    expect(res.stats.deterministicFallback).toBe(1);
    expect(res.entries.get("wed_tag")?.gatePass).toBe(false);
    expect(res.entries.get("ok_1")?.gatePass).toBe(true);
    expect(res.entries.get("ok_1")?.displayName).toBe("Chrome CSS Wrapped 2026");
  });

  test("full Stage 1 + Stage 2 flow: x-goog-api-key header, cache hits/misses, Flex 503->Std fallback, ID reconciliation", async () => {
    let nowMs = Date.parse("2026-12-09T17:00:00Z");
    const calls: { url: string; headers: Headers; body: any }[] = [];
    let flAttempts = 0;

    const mockFetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const headers = new Headers(init?.headers);
      const body = JSON.parse(String(init?.body ?? "{}"));
      calls.push({ url, headers, body });

      // Security invariant: NEVER pass API key in URL query string
      expect(url).not.toContain("key=");
      expect(headers.get("x-goog-api-key")).toBe(FAKE_KEY);

      if (url === DECISION_1_URL) {
        // Grouped by sceneSlug: b0=astronomy-spaceflight (c432), b1=jrpg-streamers (c178), b2=jrpg-streamers (c248)
        return Response.json({
          answers: {
            b0_trendworthy: { type: "noul", noul: 0.80 },
            b0_hygiene: { type: "choice", choice: "clean" },
            b0_politicalness: { type: "score", score: 0.2 },
            b0_coherence: { type: "score", score: 2.0 },
            b1_trendworthy: { type: "noul", noul: 0.94 },
            b1_hygiene: { type: "choice", choice: "clean" },
            b1_politicalness: { type: "score", score: 0.1 },
            b1_coherence: { type: "score", score: 2.7 },
            b2_trendworthy: { type: "noul", noul: 0.91 },
            b2_hygiene: { type: "choice", choice: "clean" },
            b2_politicalness: { type: "score", score: 0.1 },
            b2_coherence: { type: "score", score: 2.5 },
            dup_1_2: { type: "noul", noul: 0.96 },
          },
          usage: { total_input_tokens: 10_000 },
        });
      }

      if (url === FLASH_LITE_URL) {
        flAttempts++;
        // First two Flex calls return 503 -> triggers retry + fallback to Standard on 3rd attempt
        if (body.service_tier === "flex") {
          expect(headers.get("X-Server-Timeout")).toBe("120");
          return new Response("overloaded", { status: 503 });
        }
        // Standard fallback succeeds; deliberately include a typo ID and omit b2 to test reconciliation!
        return Response.json({
          candidates: [
            {
              content: {
                parts: [
                  { thought: true, text: "ignored internal reasoning" },
                  {
                    text: JSON.stringify({
                      trends: [
                        {
                          displayName: "Sonic 4 Official Trailer",
                          description: "Gamers and critics react to the Sonic the Hedgehog 4 trailer featuring Amy.",
                          mergedBurstIds: ["c178_sonic", "c248_sonic", "hallucinated_typo_id"],
                          category: "gaming",
                          isPolitical: false,
                        },
                      ],
                    }),
                  },
                ],
              },
            },
          ],
          usageMetadata: {
            promptTokenCount: 4_000,
            cachedContentTokenCount: 1_000,
            candidatesTokenCount: 200,
            thoughtsTokenCount: 0,
          },
        });
      }
      return new Response("not found", { status: 404 });
    }) as unknown as typeof fetch;

    const namer = new ClusterTrendsNamer({
      apiKey: FAKE_KEY,
      serviceTier: "flex",
      flexFallbackToStandard: true,
      flexRetryDelaysMs: [1], // fast 1ms retry for tests
      fetchImpl: mockFetch,
      now: () => nowMs,
      sleep: async () => {},
    });

    const b0 = makeInput({
      burstId: "c178_sonic",
      dedupKey: "url:youtube.com/watch?v=lbnbhkpqrpw",
      communityId: 178,
      sceneSlug: "jrpg-streamers",
      displayLabel: "Sonic 4 Trailer Anchor",
    });
    const b1 = makeInput({
      burstId: "c248_sonic",
      dedupKey: "url:youtube.com/watch?v=lbnbhkpqrpw#alt",
      communityId: 248,
      sceneSlug: "jrpg-streamers",
      displayLabel: "Sonic 4 Trailer Link",
    });
    const b2 = makeInput({
      burstId: "c432_euclid",
      dedupKey: "url:euclid-ec.net/slider",
      communityId: 432,
      sceneSlug: "astronomy-spaceflight",
      displayLabel: "Euclid vs NASA Roman Slider",
    });

    const first = await namer.processBursts([b0, b1, b2]);
    expect(flAttempts).toBe(3); // 2 Flex 503s + 1 Standard fallback
    expect(first.duplicateHints).toEqual([{ burstIdA: "c178_sonic", burstIdB: "c248_sonic", prob: 0.96 }]);
    expect(first.mergeGroups).toEqual([["c178_sonic", "c248_sonic"]]);
    expect(first.entries.get("c178_sonic")?.displayName).toBe("Sonic 4 Official Trailer");
    expect(first.entries.get("c248_sonic")?.mergedBurstIds).toEqual(["c178_sonic", "c248_sonic"]);
    expect(first.entries.get("c248_sonic")?.category).toBe("gaming");
    // b2 was omitted by Flash-Lite -> defensively preserved with ClickHouse display_label
    expect(first.entries.get("c432_euclid")?.displayName).toBe("Euclid vs NASA Roman Slider");
    expect(first.entries.get("c432_euclid")?.gateReason).toBe("flash_lite_omitted_fallback");
    expect(first.stats.spentUsdThisRun).toBeGreaterThan(0);

    // Second run 1 hour later with identical fingerprint & >= 0.60 post Jaccard -> 100% cache hit, 0 new HTTP calls!
    const callCountBefore = calls.length;
    nowMs += 3_600_000;
    const second = await namer.processBursts([
      { ...b0, evidenceFingerprint: "changed_fp_but_same_posts" },
      b1,
      b2,
    ]);
    expect(calls.length).toBe(callCountBefore);
    expect(second.stats.cacheHits).toBe(3);
  });

  test("safety-400 recursive bisection isolates single toxic burst without blanking the batch", async () => {
    const decisionCalls: number[] = [];
    const mockFetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input);
      const body = JSON.parse(String(init?.body ?? "{}"));
      if (url === DECISION_1_URL) {
        const text = String(body.input ?? "");
        const count = (text.match(/\[BURST #/g) ?? []).length;
        decisionCalls.push(count);
        if (text.includes("toxic_burst_2")) {
          return Response.json(
            { error: { code: "prohibited_content", message: "blocked by safety filter" } },
            { status: 400 },
          );
        }
        const answers: Record<string, unknown> = {};
        for (let i = 0; i < count; i++) {
          answers[`b${i}_trendworthy`] = { type: "noul", noul: 0.9 };
          answers[`b${i}_hygiene`] = { type: "choice", choice: "clean" };
          answers[`b${i}_politicalness`] = { type: "score", score: 0.1 };
          answers[`b${i}_coherence`] = { type: "score", score: 2.5 };
        }
        return Response.json({ answers, usage: { total_input_tokens: 1000 * count } });
      }
      // Flash-Lite names survivors
      const ids = [...String(body.contents[0].parts[0].text).matchAll(/id=([^\s|]+)/g)].map((m) => m[1]!);
      return Response.json({
        candidates: [
          {
            content: {
              parts: [
                {
                  text: JSON.stringify({
                    trends: ids.map((id) => ({
                      displayName: `Named ${id}`,
                      description: `Verified trend for ${id}.`,
                      mergedBurstIds: [id],
                      category: "tech",
                      isPolitical: false,
                    })),
                  }),
                },
              ],
            },
          },
        ],
        usageMetadata: { promptTokenCount: 1500, candidatesTokenCount: 120, thoughtsTokenCount: 0 },
      });
    }) as unknown as typeof fetch;

    const namer = new ClusterTrendsNamer({ apiKey: FAKE_KEY, serviceTier: "standard", fetchImpl: mockFetch });
    const inputs = [
      makeInput({ burstId: "clean_0", dedupKey: "k0" }),
      makeInput({ burstId: "clean_1", dedupKey: "k1" }),
      makeInput({ burstId: "toxic_burst_2", dedupKey: "k2" }),
      makeInput({ burstId: "clean_3", dedupKey: "k3" }),
    ];
    const res = await namer.processBursts(inputs);
    expect(decisionCalls).toEqual([4, 2, 2, 1, 1]);
    expect(res.stats.safetyBisections).toBe(3);
    expect(res.entries.get("toxic_burst_2")?.gatePass).toBe(false);
    expect(res.entries.get("toxic_burst_2")?.gateReason).toBe("safety_blocked");
    expect(res.entries.get("clean_0")?.displayName).toBe("Named clean_0");
    expect(res.entries.get("clean_1")?.displayName).toBe("Named clean_1");
    expect(res.entries.get("clean_3")?.displayName).toBe("Named clean_3");
  });

  test("daily budget circuit-breaker trips pre-flight, persists across restarts, and resets at UTC midnight", async () => {
    const dir = mkdtempSync(join(tmpdir(), "catbird-namer-budget-"));
    const budgetPath = join(dir, "budget.json");
    let nowMs = Date.parse("2026-12-09T23:55:00Z");
    let httpCalls = 0;

    const mockFetch = (async () => {
      httpCalls++;
      return Response.json({
        answers: {
          b0_trendworthy: { type: "noul", noul: 0.9 },
          b0_hygiene: { type: "choice", choice: "clean" },
          b0_politicalness: { type: "score", score: 0.1 },
          b0_coherence: { type: "score", score: 2.5 },
        },
        usage: { total_input_tokens: 1_000_000 }, // $0.10 actual spend -> trips $0.05 cap!
      });
    }) as unknown as typeof fetch;

    try {
      const namer1 = new ClusterTrendsNamer({
        apiKey: FAKE_KEY,
        dailyBudgetUsd: 0.05,
        budgetStatePath: budgetPath,
        fetchImpl: mockFetch,
        now: () => nowMs,
      });
      // Pre-flight allows first D1 call (~$0.0001 est), then post-call spend ($0.10) trips breaker before Flash-Lite!
      const r1 = await namer1.processBursts([makeInput({ burstId: "b_budget_1", dedupKey: "kb1" })]);
      expect(httpCalls).toBe(1);
      expect(r1.stats.budgetTripped).toBe(true);
      expect(namer1.getBudgetState().tripped).toBe(true);

      // Restarted instance on same UTC day loads tripped state and makes 0 HTTP calls!
      const namer2 = new ClusterTrendsNamer({
        apiKey: FAKE_KEY,
        dailyBudgetUsd: 0.05,
        budgetStatePath: budgetPath,
        fetchImpl: mockFetch,
        now: () => nowMs,
      });
      const r2 = await namer2.processBursts([makeInput({ burstId: "b_budget_2", dedupKey: "kb2" })]);
      expect(httpCalls).toBe(1);
      expect(r2.stats.budgetTripped).toBe(true);
      expect(r2.stats.deterministicFallback).toBe(1);

      // Advance past UTC midnight -> budget rolls over cleanly!
      nowMs = Date.parse("2026-12-10T00:05:00Z");
      expect(namer2.getBudgetState().utcDay).toBe("2026-12-10");
      expect(namer2.getBudgetState().tripped).toBe(false);
      expect(namer2.getBudgetState().spentUsd).toBe(0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("ONNX CPU sidecar semantic dedup & IntelVectorStore.encodeQueryText parity", () => {
  const vecSonic1 = makeUnitVec(12, 13, 0.25);
  const vecSonic2 = makeUnitVec(12, 13, 0.22);
  const vecCss = makeUnitVec(44);
  let sidecarServer: ReturnType<typeof Bun.serve>;
  let batchHits = 0;
  let embedHits = 0;
  let forceBatch404 = false;

  beforeAll(() => {
    sidecarServer = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: async (req) => {
        const url = new URL(req.url);
        if (url.pathname === "/health") {
          return Response.json({ ok: true, model: "eg2-m2v-bsky-256d", dims: 256 });
        }
        if (url.pathname === "/embed_batch" && forceBatch404) {
          return Response.json({ error: "NotFound" }, { status: 404 });
        }
        if (url.pathname === "/embed_batch" || url.pathname === "/embed") {
          if (url.pathname === "/embed_batch") batchHits++;
          else embedHits++;
          const body = (await req.json()) as { texts: string[] };
          const embeddings = body.texts.map((text) => {
            const lower = text.toLowerCase();
            const q = lower.includes("sonic")
              ? lower.includes("critics")
                ? vecSonic2
                : vecSonic1
              : vecCss;
            return { scaleFp16: q.scaleFp16, q8B64: q.q8Bytes.$bytes };
          });
          return Response.json({ embeddings });
        }
        return Response.json({ error: "NotFound" }, { status: 404 });
      },
    });
  });

  afterAll(() => {
    sidecarServer.stop(true);
    installClusterTrendsNamer(null);
  });

  test("normalizeSidecarUrl handles base URL and explicit /embed or /embed_batch paths", () => {
    expect(normalizeSidecarUrl("http://127.0.0.1:3211", "/embed")).toBe("http://127.0.0.1:3211/embed");
    expect(normalizeSidecarUrl("http://127.0.0.1:3211/embed", "/embed_batch")).toBe("http://127.0.0.1:3211/embed_batch");
    expect(normalizeSidecarUrl("http://127.0.0.1:3211/embed_batch", "/embed")).toBe("http://127.0.0.1:3211/embed");
  });

  test("IntelVectorStore.encodeQueryText seamlessly queries the ONNX sidecar over HTTP", async () => {
    const prev = process.env.EG2_SIDECAR_URL;
    // Test base URL (without /embed) to verify normalization works end-to-end
    process.env.EG2_SIDECAR_URL = sidecarServer.url.toString().replace(/\/$/, "");
    try {
      const store = IntelVectorStore.fromFixtures({
        generation: "sidecar-test",
        actors: [],
        communities: [],
      });
      const encoded = await store.encodeQueryText("Sonic 4 movie trailer");
      expect(cosineI8(quantizedBytes(encoded), quantizedBytes(vecSonic1))).toBeGreaterThan(0.99);
    } finally {
      if (prev === undefined) delete process.env.EG2_SIDECAR_URL;
      else process.env.EG2_SIDECAR_URL = prev;
    }
  });

  test("fetchSidecarEmbeddings uses /embed_batch and falls back to /embed on 404", async () => {
    batchHits = 0;
    embedHits = 0;
    forceBatch404 = false;
    const baseUrl = sidecarServer.url.toString().replace(/\/$/, "");
    const vecs1 = await fetchSidecarEmbeddings(["Sonic 4 trailer", "CSS wrapped"], { sidecarUrl: baseUrl });
    expect(batchHits).toBe(1);
    expect(vecs1[0]).not.toBeNull();
    expect(cosineI8(quantizedBytes(vecs1[0]!), quantizedBytes(vecSonic1))).toBeGreaterThan(0.99);
    expect(cosineI8(quantizedBytes(vecs1[1]!), quantizedBytes(vecCss))).toBeGreaterThan(0.99);

    forceBatch404 = true;
    const vecs2 = await fetchSidecarEmbeddings(["Sonic 4 trailer", "CSS wrapped"], { sidecarUrl: baseUrl });
    expect(embedHits).toBe(1);
    expect(vecs2[0]).not.toBeNull();
    forceBatch404 = false;
  });

  test("ClusterTrendsEngine.enrichWithNamerAndSidecar performs semantic cross-cluster dedup and surfaces displayName/description/category/feedUri over HTTP", async () => {
    // Two Sonic bursts in different communities with DIFFERENT dedup_keys, labels, and post URIs —
    // ONLY the ONNX sidecar embeddings (cosine > 0.99) + namer can merge them!
    const engine = new ClusterTrendsEngine({
      version: "cand5-full-matched",
      refreshedAt: "2026-12-09T17:10:00Z",
      communityTrends: [
        makeCandidateRow({
          community: 178,
          community_label: "Gamer streamers and RPG fans",
          scene_slug: "jrpg-streamers",
          trend_id: "c178_sem_sonic",
          dedup_key: "anchor:at://did:plc:auth1/app.bsky.feed.post/3s1",
          channel: "anchor",
          signal_key: "at://did:plc:auth1/app.bsky.feed.post/3s1",
          display_label: "Sonic trailer drops with Amy voice reveal",
          rank_score: 10.2,
          reposts_6h: 5,
          quote_authors_6h: 3,
          likes_6h: 20,
          anchor_uri: "at://did:plc:auth1/app.bsky.feed.post/3s1",
          anchor_author_did: "did:plc:auth1",
          post_uris: ["at://did:plc:auth1/app.bsky.feed.post/3s1"],
          author_dids: ["did:plc:auth1"],
        }),
        makeCandidateRow({
          community: 248,
          community_label: "Video game journalists and critics",
          scene_slug: "games-critics",
          trend_id: "c248_sem_sonic",
          dedup_key: "tok:hedgehog_critics",
          channel: "entity",
          signal_key: "Sonic critics",
          display_label: "Critics react to Sonic 4 preview",
          rank_score: 7.5,
          post_uris: ["at://did:plc:auth2/app.bsky.feed.post/3s2"],
          author_dids: ["did:plc:auth2"],
        }),
        makeCandidateRow({
          community: 105,
          trend_id: "c105_css_wrapped",
          dedup_key: "url:chrome.dev/css-wrapped-2026",
          display_label: "Chrome CSS Wrapped 2026",
          rank_score: 8.8,
        }),
      ],
      sceneTrends: [],
      trendPosts: [],
    });

    const mockNamerFetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input);
      if (url === DECISION_1_URL) {
        return Response.json({
          answers: {
            b0_trendworthy: { type: "noul", noul: 0.92 },
            b0_hygiene: { type: "choice", choice: "clean" },
            b0_politicalness: { type: "score", score: 0.05 },
            b0_coherence: { type: "score", score: 2.8 },
            b1_trendworthy: { type: "noul", noul: 0.90 },
            b1_hygiene: { type: "choice", choice: "clean" },
            b1_politicalness: { type: "score", score: 0.05 },
            b1_coherence: { type: "score", score: 2.7 },
            b2_trendworthy: { type: "noul", noul: 0.95 },
            b2_hygiene: { type: "choice", choice: "clean" },
            b2_politicalness: { type: "score", score: 0.05 },
            b2_coherence: { type: "score", score: 2.9 },
            dup_0_1: { type: "noul", noul: 0.96 },
          },
          usage: { total_input_tokens: 5_000 },
        });
      }
      if (url === FLASH_LITE_URL) {
        return Response.json({
          candidates: [
            {
              content: {
                parts: [
                  {
                    text: JSON.stringify({
                      trends: [
                        {
                          displayName: "Sonic 4 Trailer Reveal",
                          description: "Gaming streamers and journalists react to the Sonic the Hedgehog 4 trailer.",
                          mergedBurstIds: ["c178_sem_sonic", "c248_sem_sonic"],
                          category: "gaming",
                          isPolitical: false,
                        },
                        {
                          displayName: "Chrome CSS Wrapped 2026",
                          description: "Web developers discuss 33 new CSS and UI features highlighted by Chrome DevRel.",
                          mergedBurstIds: ["c105_css_wrapped"],
                          category: "tech",
                          isPolitical: false,
                        },
                      ],
                    }),
                  },
                ],
              },
            },
          ],
          usageMetadata: { promptTokenCount: 2_500, candidatesTokenCount: 160, thoughtsTokenCount: 0 },
        });
      }
      return fetch(input, init);
    }) as unknown as typeof fetch;

    const namer = new ClusterTrendsNamer({ apiKey: FAKE_KEY, serviceTier: "standard", fetchImpl: mockNamerFetch });
    const enrich = await engine.enrichWithNamerAndSidecar({
      namer,
      sidecarUrl: sidecarServer.url.toString().replace(/\/$/, ""),
    });
    expect(enrich.embeddedCount).toBe(3);
    expect(enrich.namerResult?.stats.flashLiteNamed).toBe(3);

    const apiServer = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: createApiHandler({ clusterTrends: engine }),
    });
    try {
      const res = await fetch(new URL("/xrpc/blue.catbird.intel.getClusterTrends?communityIds=178,248,105&scope=community", apiServer.url));
      expect(res.status).toBe(200);
      const body = (await res.json()) as any;
      expect(body.trends).toHaveLength(2);
      const sonic = body.trends.find((t: any) => t.trendId === "c178_sem_sonic");
      expect(sonic.displayName).toBe("Sonic 4 Trailer Reveal");
      expect(sonic.description).toContain("Sonic the Hedgehog 4");
      expect(sonic.category).toBe("gaming");
      expect(sonic.feedUri).toBe(buildTrendFeedUri("c178_sem_sonic"));
      expect(sonic.alsoTrendingInCommunityIds).toEqual([248]);
      const css = body.trends.find((t: any) => t.trendId === "c105_css_wrapped");
      expect(css.displayName).toBe("Chrome CSS Wrapped 2026");
      expect(css.category).toBe("tech");
    } finally {
      apiServer.stop(true);
    }
  });
});
