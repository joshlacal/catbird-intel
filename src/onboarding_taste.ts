/**
 * A viewer's taste in follow-space: a recency-resistant, quality-weighted unit-length centroid of
 * the accounts they follow, and how close a candidate account sits to it.
 *
 * Why recency & quality weighting matter:
 * `app.bsky.graph.getFollows` pages newest-first, so page 1 is the viewer's 100 most recent follows
 * (often an impulse wave, starter pack, or prior onboarding batch). When a viewer has > 80 follows
 * across pages, we prefer older kept follows beyond the newest 40 and filter/downweight low-quality,
 * spam, bot, or gated accounts so a recent burst of low-quality follows never steers recommendations
 * toward more low-quality accounts.
 */
import type {
  FollowSpaceVectors,
  LiveAccountSignals,
  LiveOnboardingConfig,
} from "./onboarding_live_types.ts";
import { clamp, signedByte } from "./onboarding_math.ts";

const VECTOR_DIMS = 256;

function followQualityWeight(
  did: string,
  vectors: FollowSpaceVectors,
  liveSignals?: LiveAccountSignals | null,
): number {
  const liveMult = liveSignals?.accountMultiplier(did) ?? null;
  if (liveMult !== null && liveMult <= 0) return 0;

  let weight = liveMult !== null ? clamp(liveMult, 0.25, 1.25) : 1.0;
  const sig = vectors.signalForDid?.(did) ?? null;
  if (sig) {
    if (sig.eligible === false || sig.hiddenFromRecommendations === true) return 0;
    if ((sig.spamPermille ?? 0) >= 450 || (sig.botPermille ?? 0) >= 500 || (sig.rageBaitPermille ?? 0) >= 600) {
      return 0;
    }
    if (sig.qualityScoreBps !== undefined) {
      if (sig.qualityScoreBps < 2500) return 0;
      weight *= clamp(sig.qualityScoreBps / 7000, 0.35, 1.25);
    }
    if (sig.spamPermille !== undefined && sig.spamPermille > 0) {
      weight *= 1 - 0.5 * clamp(sig.spamPermille / 450, 0, 1);
    }
  }
  return weight;
}

/** Unit-length quality- and recency-weighted mean of the follow-space vectors of the given accounts. */
export function tasteCentroid(
  vectors: FollowSpaceVectors | null,
  config: LiveOnboardingConfig,
  follows: Iterable<string>,
  liveSignals?: LiveAccountSignals | null,
): Float32Array | null {
  if (!vectors) return null;
  const uniqueDids: string[] = [];
  const seen = new Set<string>();
  for (const did of follows) {
    if (seen.has(did)) continue;
    seen.add(did);
    uniqueDids.push(did);
    if (uniqueDids.length >= config.maxTasteFollows) break;
  }
  if (uniqueDids.length === 0) return null;

  interface ValidFollow {
    index: number;
    raw: Uint8Array;
    invNorm: number;
    qualityWeight: number;
  }

  const valid: ValidFollow[] = [];
  for (let idx = 0; idx < uniqueDids.length; idx++) {
    const did = uniqueDids[idx]!;
    const qualityWeight = followQualityWeight(did, vectors, liveSignals);
    if (qualityWeight <= 0) continue;
    const raw = vectors.rawVectorForDid(did, "t1");
    if (!raw) continue;
    let normSq = 0;
    for (let i = 0; i < VECTOR_DIMS; i++) {
      const v = signedByte(raw[i]!);
      normSq += v * v;
    }
    if (normSq === 0) continue;
    valid.push({ index: idx, raw, invNorm: 1 / Math.sqrt(normSq), qualityWeight });
  }

  if (valid.length < config.minFollowsForTaste) return null;

  const skipRecent =
    uniqueDids.length > config.recentFollowSkipThreshold &&
    valid.filter((f) => f.index >= config.recentFollowSkipCount).length >= config.minFollowsForTaste;

  const sum = new Float32Array(VECTOR_DIMS);
  let used = 0;
  for (const item of valid) {
    let recencyWeight = 1.0;
    if (skipRecent) {
      if (item.index < config.recentFollowSkipCount) {
        continue; // Drop newest 40 impulse/onboarding follows when older kept follows are available
      }
      if (uniqueDids.length > config.recentFollowSkipCount * 3 && item.index < config.recentFollowSkipCount * 2) {
        recencyWeight = 0.35;
      }
    }
    const w = item.qualityWeight * recencyWeight;
    if (w <= 0) continue;
    for (let i = 0; i < VECTOR_DIMS; i++) {
      sum[i] = sum[i]! + signedByte(item.raw[i]!) * item.invNorm * w;
    }
    used += 1;
  }

  if (used < config.minFollowsForTaste) return null;
  let normSq = 0;
  for (let i = 0; i < VECTOR_DIMS; i++) normSq += sum[i]! * sum[i]!;
  if (normSq === 0) return null;
  const inv = 1 / Math.sqrt(normSq);
  for (let i = 0; i < VECTOR_DIMS; i++) sum[i] = sum[i]! * inv;
  return sum;
}

export function affinity(
  vectors: FollowSpaceVectors | null,
  did: string,
  centroid: Float32Array,
): number | null {
  const raw = vectors?.rawVectorForDid(did, "t1");
  if (!raw) return null;
  let dot = 0;
  let normSq = 0;
  for (let i = 0; i < VECTOR_DIMS; i++) {
    const v = signedByte(raw[i]!);
    dot += v * centroid[i]!;
    normSq += v * v;
  }
  return normSq === 0 ? null : dot / Math.sqrt(normSq);
}
