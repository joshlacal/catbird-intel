/**
 * Canonical Topic Lens registry for Catbird onboarding & community discovery.
 *
 * Keeps `catbird-intel` 100% aligned with `feed-proto` (`feed.catbird.blue` on
 * `did:plc:xg4h4n7w5mh3m4uoi27me4hh`) and Catbird iOS (`CatbirdIntelligenceService`).
 * Topic Lenses match public posts by topic in ClickHouse without requiring bulk account follows,
 * while enriching scene search keywords
 * and protecting against polysemy collisions ("Rooster Teeth", "chicken nuggets", sports "Ducks").
 */

export const TOPIC_LENS_PUBLISHER_DID = "did:plc:xg4h4n7w5mh3m4uoi27me4hh";

export type TopicLensSlug =
  | "topic-interior-home"
  | "topic-houseplants-garden"
  | "topic-chickens-homestead"
  | "topic-streaming-tv"
  | "topic-cozy-tv"
  | "topic-crafts-makers"
  | "topic-home-cooking";

export interface TopicLensSpec {
  readonly slug: TopicLensSlug;
  readonly uri: string;
  readonly title: string;
  readonly description: string;
  readonly macroCategory: string;
  /** Query patterns indicating viewer intent for this Topic Lens. */
  readonly queryPatterns: readonly RegExp[];
  /** Disqualifying query patterns (polysemy guards). */
  readonly queryExcludePatterns: readonly RegExp[];
  /** Patterns matching catalog community title / description / list tags. */
  readonly communityPatterns: readonly RegExp[];
  /** Disqualifying community patterns or macro-categories. */
  readonly communityExcludePatterns: readonly RegExp[];
  readonly excludedMacroCategories: readonly string[];
  /** Search keywords added to matching communities in S17CatalogEngine. */
  readonly searchKeywords: readonly string[];
}

export interface TopicFeedRecommendation {
  uri: string;
  communityId: number;
  communityTitle: string;
}

export interface CommunityLikeForTopics {
  communityId: number;
  title: string;
  description: string;
  sceneSlug: string;
  sceneTitle: string;
  macroCategory: string;
  curatedListTags: readonly string[];
  searchTerms?: readonly string[];
}

function lensUri(slug: TopicLensSlug): string {
  return `at://${TOPIC_LENS_PUBLISHER_DID}/app.bsky.feed.generator/${slug}`;
}

export const CANONICAL_TOPIC_LENSES: readonly TopicLensSpec[] = [
  {
    slug: "topic-interior-home",
    uri: lensUri("topic-interior-home"),
    title: "Interior Design & Home Decor",
    description: "Interior design, home decor, room makeovers, renovations, mid-century styling, and architecture.",
    macroCategory: "cities_craft_food",
    queryPatterns: [
      /\binteriors?\b/i,
      /\bdecor(?:at(?:or|ors|ing|ion|ions))?\b/i,
      /\bhome\s+(?:design|styling|makeovers?|renovations?|remodel\w*)\b/i,
      /\broom\s+makeovers?\b/i,
      /\bmid[- ]century\b/i,
      /\barchitect(?:s|ure|ural)?\b/i,
      /\bold\s+houses?\b/i,
      /\bfurniture\s+(?:design|makers?)\b/i,
    ],
    queryExcludePatterns: [
      /\b(?:software|cloud|aws|serverless|systems?|cpu|gpu|network|enterprise|data|security)\s+architect\w*/i,
    ],
    communityPatterns: [
      /\binterior\s+design\w*/i,
      /\bhome\s+renovat\w*/i,
      /\bfurniture\s+makers?\b/i,
      /\bold\s+house\s+community\b/i,
      /\barchitecture\s+and\s+(?:architecture|built\s+environment|design)\b/i,
      /\barchitects?\b/i,
      /\barchitectural\s+(?:historians?|photographers?)\b/i,
      /\bbuilt\s+environment\b/i,
      /\bhome\s+decor\b|\bdecorators?\b|\bdecorating\b/i,
      /\bdiy\s+home\b|\bhome\s+projects\b/i,
      /\bhomemaking\b/i,
    ],
    communityExcludePatterns: [
      /\b(?:software|cloud|aws|serverless|agile|systems?\s+programming|compilers?|kubernetes|devops)\b/i,
    ],
    excludedMacroCategories: ["software_ai_tech", "games_interactive", "sports_motorsport"],
    searchKeywords: [
      "interior",
      "interiors",
      "interior design",
      "interior decorator",
      "interior decorators",
      "decorator",
      "decorators",
      "decor",
      "home decor",
      "room makeover",
      "renovation",
      "renovations",
      "mid-century",
      "home styling",
      "architecture",
    ],
  },
  {
    slug: "topic-houseplants-garden",
    uri: lensUri("topic-houseplants-garden"),
    title: "Houseplants, Flowers & Gardening",
    description: "Houseplants, orchids, succulents, dahlias, native plants, and flower or kitchen gardening.",
    macroCategory: "science_nature",
    queryPatterns: [
      /\bhouse\s*plants?\b/i,
      /\bindoor\s+plants?\b/i,
      /\borchids?\b/i,
      /\bsucculents?\b/i,
      /\bcacti\b|\bcactus\b/i,
      /\bdahlias?\b/i,
      /\bflower\s+(?:farm\w*|garden\w*|grow\w*)\b/i,
      /\bnative\s+plants?\b/i,
      /\bpollinator\s+gardens?\b/i,
      /\bgarden(?:s|er|ers|ing)\b/i,
      /\bkitchen\s+gardens?\b/i,
      /\bhorticultur\w*/i,
    ],
    queryExcludePatterns: [
      /\bmadison\s+square\s+garden\b/i,
      /\bolive\s+garden\b/i,
      /\bsoundgarden\b/i,
    ],
    communityPatterns: [
      /\bhouseplants?\b/i,
      /\borchids?\b/i,
      /\bsucculents?\b/i,
      /\bflower\s+farmers?\b/i,
      /\bdahlia\s+growers?\b/i,
      /\bnative\s+plants?\b/i,
      /\bpollinator\s+gardens?\b/i,
      /\bgardeners?\b/i,
      /\bgardening\b/i,
      /\bhorticultur\w*/i,
    ],
    communityExcludePatterns: [
      /\bfarming\s+sims?\b|\blife-sim\s+games?\b|\bstardew\b/i,
    ],
    excludedMacroCategories: ["games_interactive", "software_ai_tech", "sports_motorsport"],
    searchKeywords: [
      "houseplants",
      "houseplant",
      "indoor plants",
      "orchids",
      "succulents",
      "dahlias",
      "flowers",
      "flower farming",
      "gardening",
      "gardeners",
      "garden",
      "native plants",
      "kitchen garden",
      "horticulture",
    ],
  },
  {
    slug: "topic-chickens-homestead",
    uri: lensUri("topic-chickens-homestead"),
    title: "Backyard Chickens & Homesteading",
    description: "Backyard chickens, laying hens, coops, poultry & flock care, waterfowl, beekeeping, hobby farms, and homesteading.",
    macroCategory: "science_nature",
    queryPatterns: [
      /\bchickens?\b/i,
      /\bbackyard\s+(?:chickens?|hens?|flocks?|poultry)\b/i,
      /\blaying\s+hens?\b/i,
      /\bchicken\s+(?:coop\w*|news|keeping|keepers?|care|flocks?)\b/i,
      /\bpoultry\b/i,
      /\bhomestead(?:s|er|ers|ing)?\b/i,
      /\bhobby\s+farms?\b|\bsmall\s+farms?\b|\bsmallhold\w*/i,
      /\bbeekeep(?:er|ers|ing)\b|\bapiar(?:y|ies)\b/i,
      /\bwaterfowl\b/i,
    ],
    queryExcludePatterns: [
      /\brooster\s+teeth\b/i,
      /\bchicken\s+(?:nuggets?|sandwich\w*|wings?|tenders?|parm\w*|tikka|soup|salad|broth|curry|fried|dinner|recipes?)\b/i,
      /\b(?:fried|rotisserie|jerk|butter|popcorn|buffalo|general\s+tso'?s?)\s+chicken\b/i,
      /\b(?:anaheim|oregon|mighty)\s+ducks\b/i,
      /\brobot\s+chicken\b/i,
    ],
    communityPatterns: [
      /\bbeekeepers?\b|\bbeekeeping\b/i,
      /\bhome\s+growers?\b/i,
      /\bbackyard\s+chickens?\b|\bpoultry\b|\bhomestead\w*/i,
      /\bsustainable\s+food\s+systems?\s*&\s*farming\b/i,
      /\bsmall\s+farmers?\b/i,
      /\bsmall\s+farms?\b/i,
    ],
    communityExcludePatterns: [
      /\brooster\s+teeth\b/i,
      /\bhorror\b|\blast\s+drive-in\b|\bwrestling\b|\bcomics?\b|\bgaming\b|\besports?\b/i,
    ],
    excludedMacroCategories: [
      "games_interactive",
      "software_ai_tech",
      "sports_motorsport",
      "film_tv_anime",
      "books_writing_comics",
      "music_audio",
    ],
    searchKeywords: [
      "chicken",
      "chickens",
      "chicken news",
      "backyard chickens",
      "laying hens",
      "hens",
      "coop",
      "poultry",
      "flock",
      "homestead",
      "homesteading",
      "hobby farm",
      "beekeeping",
      "beekeepers",
      "waterfowl",
    ],
  },
  {
    slug: "topic-streaming-tv",
    uri: lensUri("topic-streaming-tv"),
    title: "Netflix & Streaming TV",
    description: "Netflix, Stranger Things, Bridgerton, The Diplomat, Severance, Squid Game, Love Is Blind, Wednesday, and streaming series.",
    macroCategory: "film_tv_anime",
    queryPatterns: [
      /\bnetflix\b/i,
      /\bstranger\s+things\b/i,
      /\bbridgerton\b|\bpolin\b/i,
      /\bthe\s+diplomat\b/i,
      /\bseverance\b/i,
      /\bnobody\s+wants\s+this\b/i,
      /\bsquid\s+game\b/i,
      /\blove\s+is\s+blind\b/i,
      /\boutlander\b/i,
      /\bwednesday\s+(?:addams|netflix|series|show)\b|^wednesday$/i,
      /\bthe\s+rookie\b/i,
      /\bstreaming\s+(?:tv|shows?|series)\b|\bprestige\s+tv\b/i,
    ],
    queryExcludePatterns: [],
    communityPatterns: [
      /\bbridgerton\b|\bpolin\b/i,
      /\bseverance\b/i,
      /\bstranger\s+things\b/i,
      /\bthe\s+rookie\b/i,
      /\bnetflix\b/i,
      /\btv\s+fandom\b/i,
      /\bcult\s+sci-fi\s+tv\b/i,
    ],
    communityExcludePatterns: [
      /\bwrestling\b|\bsports?\b|\byankees\b|\bboston\s+sports\b|\bnba\b|\bnfl\b|\bmlb\b/i,
      /\bfrench\s+web\s+culture\s+and\s+brands\b/i,
    ],
    excludedMacroCategories: ["sports_motorsport", "software_ai_tech", "news_civics_history"],
    searchKeywords: [
      "netflix",
      "streaming",
      "streaming tv",
      "stranger things",
      "bridgerton",
      "severance",
      "the diplomat",
      "squid game",
      "love is blind",
      "outlander",
      "wednesday",
      "tv shows",
      "prestige tv",
    ],
  },
  {
    slug: "topic-cozy-tv",
    uri: lensUri("topic-cozy-tv"),
    title: "Cozy TV, Bake Off & Reality",
    description: "Great British Bake Off, comfort British & mystery TV, Strictly, The Traitors, Survivor, Bravo, and reality TV.",
    macroCategory: "film_tv_anime",
    queryPatterns: [
      /\bbake\s*off\b|\bgbbo\b|\bgreat\s+british\s+bak\w*/i,
      /\bcozy\s+tv\b|\bcomfort\s+tv\b|\bbritish\s+(?:tv|myster\w*)\b/i,
      /\bthe\s+traitors\b|\bstrictly\s+come\s+dancing\b|\btaskmaster\b/i,
      /\bsurvivor\b|\bbig\s+brother\b/i,
      /\bbravo\b|\breal\s+housewives\b|\bvanderpump\b/i,
      /\breality\s+tv\b|\breality\s+shows?\b/i,
    ],
    queryExcludePatterns: [
      /\bholocaust\s+survivors?\b|\bcancer\s+survivors?\b|\btrauma\s+survivors?\b|\bvampire\s+survivors\b/i,
    ],
    communityPatterns: [
      /\buk\s+reality\s+tv\b|\bstrictly\s+come\s+dancing\b|\bthe\s+traitors\b/i,
      /\bsurvivor\b.*\breality\b|\bbig\s+brother\b/i,
      /\bbravo\b|\breality\s+tv\b|\breal\s+housewives\b/i,
      /\bdoctor\s+who\b.*\bcomedy\b|\btaskmaster\b/i,
      /\bhallmark\b|\bholiday\s+movies?\b|\bchristmas\s+movies?\b/i,
      /\bcozy\s+myster\w*|\bbritish\s+tv\b|\bperiod\s+dramas?\b/i,
      /\bsoap\s+operas?\b|\bdaytime\s+tv\b/i,
    ],
    communityExcludePatterns: [
      /\bvampire\s+survivors\b|\bsurvival\s+games?\b/i,
    ],
    excludedMacroCategories: ["games_interactive", "software_ai_tech", "sports_motorsport", "news_civics_history"],
    searchKeywords: [
      "bake off",
      "gbbo",
      "great british bake off",
      "cozy tv",
      "comfort tv",
      "british tv",
      "mystery tv",
      "traitors",
      "strictly",
      "survivor",
      "bravo",
      "reality tv",
    ],
  },
  {
    slug: "topic-crafts-makers",
    uri: lensUri("topic-crafts-makers"),
    title: "Fiber Arts, Sewing & Makers",
    description: "Quilting, knitting, crochet, home sewing, dressmaking, embroidery, pottery, ceramics, and woodworking.",
    macroCategory: "cities_craft_food",
    queryPatterns: [
      /\bquilting\b|\bquilters?\b/i,
      /\bknitting\b|\bknitters?\b|\bknitwear\b/i,
      /\bcrochet\w*\b|\bamigurumi\b/i,
      /\bsewing\b|\bsewists?\b|\bdressmaking\b/i,
      /\bfiber\s+(?:arts?|crafts?)\b|\byarn\b|\bembroidery\b|\bcross[- ]stitch\b|\bneedlepoint\b/i,
      /\bpottery\b|\bpotters?\b|\bceramics?\b|\bceramicists?\b/i,
      /\bwoodwork\w*\b|\bwoodturn\w*\b/i,
    ],
    queryExcludePatterns: [
      /\byarn\s+(?:lock|workspace|package|install|berry)\b/i,
    ],
    communityPatterns: [
      /\bhome\s+sewing\b|\bdressmaking\b|\bsewists?\b/i,
      /\bquilters?\b|\bquilting\b/i,
      /\bknitting\b|\bknitters?\b|\bfiber\s+art\w*|\bfiber\s+craft\w*/i,
      /\bcrochet\w*\b|\bamigurumi\b/i,
      /\bpotters?\b|\bceramic\s+artists?\b|\bceramics\b/i,
      /\bwoodworkers?\b|\bwoodworking\b/i,
      /\bhandmade\s+plush\s+makers?\b/i,
    ],
    communityExcludePatterns: [
      /\bjavascript\b|\bnode\.?js\b|\bpackage\s+manager\b/i,
    ],
    excludedMacroCategories: ["software_ai_tech", "sports_motorsport", "news_civics_history"],
    searchKeywords: [
      "sewing",
      "home sewing",
      "dressmaking",
      "sewist",
      "quilting",
      "knitting",
      "crochet",
      "fiber arts",
      "embroidery",
      "pottery",
      "ceramics",
      "woodworking",
      "crafts",
      "makers",
    ],
  },
  {
    slug: "topic-home-cooking",
    uri: lensUri("topic-home-cooking"),
    title: "Home Cooking & Baking",
    description: "Sourdough, home cooking, everyday recipes, baking, pastry, and cookbooks.",
    macroCategory: "cities_craft_food",
    queryPatterns: [
      /\bhome\s+cooking\b|\bcooking\b|\bcookbooks?\b/i,
      /\bsourdough\b|\bbread\s+baking\b/i,
      /\bbaking\b|\bpastr(?:y|ies)\b|\brecipes?\b/i,
      /\bbake\s*off\b|\bgbbo\b/i,
      /\b(?:chicken|dinner|weeknight|pasta|soup)\s+recipes?\b/i,
    ],
    queryExcludePatterns: [
      /\bcooking\s+mama\b/i,
    ],
    communityPatterns: [
      /\bhome\s+cooking\b|\bsourdough\b/i,
      /\bfood,\s*cooking\s+and\s+recipes\b/i,
      /\bfood\s+writers?\s+and\s+critics?\b/i,
      /\brecipe\s+bloggers?\b|\bcookbook\s+authors?\b/i,
      /\bhome\s+(?:bakers?|cooks?)\b|\bfamily\s+recipes\b/i,
    ],
    communityExcludePatterns: [],
    excludedMacroCategories: ["software_ai_tech", "games_interactive", "sports_motorsport"],
    searchKeywords: [
      "home cooking",
      "cooking",
      "sourdough",
      "baking",
      "bake off",
      "gbbo",
      "recipes",
      "cookbooks",
      "pastry",
      "kitchen",
    ],
  },
];

export const TOPIC_LENS_BY_SLUG: ReadonlyMap<TopicLensSlug, TopicLensSpec> = new Map(
  CANONICAL_TOPIC_LENSES.map((lens) => [lens.slug, lens]),
);

export const TOPIC_LENS_BY_URI: ReadonlyMap<string, TopicLensSpec> = new Map(
  CANONICAL_TOPIC_LENSES.map((lens) => [lens.uri, lens]),
);

/** Match free-text query `q` to zero or more canonical Topic Lenses, respecting polysemy exclusions. */
export function matchTopicLensesForQuery(query: string | null | undefined): TopicLensSpec[] {
  const q = (query ?? "").trim();
  if (q.length < 2) return [];
  const out: TopicLensSpec[] = [];
  for (const lens of CANONICAL_TOPIC_LENSES) {
    if (lens.queryExcludePatterns.some((re) => re.test(q))) continue;
    if (lens.queryPatterns.some((re) => re.test(q))) {
      out.push(lens);
    }
  }
  return out;
}

/** Match a catalog community to zero or more canonical Topic Lenses. */
export function matchTopicLensesForCommunity(comm: CommunityLikeForTopics): TopicLensSpec[] {
  const blob = `${comm.title} :: ${comm.description} :: ${comm.sceneTitle} :: ${comm.curatedListTags.join(" ")}`;
  const out: TopicLensSpec[] = [];
  for (const lens of CANONICAL_TOPIC_LENSES) {
    if (lens.excludedMacroCategories.includes(comm.macroCategory)) continue;
    if (lens.communityExcludePatterns.some((re) => re.test(blob))) continue;
    if (lens.communityPatterns.some((re) => re.test(blob))) {
      out.push(lens);
    }
  }
  return out;
}

/** Extra search keywords granted to communities matching canonical Topic Lenses. */
export function topicKeywordsForCommunity(comm: CommunityLikeForTopics): string[] {
  const lenses = matchTopicLensesForCommunity(comm);
  if (lenses.length === 0) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const lens of lenses) {
    for (const kw of lens.searchKeywords) {
      if (!seen.has(kw)) {
        seen.add(kw);
        out.push(kw);
      }
    }
  }
  return out;
}

/** Whether a community is a known polysemy false-positive for a matched Topic Lens query. */
export function isPolysemyCollisionForLenses(
  comm: CommunityLikeForTopics,
  matchedQueryLenses: readonly TopicLensSpec[],
): boolean {
  if (matchedQueryLenses.length === 0) return false;
  const blob = `${comm.title} :: ${comm.description} :: ${comm.sceneTitle} :: ${comm.curatedListTags.join(" ")}`;
  // If ALL matched lenses exclude this community's macroCategory or communityExcludePatterns, suppress it!
  return matchedQueryLenses.every(
    (lens) =>
      lens.excludedMacroCategories.includes(comm.macroCategory) ||
      lens.communityExcludePatterns.some((re) => re.test(blob)),
  );
}

/**
 * Build deduplicated `RecommendedFeed` entries for matched Topic Lenses, associating each lens with
 * the best matching community ID when available (or `0` when matched purely from a free-text query).
 */
export function resolveTopicFeedRecommendations(options: {
  queries?: readonly (string | null | undefined)[];
  communities?: readonly CommunityLikeForTopics[];
  /** Fallback community selector when a query matches a lens that has communities in the catalog. */
  findTopCommunityForLens?: (lens: TopicLensSpec) => number | null;
}): TopicFeedRecommendation[] {
  const seenUris = new Set<string>();
  const out: TopicFeedRecommendation[] = [];

  const pushLens = (lens: TopicLensSpec, communityId: number) => {
    if (seenUris.has(lens.uri)) return;
    seenUris.add(lens.uri);
    out.push({
      uri: lens.uri,
      communityId: Math.max(0, communityId),
      communityTitle: lens.title,
    });
  };

  // 1. Explicit free-text queries first (highest user intent specificity)
  for (const q of options.queries ?? []) {
    for (const lens of matchTopicLensesForQuery(q)) {
      const matchedFromPicked = (options.communities ?? []).find((c) =>
        matchTopicLensesForCommunity(c).some((l) => l.slug === lens.slug),
      );
      const cid = matchedFromPicked?.communityId ?? options.findTopCommunityForLens?.(lens) ?? 0;
      pushLens(lens, cid);
    }
  }

  // 2. Picked / covered scenes mapped to Topic Lenses
  for (const comm of options.communities ?? []) {
    for (const lens of matchTopicLensesForCommunity(comm)) {
      pushLens(lens, comm.communityId);
    }
  }

  return out;
}
