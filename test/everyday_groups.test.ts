import { readFileSync } from "node:fs";
import { describe, expect, test } from "bun:test";
import { matchTopicLensesForCommunity, type TopicLensSlug } from "../src/onboarding_topics.ts";

interface SpecScene {
  sceneSlug: string;
  sceneTitle: string;
  macroCategory: string;
}
interface SpecGroup {
  key: string;
  scene: string;
  title: string;
  description: string;
  searchTerms: string[];
}
const spec = JSON.parse(
  readFileSync(new URL("../graph/everyday/everyday_groups.json", import.meta.url), "utf8"),
) as { scenes: SpecScene[]; groups: SpecGroup[] };

/** The Catbird topic feeds each everyday group should carry once it is in the catalog. */
const EXPECTED_LENSES: Record<string, TopicLensSlug[]> = {
  "home-decor": ["topic-interior-home"],
  "vegetable-gardening": ["topic-houseplants-garden", "topic-chickens-homestead"],
  "flower-gardening": ["topic-houseplants-garden"],
  "home-baking": ["topic-home-cooking"],
  "home-cooking": ["topic-home-cooking"],
  "quilting-sewing": ["topic-crafts-makers"],
  "yarn-crafts": ["topic-crafts-makers"],
  "hallmark-holiday-movies": ["topic-cozy-tv"],
  "cozy-mysteries-british-tv": ["topic-cozy-tv"],
  "period-drama": ["topic-cozy-tv"],
  "soaps-daytime-tv": ["topic-cozy-tv"],
};

describe("everyday interest groups", () => {
  test("every group in the spec has expected topic feeds", () => {
    expect(spec.groups.map((g) => g.key).sort()).toEqual(Object.keys(EXPECTED_LENSES).sort());
  });

  for (const group of spec.groups) {
    test(`${group.key} carries its topic feeds`, () => {
      const scene = spec.scenes.find((s) => s.sceneSlug === group.scene);
      expect(scene).toBeDefined();
      const slugs = matchTopicLensesForCommunity({
        communityId: 0,
        title: group.title,
        description: group.description,
        sceneSlug: group.scene,
        sceneTitle: scene!.sceneTitle,
        macroCategory: scene!.macroCategory,
        curatedListTags: [],
        searchTerms: group.searchTerms,
      }).map((l) => l.slug);
      const expected = EXPECTED_LENSES[group.key]!;
      for (const slug of expected) expect(slugs).toContain(slug);
      // Only the group that holds backyard chickens should pick up the chickens feed.
      if (!expected.includes("topic-chickens-homestead")) {
        expect(slugs).not.toContain("topic-chickens-homestead");
      }
    });
  }
});
