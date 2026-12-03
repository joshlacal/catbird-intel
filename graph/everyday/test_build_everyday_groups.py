"""Unit tests for the everyday-interest group builder (scan merging, neighbours, spec sanity)."""
import json
import pathlib
import re
import sys
import unittest

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))

import build_everyday_groups as beg  # noqa: E402


def account(did, posts, topics, responders=1, spam=0.0, en=1.0, link_dom=0, link_posts=0):
    return {"did": did, "posts": posts, "top": posts, "replies": 0, "links": link_posts, "images": 0,
            "spam": spam, "pol": 0.0, "bait": 0.0, "en": en, "linkTopDomain": link_dom,
            "linkPosts": link_posts, "responders": responders, "topics": topics}


class MergeScansTest(unittest.TestCase):
    def test_counts_add_and_rates_reweight_by_posts(self):
        early = {"from": "2026-11-08", "to": "2026-11-20", "days": 13, "accounts": [
            account("did:plc:a", 10, {"hen": [2, 2, ["old1"]]}, responders=1, spam=0.5, en=1.0),
            account("did:plc:b", 4, {"hen": [1, 1, ["b1"]]}),
        ]}
        late = {"from": "2026-11-21", "to": "2026-12-02", "days": 12, "accounts": [
            account("did:plc:a", 30, {"hen": [3, 2, ["new1", "new2"]], "quilt": [1, 1, ["q"]]},
                    responders=2, spam=0.0, en=0.5),
        ]}
        merged = beg.merge_scans([late, early])
        self.assertEqual((merged["from"], merged["to"], merged["days"]), ("2026-11-08", "2026-12-02", 25))
        a = next(x for x in merged["accounts"] if x["did"] == "did:plc:a")
        self.assertEqual(a["posts"], 40)
        self.assertEqual(a["responders"], 3)
        self.assertAlmostEqual(a["spam"], 0.125)
        self.assertAlmostEqual(a["en"], 0.625)
        self.assertEqual(a["topics"]["hen"][:2], [5, 4])
        self.assertEqual(a["topics"]["hen"][2], ["new1", "new2", "old1"])
        self.assertEqual(a["topics"]["quilt"][:2], [1, 1])
        self.assertEqual(len(merged["accounts"]), 2)

    def test_single_scan_is_unchanged(self):
        scan = {"from": "a", "to": "b", "days": 1, "accounts": []}
        self.assertIs(beg.merge_scans([scan]), scan)


class LexicalNeighboursTest(unittest.TestCase):
    def test_names_existing_groups_by_search_word_largest_first(self):
        group = {"searchTerms": ["quilting", "sewing", "fabric", "art"]}
        communities = [
            {"communityId": 1, "title": "Quilting and fiber arts", "eligibleCount": 40},
            {"communityId": 2, "title": "Home sewing community", "eligibleCount": 90},
            {"communityId": 3, "title": "Street art photographers", "eligibleCount": 500},
            {"communityId": 4, "title": "Sewingmachine collectors", "eligibleCount": 10},
        ]
        # "art" is too short to count; words match whole words only
        self.assertEqual(beg.lexical_neighbours(group, communities), [2, 1])


class CopiedPostTest(unittest.TestCase):
    def test_flags_accounts_sharing_one_post_word_for_word(self):
        uris = {f"did:plc:{c}": f"at://did:plc:{c}/app.bsky.feed.post/1" for c in "abcde"}
        ring = "How To Make Money Raising Egg Laying Chickens https://youtu.be/x"
        texts = {
            uris["did:plc:a"]: ring,
            uris["did:plc:b"]: ring.upper(),
            uris["did:plc:c"]: "  " + ring.replace(" ", "  "),
            uris["did:plc:d"]: "Our girls laid four eggs this morning, first in weeks",
            uris["did:plc:e"]: "",
        }
        self.assertEqual(beg.copied_post_dids(uris, texts, 3), {"did:plc:a", "did:plc:b", "did:plc:c"})
        self.assertEqual(beg.copied_post_dids(uris, texts, 4), set())


class SpecTest(unittest.TestCase):
    def test_spec_patterns_compile_and_groups_point_at_scenes(self):
        spec = json.loads((HERE / "everyday_groups.json").read_text())
        scenes = {s["sceneSlug"] for s in spec["scenes"]}
        keys = [g["key"] for g in spec["groups"]]
        self.assertEqual(len(keys), len(set(keys)))
        for g in spec["groups"]:
            self.assertIn(g["scene"], scenes, g["key"])
            self.assertTrue(g["searchTerms"], g["key"])
            for pat in g["include"] + g.get("exclude", []):
                re.compile(pat, re.IGNORECASE)
                # post patterns run in Arrow's RE2, which has no lookaround or backreferences
                self.assertNotRegex(pat, r"\(\?<?[=!]|\\[1-9]", f"{g['key']}: {pat}")
        for g in spec["groups"]:
            for pat in g.get("excludeBio", []):
                re.compile(pat, re.IGNORECASE)
        for pat in spec["globalExclude"] + spec.get("globalExcludeBio", []):
            re.compile(pat, re.IGNORECASE)
        for pat in spec["globalExclude"]:
            self.assertNotRegex(pat, r"\(\?<?[=!]|\\[1-9]", pat)


if __name__ == "__main__":
    unittest.main()
