#!/usr/bin/env python3
"""Tests for why_picked.py, its use in build_intel_serving_v2.classify_member, and --link-stats-out."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_intel_serving_v2 as B  # noqa: E402
import build_onboarding_signals as S  # noqa: E402
import test_link_feed_screen as TL  # noqa: E402
import why_picked as W  # noqa: E402


def test_anchor_why_states_only_measured_facts():
    assert W.anchor_why(10, (46, 43)) == "Frequently shares articles and links · ~10/wk"
    assert W.anchor_why(10, (10, 5)) == "Frequently shares articles and links · ~10/wk"  # half linked
    assert W.anchor_why(10, (10, 4)) == "Followed by members of this community · mostly original posts · ~10/wk"
    assert W.anchor_why(3, (4, 4)) == "Followed by members of this community · mostly original posts · ~3/wk"  # too few posts
    assert W.anchor_why(3, None) == "Followed by members of this community · mostly original posts · ~3/wk"
    for banned in ("strong", "vetted", "trusted", "pillar", "high-signal", "hand-picked", "anchor"):
        assert banned not in W.anchor_why(3, None).lower()
        assert banned not in W.anchor_why(10, (10, 8)).lower()


def test_classify_member_uses_link_stats_and_keeps_unconditional_mode_repost_only():
    meta = {"lf": {"rp": 0.0, "ry": 0.05}, "img": 0.05, "ppd": 1.45}
    try:
        B.LINK_STATS.clear()
        assert B.classify_member(meta, None, "did:plc:a")[5] == (
            "Followed by members of this community · mostly original posts · ~10/wk"
        )
        B.LINK_STATS["did:plc:a"] = (46, 43)
        role, mode, *_, why = B.classify_member(meta, None, "did:plc:a")
        # Link-heavy anchor with <45% reposts keeps unconditional recommendedMode == "follow_all"
        # so pace="lively" can exempt it while calm/balanced apply originals_only at serve time.
        assert role == "anchor_creator" and mode == "follow_all"
        assert why == "Frequently shares articles and links · ~10/wk"
        assert B.classify_member(meta, None, "did:plc:other")[5].startswith("Followed by members of this community")

        # High-cadence (<45% repost) and <45%-repost scene_curator also stay "follow_all" in stored mode,
        # while genuine >=45%-repost accounts get unconditional "originals_only".
        hi_cadence = {"lf": {"rp": 0.10, "ry": 0.05}, "img": 0.50, "ppd": 7.0}
        assert B.classify_member(hi_cadence, None, "did:plc:fast")[1] == "follow_all"
        curator_low_rp = {"lf": {"rp": 0.25, "ry": 0.05}, "img": 0.05, "ppd": 2.0}
        assert B.classify_member(curator_low_rp, {"curator_boost": 600.0}, "did:plc:curlow")[0:2] == (
            "scene_curator",
            "follow_all",
        )
        heavy_reposter = {"lf": {"rp": 0.55, "ry": 0.05}, "img": 0.05, "ppd": 2.0}
        assert B.classify_member(heavy_reposter, None, "did:plc:heavy")[1] == "originals_only"
    finally:
        B.LINK_STATS.clear()


def test_relabel_touches_only_anchor_labels():
    doc = {"communities": [{"members": [
        {"did": "did:plc:feed", "role": "anchor_creator", "whyPicked": "Followed by members of this community · ~10/wk"},
        {"did": "did:plc:essay", "role": "anchor_creator", "whyPicked": "Old label · ~3/wk"},
        {"did": "did:plc:cur", "role": "anchor_creator",
         "whyPicked": "Old label · ~7/wk · Originals Only suggested"},
        {"did": "did:plc:art", "role": "visual_maker", "whyPicked": "Posts original photos and media (80% media) · ~23/wk"},
    ]}]}
    stats = {"did:plc:feed": (46, 43), "did:plc:essay": (12, 1), "did:plc:art": (30, 30)}
    assert W.relabel(doc, stats) == {"anchors": 3, "linkSharers": 1, "changed": 3}
    whys = [m["whyPicked"] for m in doc["communities"][0]["members"]]
    assert whys == [
        "Frequently shares articles and links · ~10/wk",
        "Followed by members of this community · mostly original posts · ~3/wk",
        "Followed by members of this community · mostly original posts · ~7/wk · Originals Only suggested",
        "Posts original photos and media (80% media) · ~23/wk",
    ]
    assert W.relabel(doc, stats)["changed"] == 0  # idempotent


def test_signals_builder_writes_link_stats():
    tmp = pathlib.Path(tempfile.mkdtemp())
    root, pool = TL.scenario(tmp)
    out, stats = tmp / "signals.json", tmp / "link_stats.json"
    rc = S.main(["--export-root", str(root), "--pool", str(pool), "--as-of", "2026-11-10", "--activity-days", "3",
                 "--follow-from", "2026-11-08", "--follow-to", "2026-11-09", "--removal-days", "1", "--k", "1",
                 "--min-eligible", "5", "--max-dormant-share", "1", "--max-link-feed-share", "1",
                 "--out", str(out), "--link-stats-out", str(stats)])
    assert rc == 0
    doc = json.loads(stats.read_text())
    assert doc["accounts"][TL.FEED] == [12, 11] and doc["accounts"][TL.SHORT] == [5, 5]
    assert W.load_link_stats(stats)[TL.FEED] == (12, 11)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} passed")
