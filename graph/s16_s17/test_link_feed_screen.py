#!/usr/bin/env python3
"""Tests for link_feed_screen.py and the broadened single-site + multi-domain/shortener link-feed gate."""
from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_onboarding_signals as S  # noqa: E402
import link_feed_screen as LF  # noqa: E402
import test_onboarding_signals_builder as TB  # noqa: E402

T = TB.T
FEED, MULTIDUMP, SHORTENER, ANSWERED, CHATTY, SHORT, OUTLET = POOL = [
    "did:plc:linkfeed",
    "did:plc:multidump",
    "did:plc:shortener",
    "did:plc:answered",
    "did:plc:chatty",
    "did:plc:short",
    "did:plc:outlet",
]
TEXT = "a headline that is long enough to sample"


def test_link_host():
    assert LF.link_host("https://www.Shashi.co/2026/11/x.html#gsc") == "shashi.co"
    assert LF.link_host("http://user@buff.ly:8080/abc") == "buff.ly"
    assert LF.link_host("at://did:plc:x/app.bsky.feed.post/1") == "did"  # never passed in practice; still parses
    assert LF.link_host("") == "" and LF.link_host(None) == "" and LF.link_host("not a url") == ""


def test_mask_thresholds():
    m = LF.link_feed_mask(
        np.array([6, 5, 10, 10, 10, 20, 25]),
        np.array([5, 5, 7, 6, 6, 14, 25]),
        np.array([1, 5, 2, 4, 3, 2, 25]),
        np.array([0, 0, 0, 0, 0, 1, 2]),
    )
    # 0: 6 orig, 5 linked (83%), multi-domain (top=1), 0 resp -> True (multi-domain dump)
    # 1: 5 orig (< 6) -> False
    # 2: 10 orig, 7 linked (70% >= 68%), multi-domain (top=2), 0 resp -> True (multi-domain dump)
    # 3: 10 orig, 6 linked (60%), single-domain (4/6 = 67% >= 60%), 0 resp -> True (single-domain feed)
    # 4: 10 orig, 6 linked (60% < 68%), mixed (3/6 = 50% < 60%), 0 resp -> False
    # 5: 20 orig, 14 linked (70%), multi-domain (top=2), 1 resp (1/20 = 0.05 < 0.08) -> True
    # 6: 25 orig, 25 linked, 2 resp (2/25 = 0.08 >= 0.08) -> False (answered)
    assert m.tolist() == [True, False, True, True, False, True, False]

    # Shortener host at 60% link share is also caught even when < 68% overall link share
    ms = LF.link_feed_mask(
        np.array([10, 10]),
        np.array([6, 6]),
        np.array([3, 3]),
        np.array([0, 0]),
        top_hosts=["buff.ly", "example.org"],
    )
    assert ms.tolist() == [True, False]


def scenario(tmp: pathlib.Path):
    ex = TB.Export()
    base = T("2026-11-08T00:00:00")
    for i in range(12):
        c = base + i * 3 * 3600 * 1_000_000
        site = f"https://www.myblog.example/2026/11/p{i}.html"
        ex.post(FEED, c, TEXT, link=site if i < 10 else "", facets=(site,) if i == 10 else (), clock=1)
        ex.post(ANSWERED, c, TEXT, link=site, clock=2)
        if i < 8:
            # MULTIDUMP: 8 original posts, 6 linked across 6 distinct domains (75% >= 68%), 0 responders -> flagged
            ex.post(MULTIDUMP, c, TEXT, link=f"https://site{i}.example/x" if i < 6 else "", clock=3)
        if i < 6:
            # SHORTENER: 6 original posts, 5 via buff.ly/dlvr.it facets (83% >= 68%), 0 responders -> flagged
            short_u = f"https://{'buff.ly' if i % 2 == 0 else 'dlvr.it'}/item{i}"
            ex.post(SHORTENER, c, TEXT, facets=(short_u,) if i < 5 else (), clock=7)
        ex.post(CHATTY, c, TEXT, link=site, clock=4)
        ex.post(OUTLET, c, TEXT, link=site, clock=6)
        if i < 5:
            # SHORT: 5 original posts (< MIN_TOP_LEVEL=6) -> never flagged
            ex.post(SHORT, c, TEXT, link=site, clock=5)
    # FEED: its own replies to others do not count as originals, and a self-reply is not a responder
    ex.post(FEED, base + 3600 * 1_000_000, "reply", reply="at://did:plc:someone/app.bsky.feed.post/3abc", clock=9)
    ex.post(FEED, base + 2 * 3600 * 1_000_000, "thread", reply=f"at://{FEED}/app.bsky.feed.post/3abc", clock=8)
    # ANSWERED: three different people reply or quote (3 / 12 posts = 0.25 >= 0.08)
    for j, who in enumerate(["did:plc:r1", "did:plc:r2", "did:plc:r3"]):
        kw = {"quote": f"at://{ANSWERED}/app.bsky.feed.post/3xyz"} if j == 2 else \
             {"reply": f"at://{ANSWERED}/app.bsky.feed.post/3xyz"}
        ex.post(who, base + j * 60_000_000, "nice", clock=j, **kw)
    # OUTLET: one person replies five times -> 1 distinct responder (1 / 12 = 0.0833 >= 0.08) -> kept
    for j in range(5):
        ex.post("did:plc:fan", base + j * 60_000_000, "hm", reply=f"at://{OUTLET}/app.bsky.feed.post/3q{j}", clock=j)
    # CHATTY: 1 responder on 12 posts (1 / 12 = 0.0833 >= 0.08) -> kept
    ex.post("did:plc:pal", base, "hey", reply=f"at://{CHATTY}/app.bsky.feed.post/3abc", clock=1)
    root = tmp / "export"
    ex.write(root, "2026-11-08", "2026-11-10")
    pool = tmp / "pool.json"
    pool.write_text(S.json.dumps({"poolVersion": "lf", "communities": [
        {"id": "c", "members": [{"did": d, "role": "anchor_creator", "followers": 500} for d in POOL]}]}))
    return root, pool


def run(**kw):
    tmp = pathlib.Path(tempfile.mkdtemp())
    root, pool = scenario(tmp)
    args = dict(activity_days=3, follow_from="2026-11-08", follow_to="2026-11-09", removal_days=1, k=1.0,
                min_eligible=5, viewer_day_cap=3, max_dormant_share=1.0, max_link_feed_share=1.0, sanity_n=0)
    return S.build(root, pool, "2026-11-10", **{**args, **kw})


def test_builder_gates_single_site_and_multi_domain_and_shortener_dumps():
    res = run()
    assert res["code"] == 0, res["error"]
    d = res["detail"]
    i = {x: n for n, x in enumerate(d["dids"])}
    assert d["originals14"][i[FEED]] == 12 and d["linked14"][i[FEED]] == 11 and d["topDomain14"][i[FEED]] == 11
    assert d["originals14"][i[MULTIDUMP]] == 8 and d["linked14"][i[MULTIDUMP]] == 6 and d["topDomain14"][i[MULTIDUMP]] == 1
    assert d["originals14"][i[SHORTENER]] == 6 and d["linked14"][i[SHORTENER]] == 5
    assert d["responders14"][i[FEED]] == 0
    assert d["responders14"][i[ANSWERED]] == 3 and d["responders14"][i[OUTLET]] == 1
    flagged_expected = {FEED, MULTIDUMP, SHORTENER}
    assert d["linkFeed"].tolist() == [x in flagged_expected for x in d["dids"]]
    for did in flagged_expected:
        assert res["signals"]["accounts"][did] == {"multiplier": 0.0}
    for did in (ANSWERED, CHATTY, SHORT, OUTLET):
        assert res["signals"]["accounts"].get(did, {}).get("multiplier") != 0.0
    lf = res["report"]["linkFeed"]
    assert lf["flagged"]["total"] == 3
    assert res["report"]["output"]["linkFeedZero"] == 3


def test_builder_stops_when_too_many_look_like_link_feeds():
    res = run(max_link_feed_share=0.2)  # 3 of 7 = 0.4286 > 0.2
    assert res["code"] == 4 and res["signals"] is None and "link-feed share" in res["report"]["stopped"]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} passed")
