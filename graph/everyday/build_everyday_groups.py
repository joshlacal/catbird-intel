"""Stage 2 of the everyday-interest groups: choose members and add the groups to a serving bundle.

Input is the per-account topic scan from scan_topic_posts.py, the spec, and the serving bundle and
onboarding pool currently in production. Output is a new bundle and pool (new catalog version)
plus a report with every group's members, sample posts and the reasons accounts were dropped.

Who gets in is decided only by what accounts post and how others respond to them:
  * the topic is a real part of what they post (enough matching top-level posts, enough share),
  * someone is listening: other people reply to or quote them, or they have at least 150
    followers (hobby posters mostly get likes, which the export does not carry),
  * they are not a firehose, a single-site link feed, spammy, mostly political, or mostly
    non-English (the patterns are English),
  * Bluesky's own moderation has not labelled them (checked through the public AppView),
  * they are not already a member of another catalog group, hidden from recommendations, or
    switched off by the live signals file.
Each account joins at most one new group: the topic it posts about most.

Neighbours come from follows: the existing groups whose members the new group's members followed
during the window. The post-content centroid (used only for "nearby groups") is the weighted mean
of those neighbours' centroids, because accounts outside the catalog have no post embedding here.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import math
import pathlib
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

APPVIEW = "https://public.api.bsky.app/xrpc/app.bsky.actor.getProfiles"
APPVIEW_POSTS = "https://public.api.bsky.app/xrpc/app.bsky.feed.getPosts"
BLOCKING_LABELS = {
    "spam", "!hide", "!warn", "!takedown", "!no-unauthenticated", "porn", "sexual", "nudity",
    "graphic-media", "gore", "impersonation", "misleading", "scam", "intolerant", "threat",
    "rude", "engagement-farming", "inauthentic", "shopping-spam", "sexual-figurative",
}

GATES = {
    "maxPostsPerDay": 30.0,
    "maxSpam": 0.25,
    "maxBait": 0.25,
    "maxPolitical": 0.30,
    "minEnglish": 0.6,
    "minResponders": 2,
    "minShare": 0.05,
    "minHitsTop": 2,
    "strongHitsTop": 8,
    "minFollowers": 40,
    "quietMinFollowers": 150,
    "copiedPostAccounts": 3,  # the same sample post from this many candidates marks a link ring
    "linkFeedMinTop": 10,
    "linkFeedLinkShare": 0.7,
    "linkFeedDomainShare": 0.6,
}
CATALOG_MEMBERS = 40
POOL_DEPTH = 60
MIN_MEMBERS = 12
COMMUNITY_ID_BASE = 90001


def fetch_profiles(dids: list[str], cache_path: pathlib.Path) -> dict[str, dict]:
    cache: dict[str, dict] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [d for d in dids if d not in cache]
    for i in range(0, len(todo), 25):
        batch = todo[i:i + 25]
        q = urllib.parse.urlencode([("actors", d) for d in batch])
        req = urllib.request.Request(f"{APPVIEW}?{q}", headers={"User-Agent": "catbird-intel-builder"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    body = json.loads(r.read())
                break
            except Exception as e:  # noqa: BLE001 - network retries
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
                print(f"retry getProfiles: {e}", file=sys.stderr)
        seen = set()
        for p in body.get("profiles", []):
            seen.add(p["did"])
            cache[p["did"]] = {
                "handle": p.get("handle"),
                "displayName": p.get("displayName") or "",
                "description": (p.get("description") or "")[:300],
                "followers": p.get("followersCount", 0),
                "posts": p.get("postsCount", 0),
                "labels": sorted({lab.get("val", "") for lab in p.get("labels", [])}),
            }
        for d in batch:
            if d not in seen:
                cache[d] = {"missing": True}
        cache_path.write_text(json.dumps(cache))
    return cache


def fetch_post_texts(uris: list[str], cache_path: pathlib.Path) -> dict[str, str]:
    """Post text by URI from the public AppView, cached; missing or deleted posts read as ""."""
    cache: dict[str, str] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [u for u in uris if u not in cache]
    for i in range(0, len(todo), 25):
        batch = todo[i:i + 25]
        q = urllib.parse.urlencode([("uris", u) for u in batch])
        req = urllib.request.Request(f"{APPVIEW_POSTS}?{q}", headers={"User-Agent": "catbird-intel-builder"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    body = json.loads(r.read())
                break
            except Exception as e:  # noqa: BLE001 - network retries
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
                print(f"retry getPosts: {e}", file=sys.stderr)
        for u in batch:
            cache[u] = ""
        for post in body.get("posts", []):
            cache[post["uri"]] = (post.get("record") or {}).get("text") or ""
        cache_path.write_text(json.dumps(cache))
    return cache


def copied_post_dids(sample_uris: dict[str, str], texts: dict[str, str], min_accounts: int) -> set[str]:
    """Accounts whose sample post is word for word the same as at least `min_accounts - 1` others'.

    Link rings post one title and URL from many near-empty accounts; real people rarely match exactly.
    """
    by_text: dict[str, set[str]] = defaultdict(set)
    for did, uri in sample_uris.items():
        norm = " ".join(texts.get(uri, "").lower().split())
        if len(norm) >= 15:
            by_text[norm].add(did)
    return {d for dids in by_text.values() if len(dids) >= min_accounts for d in dids}


def follows_from(export_root: pathlib.Path, days: list[str], members: set[str]) -> dict[str, Counter]:
    out: dict[str, Counter] = defaultdict(Counter)
    import pyarrow as pa
    member_arr = pa.array(sorted(members))
    for day in days:
        f = export_root / day / "follows.parquet"
        if not f.exists():
            continue
        t = pq.read_table(f, columns=["did", "subject", "is_deleted"])
        t = t.filter(pc.and_(pc.equal(t["is_deleted"], 0), pc.is_in(t["did"], value_set=member_arr)))
        for d, s in zip(t["did"].to_pylist(), t["subject"].to_pylist()):
            if s:
                out[d][s] += 1
    return out


def role_for(acc: dict) -> tuple[str, str]:
    posts = max(acc["posts"], 1)
    top = max(acc["top"], 1)
    reply_share = acc["replies"] / posts
    media_share = acc["images"] / posts
    link_share = acc["links"] / top
    if media_share >= 0.5:
        return "visual_maker", f"Posts original photos and media ({round(media_share * 100)}% media)"
    if reply_share >= 0.6:
        return "conversationalist", "Mostly in conversation with others"
    if link_share >= 0.5:
        return "scene_curator", "Frequently shares articles and links"
    return "anchor_creator", "Mostly original posts"




def lexical_neighbours(group: dict, communities: list[dict]) -> list[int]:
    """Existing groups whose title names one of this group's search words, largest first."""
    words = {w.lower() for w in group.get("searchTerms", []) if len(w) >= 4}
    hits = []
    for c in communities:
        title = c["title"].lower()
        if any(re.search(r"\b" + re.escape(w) + r"\b", title) for w in words):
            hits.append((c.get("eligibleCount", 0), c["communityId"]))
    return [cid for _, cid in sorted(hits, reverse=True)]

def merge_scans(scans: list[dict]) -> dict:
    """Merge scans of adjacent windows into one. Counts add up; rates are re-weighted by posts.
    Responders add up too, so someone replying in both windows counts twice: the gate is a
    floor, and that only matters for accounts right at it."""
    if len(scans) == 1:
        return scans[0]
    by_did: dict[str, dict] = {}
    for scan in sorted(scans, key=lambda s: s["to"]):
        for acc in scan["accounts"]:
            cur = by_did.get(acc["did"])
            if cur is None:
                by_did[acc["did"]] = {**acc, "topics": {k: list(v) for k, v in acc["topics"].items()}}
                continue
            n0, n1 = cur["posts"], acc["posts"]
            for rate in ("spam", "pol", "bait", "en"):
                cur[rate] = (cur[rate] * n0 + acc[rate] * n1) / max(n0 + n1, 1)
            for count in ("posts", "top", "replies", "links", "images", "linkPosts", "responders"):
                cur[count] += acc[count]
            cur["linkTopDomain"] += acc["linkTopDomain"]
            for topic, (hits, hits_top, rkeys) in acc["topics"].items():
                prev = cur["topics"].get(topic)
                if prev is None:
                    cur["topics"][topic] = [hits, hits_top, list(rkeys)]
                else:  # the later window first: its samples are the most recent
                    cur["topics"][topic] = [prev[0] + hits, prev[1] + hits_top, (list(rkeys) + prev[2])[:3]]
    return {
        "from": min(s["from"] for s in scans), "to": max(s["to"] for s in scans),
        "days": sum(s["days"] for s in scans), "spec": scans[-1].get("spec"),
        "accounts": list(by_did.values()),
    }

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scan", type=pathlib.Path, required=True, nargs="+",
                    help="one or more scans over adjacent windows; they are merged")
    ap.add_argument("--spec", type=pathlib.Path, required=True)
    ap.add_argument("--bundle", type=pathlib.Path, required=True)
    ap.add_argument("--pool", type=pathlib.Path, required=True)
    ap.add_argument("--signals", type=pathlib.Path)
    ap.add_argument("--export-root", type=pathlib.Path, required=True)
    ap.add_argument("--profiles-cache", type=pathlib.Path, required=True)
    ap.add_argument("--catalog-version", required=True)
    ap.add_argument("--out-bundle", type=pathlib.Path, required=True)
    ap.add_argument("--out-pool", type=pathlib.Path, required=True)
    ap.add_argument("--report", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)

    spec = json.loads(args.spec.read_text())
    scan = merge_scans([json.loads(p.read_text()) for p in args.scan])
    bundle = json.loads(args.bundle.read_text())
    pool = json.loads(args.pool.read_text())
    days = scan["days"]
    groups = {g["key"]: g for g in spec["groups"]}

    placed: set[str] = set()
    for c in bundle["communities"]:
        placed.update(m["did"] for m in c["members"])
    placed.update(bundle.get("hideFromRecsDids") or [])
    switched_off: set[str] = set()
    if args.signals and args.signals.exists():
        for d, s in json.loads(args.signals.read_text()).get("accounts", {}).items():
            if s.get("multiplier") == 0:
                switched_off.add(d)

    # Profile bios that rule an account out: adult accounts, bots and shops everywhere, plus each
    # group's own (for example catalogue reposters in home decor).
    bio_excludes = {g["key"]: spec.get("globalExcludeBio", []) + g.get("excludeBio", []) for g in spec["groups"]}
    dropped: dict[str, Counter] = defaultdict(Counter)
    candidates: dict[str, list[tuple[float, dict, str]]] = defaultdict(list)
    for acc in scan["accounts"]:
        did = acc["did"]
        rate = acc["posts"] / days
        account_gate = None
        if did in placed:
            account_gate = "already_in_catalog"
        elif did in switched_off:
            account_gate = "signals_switched_off"
        elif rate > GATES["maxPostsPerDay"]:
            account_gate = "firehose"
        elif acc["spam"] > GATES["maxSpam"] or acc["bait"] > GATES["maxBait"]:
            account_gate = "spam_or_bait"
        elif acc["pol"] > GATES["maxPolitical"]:
            account_gate = "mostly_political"
        elif acc["en"] < GATES["minEnglish"]:
            account_gate = "not_english"
        elif (acc["top"] >= GATES["linkFeedMinTop"] and acc["links"] / acc["top"] >= GATES["linkFeedLinkShare"]
              and acc["linkPosts"] and acc["linkTopDomain"] / acc["linkPosts"] >= GATES["linkFeedDomainShare"]):
            account_gate = "single_site_link_feed"
        # Few replies is not disqualifying on its own: hobby posters mostly get likes, which the
        # export does not carry. Such accounts need a real audience instead (checked below).
        quiet = acc["responders"] < GATES["minResponders"]

        best: tuple[float, str] | None = None
        for topic, (hits, hits_top, _samples) in acc["topics"].items():
            g = groups.get(topic)
            if not g:
                continue
            share = hits / max(acc["posts"], 1)
            qualifies = (hits_top >= GATES["minHitsTop"] and hits >= g.get("minHits", 3)
                         and (share >= GATES["minShare"] or hits_top >= GATES["strongHitsTop"]))
            if not qualifies:
                continue
            score = math.log1p(hits_top) * math.sqrt(share) * math.log1p(acc["responders"] + 1)
            if best is None or score > best[0]:
                best = (score, topic)
        if best is None:
            continue
        if account_gate:
            dropped[best[1]][account_gate] += 1
            continue
        candidates[best[1]].append((best[0], {**acc, "quiet": quiet}, best[1]))

    # moderation + follower counts from the public AppView, for the top of each list
    shortlist: list[str] = []
    for topic, lst in candidates.items():
        lst.sort(key=lambda x: x[0], reverse=True)
        shortlist.extend(a["did"] for _, a, _ in lst[: POOL_DEPTH * 3])
    profiles = fetch_profiles(sorted(set(shortlist)), args.profiles_cache)
    sample_uris = {}
    for topic, lst in candidates.items():
        for _, a, _ in lst[: POOL_DEPTH * 3]:
            rkeys = a["topics"][topic][2]
            if rkeys:
                sample_uris[a["did"]] = f"at://{a['did']}/app.bsky.feed.post/{rkeys[0]}"
    post_texts = fetch_post_texts(sorted(sample_uris.values()),
                                  args.profiles_cache.with_name("post_texts_cache.json"))
    copied = copied_post_dids(sample_uris, post_texts, GATES["copiedPostAccounts"])

    chosen: dict[str, list[tuple[float, dict, dict]]] = {}
    for topic, lst in candidates.items():
        keep = []
        for score, acc, _ in lst[: POOL_DEPTH * 3]:
            p = profiles.get(acc["did"], {"missing": True})
            if p.get("missing"):
                dropped[topic]["profile_missing"] += 1
                continue
            if set(p["labels"]) & BLOCKING_LABELS:
                dropped[topic]["moderation_label"] += 1
                continue
            if acc["did"] in copied:
                dropped[topic]["copied_post_ring"] += 1
                continue
            # the handle goes first so a pattern can anchor on it (e.g. sandwichbot.bsky.social)
            bio = f"{p.get('handle') or ''}\n{p.get('description') or ''}"
            if any(re.search(pat, bio, re.IGNORECASE) for pat in bio_excludes[topic]):
                dropped[topic]["profile_says_shop_bot_or_adult"] += 1
                continue
            if p["followers"] < GATES["minFollowers"]:
                dropped[topic]["too_few_followers"] += 1
                continue
            if acc["quiet"] and p["followers"] < GATES["quietMinFollowers"]:
                dropped[topic]["nobody_responds"] += 1
                continue
            if (p.get("handle") or "").endswith(".invalid"):
                dropped[topic]["invalid_handle"] += 1
                continue
            # a light follower prior: audience size matters, but topic and conversation lead
            final = score * (1.0 + 0.15 * math.log10(max(p["followers"], 10)))
            keep.append((final, acc, p))
        keep.sort(key=lambda x: x[0], reverse=True)
        chosen[topic] = keep[:POOL_DEPTH]

    # assemble scenes and communities
    scenes_out = list(bundle["scenes"])
    next_scene = max(s["sceneId"] for s in scenes_out) + 1
    scene_by_slug = {}
    for s in spec["scenes"]:
        scene_by_slug[s["sceneSlug"]] = {**s, "sceneId": next_scene}
        next_scene += 1

    members_all: set[str] = set()
    for lst in chosen.values():
        members_all.update(a["did"] for _, a, _ in lst)
    window_days = sorted({(dt.date.fromisoformat(scan["to"]) - dt.timedelta(days=i)).isoformat()
                          for i in range(30)})
    follows = follows_from(args.export_root, window_days, members_all)

    member_home = {}
    for c in bundle["communities"]:
        for m in c["members"]:
            member_home[m["did"]] = c["communityId"]
    followed_groups: dict[str, set[int]] = {}
    for did in members_all:
        followed_groups[did] = {member_home[x] for x in follows.get(did, {}) if x in member_home}
    baseline_groups = Counter()
    for groups_followed in followed_groups.values():
        baseline_groups.update(groups_followed)
    by_id = {c["communityId"]: c for c in bundle["communities"]}

    new_comms = []
    pool_entries = []
    report_groups = []
    next_cid = COMMUNITY_ID_BASE
    for g in spec["groups"]:
        topic = g["key"]
        lst = chosen.get(topic, [])
        if len(lst) < MIN_MEMBERS:
            report_groups.append({"key": topic, "skipped": f"only {len(lst)} members pass", "dropped": dropped[topic]})
            continue
        cid = next_cid
        next_cid += 1
        scene = scene_by_slug[g["scene"]]
        top_score = lst[0][0]
        member_entries = []
        sample_posts = []
        for score, acc, p in lst:
            role, why = role_for(acc)
            ppw = max(1, round(acc["posts"] / days * 7))
            hits, hits_top, samples = acc["topics"][topic]
            sample = f"at://{acc['did']}/app.bsky.feed.post/{samples[0]}" if samples else None
            entry = {
                "did": acc["did"],
                "followers": int(p["followers"]),
                "role": role,
                "recommendedMode": "follow_all",
                "whyPicked": f"{why} · ~{ppw}/wk"[:96],
                "rankScoreBps": int(round(10000 * score / top_score)),
                "repostShareBps": 0,
                "mediaShareBps": int(round(10000 * acc["images"] / max(acc["posts"], 1))),
                "estimatedPostsPerWeek": ppw,
            }
            if sample:
                entry["samplePostUri"] = sample
                sample_posts.append(sample)
            member_entries.append(entry)
        catalog_members = member_entries[:CATALOG_MEMBERS]

        # neighbours: existing groups this group's members follow into more than the members
        # of the other new groups do (lift over that baseline, at least 3 distinct followers),
        # then existing groups whose title shares this group's search words
        nb = Counter()
        for m in member_entries:
            nb.update(followed_groups.get(m["did"], set()))
        n_members = len(member_entries)
        nb_scored = []
        for c, n in nb.items():
            if n < 3:
                continue
            lift = (n / n_members) / max(baseline_groups[c] / max(len(followed_groups), 1), 1e-9)
            if lift >= 2.0:
                nb_scored.append((lift * math.log1p(n), c))
        nb_scored.sort(reverse=True)
        nb_scored = nb_scored[:4]
        neighbor_ids = [c for _, c in nb_scored]
        if len(neighbor_ids) < 4:
            for c in lexical_neighbours(g, bundle["communities"]):
                if c not in neighbor_ids:
                    neighbor_ids.append(c)
                    nb_scored.append((0.5, c))
                if len(neighbor_ids) >= 4:
                    break
        vec = np.zeros(256)
        wsum = 0.0
        for w, c in nb_scored[:3]:
            raw = base64.b64decode(by_id[c].get("centPostsInt8B64") or "")
            if len(raw) == 256:
                v = np.frombuffer(raw, dtype=np.int8).astype(float)
                vec += w * v / (np.linalg.norm(v) or 1.0)
                wsum += w
        cent = ""
        if wsum > 0:
            vec = vec / (np.linalg.norm(vec) or 1.0)
            cent = base64.b64encode(np.clip(np.round(vec * 127), -127, 127).astype(np.int8).tobytes()).decode()

        share_mean = float(np.mean([acc["topics"][topic][0] / max(acc["posts"], 1) for _, acc, _ in lst]))
        mutual = 0
        cm_set = {m["did"] for m in member_entries}
        for m in member_entries:
            if any(s in cm_set for s in follows.get(m["did"], {})):
                mutual += 1

        comm = {
            "communityId": cid,
            "title": g["title"],
            "description": g["description"],
            "sceneId": scene["sceneId"],
            "sceneSlug": scene["sceneSlug"],
            "sceneTitle": scene["sceneTitle"],
            "macroCategory": scene["macroCategory"],
            "symbolName": g.get("symbolName") or scene["symbolName"],
            "eligibleCount": len(member_entries),
            "postCoherenceBps": int(round(10000 * min(share_mean * 2, 1.0))),
            "socialCoherenceBps": int(round(10000 * mutual / len(member_entries))),
            "curatedListTags": [],
            "searchTerms": g.get("searchTerms", []),
            "centPostsInt8B64": cent,
            "neighborCommunityIds": neighbor_ids,
            "samplePostUris": sample_posts[:6],
            "previewPostUris": sample_posts[:12],
            "sampleAccountDids": [m["did"] for m in catalog_members[:6]],
            "feedGeneratorUris": [],
            "starterPackUris": [],
            "members": catalog_members,
        }
        new_comms.append(comm)
        pool_entries.append({"communityId": cid, "members": member_entries})
        report_groups.append({
            "key": topic, "communityId": cid, "title": g["title"], "scene": scene["sceneTitle"],
            "members": len(member_entries), "catalogMembers": len(catalog_members),
            "socialCoherence": comm["socialCoherenceBps"],
            "neighbors": [(c, by_id[c]["title"]) for c in neighbor_ids],
            "dropped": dropped[topic],
            "sample": [{
                "handle": p.get("handle"), "name": p.get("displayName"), "followers": p["followers"],
                "bio": p.get("description", "")[:140], "topicPosts": acc["topics"][topic][1],
                "postsPerWeek": round(acc["posts"] / days * 7), "responders": acc["responders"],
                "samplePost": f"at://{acc['did']}/app.bsky.feed.post/{acc['topics'][topic][2][0]}" if acc["topics"][topic][2] else None,
            } for _, acc, p in lst],
        })

    # sibling neighbours among the new groups (same scene first), then rehome existing groups
    by_scene = defaultdict(list)
    for c in new_comms:
        by_scene[c["sceneId"]].append(c["communityId"])
    for c in new_comms:
        sib = [x for x in by_scene[c["sceneId"]] if x != c["communityId"]][:3]
        c["neighborCommunityIds"] = sib + [x for x in c["neighborCommunityIds"] if x not in sib]

    communities = list(bundle["communities"])
    rehomed = []
    for r in spec.get("rehome", []):
        c = by_id.get(r["communityId"])
        if not c or c["title"] != r["expectTitle"]:
            rehomed.append({"communityId": r["communityId"], "skipped": "title mismatch or missing"})
            continue
        s = scene_by_slug[r["scene"]]
        c.update(sceneId=s["sceneId"], sceneSlug=s["sceneSlug"], sceneTitle=s["sceneTitle"], macroCategory=s["macroCategory"])
        # so everyday words find the group while the new group for them is still too thin to build
        extra = [t for t in r.get("addSearchTerms", []) if t not in c.get("searchTerms", [])]
        c["searchTerms"] = list(c.get("searchTerms", [])) + extra
        rehomed.append({"communityId": c["communityId"], "title": c["title"], "scene": s["sceneTitle"]})

    communities.extend(new_comms)
    used_scene_ids = {c["sceneId"] for c in communities}
    for s in scene_by_slug.values():
        if s["sceneId"] not in used_scene_ids:
            continue
        in_scene = [c for c in communities if c["sceneId"] == s["sceneId"]]
        in_scene.sort(key=lambda c: (c["communityId"] < COMMUNITY_ID_BASE, -c["eligibleCount"]))
        scenes_out.append({
            "sceneId": s["sceneId"], "sceneSlug": s["sceneSlug"], "sceneTitle": s["sceneTitle"],
            "macroCategory": s["macroCategory"], "symbolName": s["symbolName"],
            "cardCount": len(in_scene), "totalEligibleAccounts": sum(c["eligibleCount"] for c in in_scene),
            "topCommunityIds": [c["communityId"] for c in in_scene[:12]],
        })
    # scenes that lost groups to the rehome keep accurate counts
    for s in scenes_out:
        in_scene = [c for c in communities if c["sceneId"] == s["sceneId"]]
        s["cardCount"] = len(in_scene)
        s["totalEligibleAccounts"] = sum(c["eligibleCount"] for c in in_scene)
        s["topCommunityIds"] = [x for x in s["topCommunityIds"] if any(c["communityId"] == x for c in in_scene)] or [c["communityId"] for c in in_scene[:12]]
    scenes_out = [s for s in scenes_out if s["cardCount"] > 0]

    out = dict(bundle)
    out["catalogVersion"] = args.catalog_version
    out["generatedAt"] = dt.datetime.now(dt.timezone.utc).isoformat()
    out["scenes"] = scenes_out
    out["communities"] = communities
    out["totalScenes"] = len(scenes_out)
    out["totalCommunities"] = len(communities)
    warm = dict(bundle["warmStartIndex"])
    for c in new_comms:
        for m in c["members"]:
            warm.setdefault(m["did"], []).append([c["communityId"], m["rankScoreBps"]])
    out["warmStartIndex"] = warm
    args.out_bundle.write_text(json.dumps(out))

    pool_out = dict(pool)
    digest = hashlib.sha256(args.out_bundle.read_bytes()).hexdigest()[:8]
    pool_out["poolVersion"] = f"{pool['poolVersion']}+everyday_{digest}"
    pool_out["sourceCatalogVersion"] = args.catalog_version
    pool_out["generatedAt"] = out["generatedAt"]
    pool_out["communities"] = list(pool["communities"]) + pool_entries
    args.out_pool.write_text(json.dumps(pool_out))

    report = {
        "catalogVersion": args.catalog_version, "fromBundle": bundle["catalogVersion"],
        "window": [scan["from"], scan["to"], days], "gates": GATES,
        "newScenes": [s for s in scenes_out if s["sceneSlug"] in scene_by_slug],
        "rehomed": rehomed, "groups": report_groups,
    }
    args.report.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for gr in report_groups:
        if "skipped" in gr:
            print(f"SKIP {gr['key']}: {gr['skipped']}", file=sys.stderr)
        else:
            print(f"{gr['communityId']} {gr['title']}: {gr['members']} members, social {gr['socialCoherence']}bps, "
                  f"neighbors {[t for _, t in gr['neighbors']][:3]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
