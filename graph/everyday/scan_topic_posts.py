"""Stage 1 of the everyday-interest groups: count, per account, the posts that match each topic.

Reads the nightly export's posts.parquet for a range of days and writes one row per account with
its totals (posts, top-level posts, replies, links, images, spam/politics/bait means) and, per
topic in the spec, the number of matching posts and up to three matching top-level post rkeys.
It also counts, per account, the distinct other accounts that replied to or quoted it, which the
selector uses as "people actually talk to this account".

Only pyarrow and numpy are needed (same as the onboarding signals job).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

POST_COLUMNS = [
    "did", "rkey", "is_deleted", "created_at", "text", "langs", "reply_parent", "quote_uri",
    "embed_type", "image_count", "external_uri", "spam", "politicalness", "engagement_bait",
]
SAMPLES_PER_TOPIC = 3


def compile_union(patterns: list[str]) -> str | None:
    if not patterns:
        return None
    return "(?i)(?:" + "|".join(f"(?:{p})" for p in patterns) + ")"


def day_dirs(root: pathlib.Path, start: str, end: str) -> list[pathlib.Path]:
    out = []
    d = dt.date.fromisoformat(start)
    last = dt.date.fromisoformat(end)
    while d <= last:
        p = root / d.isoformat() / "posts.parquet"
        if p.exists():
            out.append(p)
        d += dt.timedelta(days=1)
    return out


def owner_did(col: pa.ChunkedArray) -> pa.ChunkedArray:
    return pc.struct_field(pc.extract_regex(col, r"^at://(?P<did>did:[^/]+)/"), [0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-root", type=pathlib.Path, required=True)
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--spec", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)

    spec = json.loads(args.spec.read_text())
    topics = [g["key"] for g in spec["groups"]]
    inc = {g["key"]: compile_union(g["include"]) for g in spec["groups"]}
    glob = spec.get("globalExclude", [])
    exc = {g["key"]: compile_union(g.get("exclude", []) + glob) for g in spec["groups"]}

    files = day_dirs(args.export_root, args.start, args.end)
    if not files:
        print("no posts.parquet in range", file=sys.stderr)
        return 1

    totals: dict[str, np.ndarray] = {}
    # columns: posts, top, replies, links, images, spam_sum, pol_sum, bait_sum, en
    NT = 9
    hits: dict[str, dict[str, int]] = {t: defaultdict(int) for t in topics}
    hits_top: dict[str, dict[str, int]] = {t: defaultdict(int) for t in topics}
    samples: dict[str, dict[str, list[tuple[str, int, str]]]] = {t: defaultdict(list) for t in topics}
    responders: dict[str, set[str]] = defaultdict(set)
    link_domains: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for f in files:
        t = pq.read_table(f, columns=POST_COLUMNS)
        t = t.filter(pc.equal(t["is_deleted"], 0))
        dids = t["did"].to_numpy(zero_copy_only=False)
        is_top = pc.is_null(t["reply_parent"]).to_numpy(zero_copy_only=False) | (
            pc.equal(t["reply_parent"], "").fill_null(True).to_numpy(zero_copy_only=False))
        ext = t["external_uri"].fill_null("")
        has_link = pc.not_equal(ext, "").to_numpy(zero_copy_only=False)
        has_img = pc.greater(t["image_count"].fill_null(0), 0).to_numpy(zero_copy_only=False)
        spam = t["spam"].fill_null(0).to_numpy(zero_copy_only=False)
        pol = t["politicalness"].fill_null(0).to_numpy(zero_copy_only=False)
        bait = t["engagement_bait"].fill_null(0).to_numpy(zero_copy_only=False)
        # English (or untagged) posts; the topic patterns are English.
        flat = pc.list_flatten(t["langs"])
        parents = pc.list_parent_indices(t["langs"])
        en_rows = np.zeros(len(t), dtype=bool)
        en_mask = pc.starts_with(flat, "en").to_numpy(zero_copy_only=False)
        en_rows[parents.to_numpy()[en_mask]] = True
        no_lang = pc.list_value_length(t["langs"]).fill_null(0).to_numpy(zero_copy_only=False) == 0
        en_rows |= no_lang

        # per-account totals
        uniq, inv = np.unique(dids, return_inverse=True)
        agg = np.zeros((len(uniq), NT))
        np.add.at(agg[:, 0], inv, 1)
        np.add.at(agg[:, 1], inv, is_top)
        np.add.at(agg[:, 2], inv, ~is_top)
        np.add.at(agg[:, 3], inv, has_link & is_top)
        np.add.at(agg[:, 4], inv, has_img)
        np.add.at(agg[:, 5], inv, spam)
        np.add.at(agg[:, 6], inv, pol)
        np.add.at(agg[:, 7], inv, bait)
        np.add.at(agg[:, 8], inv, en_rows)
        for i, d in enumerate(uniq):
            row = totals.get(d)
            if row is None:
                totals[d] = agg[i].copy()
            else:
                row += agg[i]

        # link domains for top-level link posts (single-site link feeds)
        dom = pc.struct_field(pc.extract_regex(ext, r"^https?://(?:www\.)?(?P<h>[^/:?#]+)"), [0]).to_numpy(zero_copy_only=False)
        for i in np.nonzero(has_link & is_top)[0]:
            if dom[i]:
                link_domains[dids[i]][dom[i]] += 1

        # responders: distinct other accounts replying to / quoting an account
        for col in ("reply_parent", "quote_uri"):
            own = owner_did(t[col].fill_null("")).to_numpy(zero_copy_only=False)
            for i in np.nonzero(own != None)[0]:  # noqa: E711
                o = own[i]
                if o and o != dids[i]:
                    responders[o].add(dids[i])

        text = t["text"].fill_null("")
        rkeys = t["rkey"].to_numpy(zero_copy_only=False)
        created = t["created_at"].cast(pa.string()).to_numpy(zero_copy_only=False)
        for topic in topics:
            m = pc.match_substring_regex(text, inc[topic])
            if exc[topic]:
                m = pc.and_(m, pc.invert(pc.match_substring_regex(text, exc[topic])))
            idx = np.nonzero(m.to_numpy(zero_copy_only=False))[0]
            for i in idx:
                d = dids[i]
                hits[topic][d] += 1
                if is_top[i]:
                    hits_top[topic][d] += 1
                    s = samples[topic][d]
                    s.append((rkeys[i], int(has_img[i]), created[i]))
                    if len(s) > 12:
                        s.sort(key=lambda x: (x[1], x[2]), reverse=True)
                        del s[SAMPLES_PER_TOPIC * 2:]
        print(f"{f.parent.name}: {len(t):,} posts", file=sys.stderr)

    # assemble
    rows = []
    for d, tot in totals.items():
        doms = link_domains.get(d)
        top_dom = max(doms.values()) if doms else 0
        n_links = int(sum(doms.values())) if doms else 0
        per = {}
        for topic in topics:
            h = hits[topic].get(d, 0)
            if h:
                s = sorted(samples[topic].get(d, []), key=lambda x: (x[1], x[2]), reverse=True)
                per[topic] = [h, hits_top[topic].get(d, 0), [r for r, _, _ in s[:SAMPLES_PER_TOPIC]]]
        if not per:
            continue
        rows.append({
            "did": d,
            "posts": int(tot[0]), "top": int(tot[1]), "replies": int(tot[2]), "links": int(tot[3]),
            "images": int(tot[4]), "spam": float(tot[5] / tot[0]), "pol": float(tot[6] / tot[0]),
            "bait": float(tot[7] / tot[0]), "en": float(tot[8] / tot[0]),
            "linkTopDomain": int(top_dom), "linkPosts": n_links,
            "responders": len(responders.get(d, ())),
            "topics": per,
        })
    days = len(files)
    out = {"from": args.start, "to": args.end, "days": days, "spec": spec["specVersion"], "accounts": rows}
    args.out.write_text(json.dumps(out))
    print(f"{len(rows):,} accounts with any topic hit over {days} days -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
