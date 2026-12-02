"""Unanswered link-feed screen for the onboarding signals file (build_onboarding_signals.py).

The starting lineup is followed on the viewer's behalf, so it should hold accounts people in the
scene talk to. This screen catches BOTH:
  1. Single-site link feeds (`>= 6` original posts, `>= 60%` linked, `>= 60%` to a single host,
     `< 0.08` distinct responders/post), AND
  2. Multi-domain / shortener link dumps (`>= 6` original posts, `>= 68%` carrying external or
     facet links across any mix of domains or URL shorteners, `< 0.08` distinct responders/post):
     newsletter/affiliate aggregators, RSS mirrors, shortener auto-posters (buff.ly, dlvr.it,
     bit.ly, ift.tt, trib.al) and paper/news alert bots.

`feed_screen.unattended_feed_reason` covers a similar class from the catalog's producer-quality
window, but that window holds fewer than 30 posts for about 89% of served accounts, so it abstains
for nearly everyone. This screen reads the 14-day export window instead (link per original post,
and replies and quotes from other accounts).

The export posts table has no likes, so "answered" means replies and quotes from distinct other
accounts. An account with fewer than MIN_TOP_LEVEL original posts is never flagged here.
"""
from __future__ import annotations

from collections.abc import Sequence
import re

import numpy as np

REASON = "unanswered_link_feed"

# Enough of the account's own original (non-reply, non-quote) posts in the window to judge it.
MIN_TOP_LEVEL = 6
# Share of original posts carrying a link (embed card or link facet) for multi-domain link dumps.
MIN_LINK_SHARE = 0.68
# Share of original posts carrying a link when concentrated on a single host or URL shortener.
MIN_SINGLE_DOMAIN_LINK_SHARE = 0.60
# Share of linked posts pointing at the single most common site for the single-domain branch.
MIN_TOP_DOMAIN_SHARE = 0.60
# Distinct other accounts replying to or quoting the account, per original post in the window.
MAX_RESPONDERS_PER_POST = 0.08

SHORTENER_HOSTS = frozenset({
    "bit.ly",
    "buff.ly",
    "dlvr.it",
    "goo.gl",
    "ift.tt",
    "is.gd",
    "lnkd.in",
    "ow.ly",
    "rb.gy",
    "shorturl.at",
    "t.co",
    " tinyurl.com".strip(),
    "trib.al",
    "utm.io",
})

_HOST = re.compile(r"^[a-z][a-z0-9+.-]*://(?:[^/?#@]*@)?([^/?#:]+)", re.IGNORECASE)


def link_host(url: str | None) -> str:
    """Lower-case host of a URL without a leading "www.", or "" when there is none."""
    if not url:
        return ""
    m = _HOST.match(url.strip())
    if not m:
        return ""
    host = m.group(1).lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def link_feed_mask(
    top_level: np.ndarray,
    linked: np.ndarray,
    top_domain: np.ndarray,
    responders: np.ndarray,
    top_hosts: Sequence[str] | None = None,
) -> np.ndarray:
    """Element-wise: True where the account is an unanswered single-site or multi-domain link feed.

    top_level  own original (non-reply, non-quote) posts in the window
    linked     how many of those carry an external/facet link
    top_domain how many of the linked ones point at the most common host
    responders distinct other accounts that replied to or quoted the account in the window
    top_hosts  optional host string for each account's most common linked domain
    """
    top = np.asarray(top_level, dtype=np.float64)
    linked = np.asarray(linked, dtype=np.float64)
    top_domain = np.asarray(top_domain, dtype=np.float64)
    responders = np.asarray(responders, dtype=np.float64)

    unanswered = (top >= MIN_TOP_LEVEL) & (linked > 0) & (responders < MAX_RESPONDERS_PER_POST * top)
    multi_domain = linked >= MIN_LINK_SHARE * top
    single_domain = (linked >= MIN_SINGLE_DOMAIN_LINK_SHARE * top) & (top_domain >= MIN_TOP_DOMAIN_SHARE * linked)
    if top_hosts is not None:
        is_shortener = np.fromiter((h in SHORTENER_HOSTS for h in top_hosts), dtype=bool, count=len(top))
        single_domain = single_domain | ((linked >= MIN_SINGLE_DOMAIN_LINK_SHARE * top) & is_shortener)
    return unanswered & (multi_domain | single_domain)
