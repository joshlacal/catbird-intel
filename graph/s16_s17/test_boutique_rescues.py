#!/usr/bin/env python3
"""Unit tests for boutique scene rescue eligibility and k>=3 list-owner Y3 screening."""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_s17 as B  # noqa: E402


def test_list_y3_keyword_classes_requires_k3_on_clean_opus_clusters() -> None:
    # Stray k=1 or k=2 politics/news/health/ethnicity list names on an Opus sensitivity == [] cluster are ignored
    hits_stray = B.list_y3_keyword_classes(
        a_pairs=[("news", 2), ("entertainment news", 1)],
        all_pairs=[("native plants/gardening", 1), ("australian survivor", 1), ("chronic illness", 2)],
        opus_classes=set(),
        strict_registered_only=False,
    )
    assert hits_stray == set()

    # Independent consensus (k >= 3) still triggers Y3 exclusion
    hits_consensus = B.list_y3_keyword_classes(
        a_pairs=[("us politics", 3)],
        all_pairs=[("breaking news", 4)],
        opus_classes=set(),
        strict_registered_only=False,
    )
    assert hits_consensus == {"politics", "news"}

    # Adult and likely_minors remain zero-tolerance even at k == 1
    hits_adult_minors = B.list_y3_keyword_classes(
        a_pairs=[("nsfw art", 1)],
        all_pairs=[("high school kids", 1)],
        opus_classes=set(),
        strict_registered_only=False,
    )
    assert hits_adult_minors == {"adult", "likely_minors"}

    # When Opus itself flagged sensitivity, k < 3 list keywords also remain active
    hits_opus_sens = B.list_y3_keyword_classes(
        a_pairs=[("news", 1)],
        all_pairs=[],
        opus_classes={"politics"},
        strict_registered_only=False,
    )
    assert hits_opus_sens == {"news"}


def test_boutique_eligibility_gates() -> None:
    assert B.MIN_BOUTIQUE_ELIG == 10
    assert B.is_boutique_eligible_card("topical_scene", "ok", "high", set(), False, "en") is True
    assert B.is_boutique_eligible_card("fandom", "ok", "high", set(), False, "multi") is True
    assert B.is_boutique_eligible_card("professional_or_academic", "good", "medium", set(), False, "en") is True

    # Reject poor fit, low confidence, Opus sensitivity, adult/junk/mixed types, or strict mode
    assert B.is_boutique_eligible_card("topical_scene", "poor", "high", set(), False, "en") is False
    assert B.is_boutique_eligible_card("topical_scene", "good", "low", set(), False, "en") is False
    assert B.is_boutique_eligible_card("topical_scene", "good", "high", {"politics"}, False, "en") is False
    assert B.is_boutique_eligible_card("adult_content", "good", "high", set(), False, "en") is False
    assert B.is_boutique_eligible_card("mixed_or_unclear", "good", "high", set(), False, "en") is False
    assert B.is_boutique_eligible_card("spam_or_commercial", "good", "high", set(), False, "en") is False
    assert B.is_boutique_eligible_card("topical_scene", "good", "high", set(), True, "en") is False
