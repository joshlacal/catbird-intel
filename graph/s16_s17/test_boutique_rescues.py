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


def test_augment_card_centroids_npz_preserves_all_arrays_and_survives_reload(tmp_path: pathlib.Path) -> None:
    import numpy as np

    rng = np.random.default_rng(42)
    source = {
        "cids": np.array([101, 202], dtype=np.int32),
        "mu_fused": rng.standard_normal(256).astype(np.float32),
        "mu_posts": rng.standard_normal(256).astype(np.float32),
        "mu_text_posts": rng.standard_normal(256).astype(np.float32),
        "mu_t1": rng.standard_normal(256).astype(np.float32),
        "cent_fused": rng.standard_normal((2, 256)).astype(np.float32),
        "cent_posts": rng.standard_normal((2, 256)).astype(np.float32),
        "cent_text_posts": rng.standard_normal((2, 256)).astype(np.float32),
        "cent_t1": rng.standard_normal((2, 256)).astype(np.float32),
        "coh_fused": np.array([0.71, 0.68], dtype=np.float32),
        "coh_posts": np.array([0.74, 0.69], dtype=np.float32),
        "coh_t1": np.array([0.62, 0.59], dtype=np.float32),
        "extra_per_comm_flag": np.array([1, 0], dtype=np.int8),
    }

    canon_cids = [101, 4155, 1639]
    cp = rng.standard_normal((3, 256)).astype(np.float32)
    cf = rng.standard_normal((3, 256)).astype(np.float32)
    ct = rng.standard_normal((3, 256)).astype(np.float32)
    ctext = rng.standard_normal((3, 256)).astype(np.float32)
    cohp = np.array([0.75, 0.81, 0.77], dtype=np.float32)
    cohf = np.array([0.72, 0.79, 0.74], dtype=np.float32)
    coht = np.array([0.63, 0.66, 0.64], dtype=np.float32)

    augmented = B.augment_card_centroids_npz(
        source,
        canon_cids,
        cp_canon=cp,
        cf_canon=cf,
        ct_canon=ct,
        ctext_canon=ctext,
        cohp_canon=cohp,
        cohf_canon=cohf,
        coht_canon=coht,
    )

    out_npz = tmp_path / "card_centroids.npz"
    np.savez(out_npz, **augmented)

    # Simulate build_s17.py & hydrate_author_feeds.py reloading the written card_centroids.npz
    reloaded = np.load(out_npz)
    assert set(reloaded.files) == set(source.keys())
    assert reloaded["cids"].tolist() == [101, 202, 4155, 1639]
    for vec_key in ("cent_posts", "cent_fused", "cent_t1", "cent_text_posts"):
        assert reloaded[vec_key].shape == (4, 256)
        assert reloaded[vec_key].dtype == np.float32
        np.testing.assert_allclose(reloaded[vec_key][:2], source[vec_key])
    np.testing.assert_allclose(reloaded["cent_posts"][2:], cp[1:])
    np.testing.assert_allclose(reloaded["cent_text_posts"][2:], ctext[1:])

    for coh_key in ("coh_posts", "coh_fused", "coh_t1"):
        assert reloaded[coh_key].shape == (4,)
        assert reloaded[coh_key].dtype == np.float32
    np.testing.assert_allclose(reloaded["coh_posts"], np.array([0.74, 0.69, 0.81, 0.77], dtype=np.float32))
    np.testing.assert_allclose(reloaded["coh_t1"], np.array([0.62, 0.59, 0.66, 0.64], dtype=np.float32))

    # Global mean vectors untouched
    for mu_key in ("mu_posts", "mu_fused", "mu_text_posts", "mu_t1"):
        np.testing.assert_array_equal(reloaded[mu_key], source[mu_key])

    # Unknown per-community arrays padded cleanly without length mismatch
    assert reloaded["extra_per_comm_flag"].tolist() == [1, 0, 0, 0]

    #Exact reload loop used in build_s17.py lines 1170-1172 succeeds without KeyError
    card_coh_map = {
        int(ci): (round(float(cp_v), 4), round(float(ct_v), 4))
        for ci, cp_v, ct_v in zip(
            reloaded["cids"].tolist(),
            reloaded["coh_posts"].tolist(),
            reloaded["coh_t1"].tolist(),
        )
    }
    assert card_coh_map[4155] == (0.81, 0.66)
    assert card_coh_map[1639] == (0.77, 0.64)


def test_inplace_persist_centroids_and_relative_cache_symlinks(tmp_path: pathlib.Path, monkeypatch) -> None:
    import numpy as np

    # 1. Relative --inputs-dir and --out resolve cache symlinks cleanly and heal broken relative links
    monkeypatch.chdir(tmp_path)
    in_rel = pathlib.Path("rel_inputs")
    out_rel = pathlib.Path("rel_outputs")
    (in_rel / "cache").mkdir(parents=True)
    (in_rel / "cache/a_lists_sample.json").write_text('{"ok": true}')
    (out_rel / "cache").mkdir(parents=True)
    # Plant a dangling relative symlink simulating a broken prior run
    (out_rel / "cache/a_lists_sample.json").symlink_to(pathlib.Path("rel_inputs/cache/a_lists_sample.json"))
    assert not (out_rel / "cache/a_lists_sample.json").exists()

    in_abs, out_abs, cache_abs = B.link_inputs_cache(in_rel, out_rel)
    assert in_abs.is_absolute() and out_abs.is_absolute()
    linked = cache_abs / "a_lists_sample.json"
    assert linked.is_symlink() and linked.exists()
    assert linked.read_text() == '{"ok": true}'
    # Rerunning is idempotent (no FileExistsError)
    B.link_inputs_cache(in_rel, out_rel)

    # 2. In-place build (out_dir == inputs_dir) persists rescued centroids to card_centroids.npz
    inplace_dir = tmp_path / "inplace"
    inplace_dir.mkdir()
    rng = np.random.default_rng(7)
    base_npz = {
        "cids": np.array([101], dtype=np.int32),
        "mu_posts": rng.standard_normal(256).astype(np.float32),
        "cent_posts": rng.standard_normal((1, 256)).astype(np.float32),
        "cent_fused": rng.standard_normal((1, 256)).astype(np.float32),
        "cent_t1": rng.standard_normal((1, 256)).astype(np.float32),
        "coh_posts": np.array([0.70], dtype=np.float32),
        "coh_t1": np.array([0.60], dtype=np.float32),
    }
    np.savez(inplace_dir / "card_centroids.npz", **base_npz)

    wrote = B.persist_card_centroids_npz(
        inplace_dir,
        inplace_dir,
        base_npz,
        [101, 4155],
        cp_canon=rng.standard_normal((2, 256)).astype(np.float32),
        cf_canon=rng.standard_normal((2, 256)).astype(np.float32),
        ct_canon=rng.standard_normal((2, 256)).astype(np.float32),
        cohp_canon=np.array([0.70, 0.82], dtype=np.float32),
        coht_canon=np.array([0.60, 0.68], dtype=np.float32),
    )
    assert wrote is True
    reloaded = np.load(inplace_dir / "card_centroids.npz")
    assert reloaded["cids"].tolist() == [101, 4155]
    assert reloaded["coh_posts"].shape == (2,)
