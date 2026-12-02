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


def test_relative_inputs_seed_an_independent_cache(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    in_rel = pathlib.Path("rel_inputs")
    out_rel = pathlib.Path("rel_outputs")
    (in_rel / "cache").mkdir(parents=True)
    (in_rel / "cache/a_lists_sample.json").write_text('{"ok": true}')
    (out_rel / "cache").mkdir(parents=True)
    # Plant a dangling relative symlink simulating a broken prior run
    (out_rel / "cache/a_lists_sample.json").symlink_to(pathlib.Path("rel_inputs/cache/a_lists_sample.json"))
    assert not (out_rel / "cache/a_lists_sample.json").exists()
    older_source = tmp_path / "old-cache.json"
    older_source.write_text('{"previous": true}')
    (out_rel / "cache/other.json").symlink_to(older_source)

    in_abs, out_abs, cache_abs = B.prepare_inputs_cache(in_rel, out_rel)
    assert in_abs.is_absolute() and out_abs.is_absolute()
    copied = cache_abs / "a_lists_sample.json"
    assert copied.is_file() and not copied.is_symlink()
    assert copied.read_text() == '{"ok": true}'
    previous_cache = cache_abs / "other.json"
    assert previous_cache.is_file() and not previous_cache.is_symlink()
    previous_cache.write_text('{"local": true}')
    assert older_source.read_text() == '{"previous": true}'
    copied.write_text('{"recomputed": true}')
    B.prepare_inputs_cache(in_rel, out_rel)
    assert copied.read_text() == '{"recomputed": true}'
    assert (in_rel / "cache/a_lists_sample.json").read_text() == '{"ok": true}'


def test_serving_export_keeps_in_place_audit_rows_stable(tmp_path: pathlib.Path) -> None:
    import numpy as np

    # A rerun of an in-place build starts with the original audit rows.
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
    audit_path = inplace_dir / "card_centroids.npz"
    np.savez(audit_path, **base_npz)
    audit_bytes = audit_path.read_bytes()
    augmented = B.augment_card_centroids_npz(
        base_npz,
        [101, 4155],
        cp_canon=rng.standard_normal((2, 256)).astype(np.float32),
        cf_canon=rng.standard_normal((2, 256)).astype(np.float32),
        ct_canon=rng.standard_normal((2, 256)).astype(np.float32),
        cohp_canon=np.array([0.70, 0.82], dtype=np.float32),
        coht_canon=np.array([0.60, 0.68], dtype=np.float32),
    )
    B.write_serving_card_centroids(inplace_dir, augmented)
    assert audit_path.read_bytes() == audit_bytes
    with np.load(inplace_dir / "card_centroids_serving.npz") as reloaded:
        assert reloaded["cids"].tolist() == [101, 4155]
        assert reloaded["coh_posts"].shape == (2,)

    B.write_serving_card_centroids(inplace_dir, base_npz)
    assert audit_path.read_bytes() == audit_bytes
    with np.load(inplace_dir / "card_centroids_serving.npz") as reloaded:
        assert reloaded["cids"].tolist() == [101]


def test_augmentation_does_not_extend_equal_width_global_vectors() -> None:
    import numpy as np

    source = {
        "cids": np.arange(256, dtype=np.int32),
        "mu_posts": np.arange(256, dtype=np.float32),
        "cent_posts": np.zeros((256, 256), dtype=np.float32),
    }
    centroids = np.ones((1, 256), dtype=np.float32)
    augmented = B.augment_card_centroids_npz(
        source, [4155], cp_canon=centroids, cf_canon=centroids, ct_canon=centroids,
    )
    assert augmented["cent_posts"].shape == (257, 256)
    np.testing.assert_array_equal(augmented["mu_posts"], source["mu_posts"])


def test_serving_centroid_lookup_prefers_current_build(tmp_path: pathlib.Path, monkeypatch) -> None:
    import build_intel_serving_v2 as serving

    current = tmp_path / "current"
    default = tmp_path / "default"
    current.mkdir()
    default.mkdir()
    monkeypatch.setattr(serving, "S17_DIR", current)
    monkeypatch.setattr(serving, "S17_SIGNALS_DIR", default)

    default_export = default / "card_centroids_serving.npz"
    default_export.touch()
    assert serving.resolve_card_centroids_file() == default_export
    legacy_current = current / "card_centroids.npz"
    legacy_current.touch()
    assert serving.resolve_card_centroids_file() == legacy_current
    current_export = current / "card_centroids_serving.npz"
    current_export.touch()
    assert serving.resolve_card_centroids_file() == current_export
