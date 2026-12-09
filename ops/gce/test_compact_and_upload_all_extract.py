#!/usr/bin/env python3
"""Unit & integration tests for compact_and_upload_all_extract.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from compact_and_upload_all_extract import (
    LocalSourceFetcher,
    MigrationError,
    MigrationJournal,
    QuotaPaused,
    build_shard_plan,
    file_digests,
    parse_manifest_tsv,
    run_migration,
    summarize_plan,
)


class FakeDriveUploader:
    """In-memory + local-dir fake Drive API enforcing parent/name uniqueness & MD5 checks."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._next_id = 1
        self.folders: dict[tuple[str, str], str] = {}
        self.files: dict[tuple[str, str], dict] = {}
        self.upload_calls: list[str] = []

    def ensure_folder(self, parent_id: str, name: str) -> str:
        key = (parent_id, name)
        if key not in self.folders:
            fid = f"folder_{self._next_id}"
            self._next_id += 1
            self.folders[key] = fid
            (self.store_dir / fid).mkdir(parents=True, exist_ok=True)
        return self.folders[key]

    def upload_and_verify(
        self, parent_id: str, local_path: Path, expected_md5: str
    ) -> tuple[str, int]:
        key = (parent_id, local_path.name)
        size = local_path.stat().st_size
        actual_md5 = hashlib.md5(local_path.read_bytes()).hexdigest()
        if actual_md5 != expected_md5:
            raise MigrationError("Test caller passed wrong expected_md5")
        if key in self.files:
            ex = self.files[key]
            if ex["size"] == size and ex["md5"] == expected_md5:
                return ex["id"], 0
            raise MigrationError(f"Drive conflict on {local_path.name}")
        fid = f"file_{self._next_id}"
        self._next_id += 1
        dst = self.store_dir / parent_id / local_path.name
        shutil.copy2(local_path, dst)
        self.files[key] = {"id": fid, "size": size, "md5": expected_md5, "path": dst}
        self.upload_calls.append(local_path.name)
        return fid, size


def _write_sample_events(path: Path, seq_start: int, count: int) -> int:
    tbl = pa.table(
        {
            "source_id": pa.array(["gce_main"] * count, type=pa.string()),
            "seq": pa.array(list(range(seq_start, seq_start + count)), type=pa.uint64()),
            "time": pa.array([f"2026-10-19T20:00:{i % 60:02d}.000000Z" for i in range(count)], type=pa.string()),
            "did": pa.array([f"did:plc:user{i % 17:04d}" for i in range(count)], type=pa.string()),
            "collection": pa.array(["app.bsky.feed.like"] * count, type=pa.string()),
            "rkey": pa.array([f"3m{seq_start + i:010d}" for i in range(count)], type=pa.string()),
        }
    )
    pq.write_table(tbl, path, compression="zstd")
    return path.stat().st_size


def _write_sample_posts(path: Path, seq_start: int, count: int) -> int:
    tbl = pa.table(
        {
            "source_id": pa.array(["gce_main"] * count, type=pa.string()),
            "seq": pa.array(list(range(seq_start, seq_start + count)), type=pa.uint64()),
            "time": pa.array([f"2026-10-19T21:00:{i % 60:02d}.000000Z" for i in range(count)], type=pa.string()),
            "did": pa.array([f"did:plc:author{i % 13:04d}" for i in range(count)], type=pa.string()),
            "rkey": pa.array([f"3p{seq_start + i:010d}" for i in range(count)], type=pa.string()),
            "text": pa.array([f"hello bluesky post {seq_start + i}" for i in range(count)], type=pa.string()),
        }
    )
    pq.write_table(tbl, path, compression="zstd")
    return path.stat().st_size


class CompactAndUploadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="catbird_compact_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build_fixture(self) -> tuple[Path, Path]:
        src_root = self.tmp / "gcs_mirror"
        ev_dir = src_root / "derived/all-extract-20261024/v2-drive-1/events"
        po_dir = src_root / "derived/all-extract-20261024/v2-gcs-b9/events"
        ev_dir.mkdir(parents=True)
        po_dir.mkdir(parents=True)

        rows = ["path\tbytes\trows"]
        for i, (seg, cnt) in enumerate([(0, 400), (1, 500), (2, 450)]):
            h = hashlib.sha256(f"ev-{i}".encode()).hexdigest()
            fn = f"events-{seg:06d}-{seg:06d}-00-{h}.parquet"
            sz = _write_sample_events(ev_dir / fn, 1000 * i + 1, cnt)
            rows.append(f"/all/v2-drive-1/events/{fn}\t{sz}\t{cnt}")

        for i, (seg, cnt) in enumerate([(0, 200), (1, 250)]):
            h = hashlib.sha256(f"po-{i}".encode()).hexdigest()
            fn = f"posts-{seg:06d}-{seg:06d}-00-{h}.parquet"
            sz = _write_sample_posts(po_dir / fn, 50000 + 1000 * i, cnt)
            rows.append(f"/posts/v2-gcs-b9/events/{fn}\t{sz}\t{cnt}")

        manifest = self.tmp / "manifest.tsv"
        manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return src_root, manifest

    def test_end_to_end_compaction_and_completeness_receipt(self) -> None:
        src_root, manifest = self._build_fixture()
        sources = parse_manifest_tsv(manifest)
        self.assertEqual(len(sources), 5)
        # Verify virtual /all and /posts stripped properly
        self.assertTrue(all(s.gcs_object.startswith("derived/all-extract-20261024/v2-") for s in sources))

        # Pack into 2 events shards + 1 posts shard
        ev_sz = sources[0].expected_bytes
        plans = build_shard_plan(sources, target_shard_bytes=int(ev_sz * 2.2))
        self.assertEqual(len([p for p in plans if p.table == "events"]), 2)
        self.assertEqual(len([p for p in plans if p.table == "posts"]), 1)

        fake_drive = FakeDriveUploader(self.tmp / "drive")
        journal = MigrationJournal(self.tmp / "work/state.sqlite")
        try:
            res = run_migration(
                plans=plans,
                fetcher=LocalSourceFetcher(src_root),
                uploader=fake_drive,
                journal=journal,
                work_dir=self.tmp / "work",
                daily_byte_cap=100_000_000,
                download_workers=2,
            )
            self.assertEqual(res["status"], "complete")
            fr = res["final_receipt"]
            self.assertTrue(fr["safe_to_delete_gcs_prefix"])
            self.assertEqual(fr["source_files_verified"], 5)
            self.assertEqual(fr["output_rows_verified"], 400 + 500 + 450 + 200 + 250)
            # Re-read compacted_manifest.parquet and check shard stats
            mpq = pq.read_table(self.tmp / "work/compacted_manifest.parquet")
            self.assertEqual(mpq.num_rows, 3)
            self.assertEqual(sum(mpq["rows"].to_pylist()), 1800)

            # Re-running is 100% idempotent (0 new uploads)
            before_uploads = len(fake_drive.upload_calls)
            res2 = run_migration(
                plans=plans,
                fetcher=LocalSourceFetcher(src_root),
                uploader=fake_drive,
                journal=journal,
                work_dir=self.tmp / "work",
                daily_byte_cap=100_000_000,
            )
            self.assertEqual(res2["shards_processed_this_run"], 0)
            self.assertEqual(len(fake_drive.upload_calls), before_uploads)
        finally:
            journal.close()

    def test_rolling_24h_quota_pause_and_wave2_resume(self) -> None:
        src_root, manifest = self._build_fixture()
        sources = parse_manifest_tsv(manifest)
        # Put each source file into its own shard so we have 5 shards
        plans = build_shard_plan(sources, target_shard_bytes=1)
        self.assertEqual(len(plans), 5)

        fake_now = [1_800_000_000.0]
        fake_drive = FakeDriveUploader(self.tmp / "drive_q")
        journal = MigrationJournal(self.tmp / "work_q/state.sqlite", clock=lambda: fake_now[0])
        try:
            # Cap allows ~2 shards in Wave 1
            cap = plans[0].expected_input_bytes + plans[1].expected_input_bytes + 500
            with self.assertRaises(QuotaPaused) as ctx:
                run_migration(
                    plans=plans,
                    fetcher=LocalSourceFetcher(src_root),
                    uploader=fake_drive,
                    journal=journal,
                    work_dir=self.tmp / "work_q",
                    daily_byte_cap=cap,
                )
            self.assertGreaterEqual(len(journal.completed_shards()), 1)
            self.assertLess(len(journal.completed_shards()), 5)
            # Final receipt MUST NOT exist yet
            self.assertFalse((self.tmp / "work_q/migration-complete-receipt.json").exists())

            # Advance clock past 24h window -> Wave 2 finishes cleanly
            fake_now[0] = ctx.exception.resume_at_epoch + 10.0
            res = run_migration(
                plans=plans,
                fetcher=LocalSourceFetcher(src_root),
                uploader=fake_drive,
                journal=journal,
                work_dir=self.tmp / "work_q",
                daily_byte_cap=100_000_000,
            )
            self.assertEqual(res["status"], "complete")
            self.assertEqual(res["shards_verified"], 5)
        finally:
            journal.close()

    def test_row_mismatch_fails_hard_before_upload(self) -> None:
        src_root, manifest = self._build_fixture()
        # Corrupt expected_rows in manifest.tsv
        txt = manifest.read_text().replace("\t400\n", "\t999\n", 1)
        manifest.write_text(txt, encoding="utf-8")
        sources = parse_manifest_tsv(manifest)
        plans = build_shard_plan(sources, target_shard_bytes=10_000_000)

        fake_drive = FakeDriveUploader(self.tmp / "drive_bad")
        journal = MigrationJournal(self.tmp / "work_bad/state.sqlite")
        try:
            with self.assertRaises(MigrationError):
                run_migration(
                    plans=plans,
                    fetcher=LocalSourceFetcher(src_root),
                    uploader=fake_drive,
                    journal=journal,
                    work_dir=self.tmp / "work_bad",
                )
            self.assertEqual(len(fake_drive.upload_calls), 0)
        finally:
            journal.close()

    def test_drive_md5_conflict_refused_without_overwrite(self) -> None:
        src_root, manifest = self._build_fixture()
        sources = parse_manifest_tsv(manifest)
        plans = build_shard_plan(sources, target_shard_bytes=10_000_000)

        fake_drive = FakeDriveUploader(self.tmp / "drive_conflict")
        root_id = fake_drive.ensure_folder("root", "catbird-all-extract-20261024")
        events_id = fake_drive.ensure_folder(root_id, "events")
        # Plant a conflicting existing Drive file with the same filename but wrong MD5
        fake_drive.files[(events_id, plans[0].filename)] = {
            "id": "file_planted",
            "size": 123,
            "md5": "0" * 32,
            "path": self.tmp / "planted",
        }
        journal = MigrationJournal(self.tmp / "work_conflict/state.sqlite")
        try:
            with self.assertRaises(MigrationError):
                run_migration(
                    plans=plans,
                    fetcher=LocalSourceFetcher(src_root),
                    uploader=fake_drive,
                    journal=journal,
                    work_dir=self.tmp / "work_conflict",
                )
            self.assertEqual(len(journal.completed_shards()), 0)
        finally:
            journal.close()

    def test_periodic_sqlite_checkpoint_snapshot_survives_preemption(self) -> None:
        src_root, manifest = self._build_fixture()
        sources = parse_manifest_tsv(manifest)
        plans = build_shard_plan(sources, target_shard_bytes=1)  # 5 shards

        fake_drive = FakeDriveUploader(self.tmp / "drive_ck")
        journal = MigrationJournal(self.tmp / "work_ck/state.sqlite")
        snapshots: list[tuple[int, int]] = []

        def on_ck(snap_path: Path) -> None:
            # Verify each periodic snapshot is an independent readable SQLite DB
            ck_j = MigrationJournal(snap_path)
            try:
                completed = len(ck_j.completed_shards())
                rolling, _ = ck_j.rolling_24h_bytes()
                snapshots.append((completed, rolling))
            finally:
                ck_j.close()

        try:
            res = run_migration(
                plans=plans,
                fetcher=LocalSourceFetcher(src_root),
                uploader=fake_drive,
                journal=journal,
                work_dir=self.tmp / "work_ck",
                daily_byte_cap=100_000_000,
                checkpoint_every_shards=2,
                on_checkpoint=on_ck,
            )
            self.assertEqual(res["status"], "complete")
            # Fired at shard 2, shard 4, and final flush at shard 5
            self.assertEqual([c for c, _ in snapshots], [2, 4, 5])
            self.assertTrue(all(b > 0 for _, b in snapshots))
        finally:
            journal.close()


if __name__ == "__main__":
    unittest.main()
