#!/usr/bin/env python3
"""Compact GCS derived/all-extract-20261024/ tiny Parquet files into ~1 GiB ZSTD shards
and upload them to Google Drive with 750 GB/24h rolling quota pacing, sha256/md5
verification receipts, and Spot-VM preemption checkpointing.

Design invariants:
  1. Never merges different schemas: `events` (17 cols) and `posts` (21 cols) are
     compacted into separate shard series (`events/` and `posts/`).
  2. Strips the virtual `/all/` and `/posts/` mount prefixes recorded in manifest.tsv
     so every row resolves to its actual GCS object under
     `derived/all-extract-20261024/<worker>/events/<filename>`.
  3. Sorts inputs deterministically by (table, seg_start, seg_end, part_idx, filename)
     so every ~1 GiB output shard covers a contiguous segment/seq range with tight
     Parquet row-group + page-index statistics for ClickHouse pruning.
  4. Hard row-count + schema verification before upload: refuses to upload any shard
     whose output row count differs from sum(input manifest rows) or whose schema
     drifts from the first file in the shard.
  5. Durable SQLite rolling 24h byte ledger capped at 730 GB (~679.9 GiB) by default,
     leaving 20 GB/24h headroom under Google Drive's 750 GB/24h hard limit for
     netcup's nightly hot-export (~1.86 GB/day). On cap hit, checkpoints state to
     GCS and exits 0 (clean pause for Wave 2 after 24h window decay).
  6. Every uploaded shard is verified via Drive API `size` + `md5Checksum` +
     `trashed == false` + `parent` before writing its receipt and releasing local
     scratch space.
  7. Emits `migration-complete-receipt.json` + `compacted_manifest.parquet` ONLY when
     100% of planned shards, 100% of source files, and 100% of rows are verified on
     Drive — serving as the mandatory cryptographic gate before GCS deletion.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import sys
import tarfile
import threading
import time
from typing import Callable, Iterable, Protocol
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_BUCKET = "catbird-436600-jetstream-buffer-20261020"
DEFAULT_GCS_PREFIX = "derived/all-extract-20261024"
DEFAULT_TARGET_SHARD_BYTES = 1024 * 1024 * 1024  # 1.0 GiB input budget per shard
DEFAULT_DAILY_BYTE_CAP = 730_000_000_000  # 730 GB (20 GB headroom under 750 GB/24h Drive cap)
DRIVE_WINDOW_SECONDS = 86_400
DRIVE_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB (multiple of 256 KiB)
DEFAULT_DRIVE_ROOT_NAME = "catbird-all-extract-20261024"
ROW_GROUP_ROWS = {"events": 1_000_000, "posts": 250_000}

# Filename format: (events|posts)-000000-000001-00-<sha256>.parquet
FILENAME_RE = re.compile(
    r"^(events|posts)-(\d+)-(\d+)-(\d+)-([0-9a-f]{64})\.parquet$"
)
MANIFEST_PATH_RE = re.compile(
    r"^/(?:all|posts)/([^/]+)/events/((?:events|posts)-\d+-\d+-\d+-[0-9a-f]{64}\.parquet)$"
)


class MigrationError(RuntimeError):
    """Hard invariant violation — stop immediately without advancing state."""


class QuotaPaused(Exception):
    """Rolling 24h Drive upload cap reached cleanly; wait until resume_at_epoch."""

    def __init__(self, resume_at_epoch: float, rolling_bytes: int, cap_bytes: int) -> None:
        self.resume_at_epoch = resume_at_epoch
        self.rolling_bytes = rolling_bytes
        self.cap_bytes = cap_bytes
        super().__init__(
            f"Rolling 24h cap reached ({rolling_bytes:,}/{cap_bytes:,} B); "
            f"resume after {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(resume_at_epoch))}"
        )


@dataclass(frozen=True)
class SourceFile:
    table: str
    worker: str
    filename: str
    gcs_object: str
    manifest_path: str
    seg_start: int
    seg_end: int
    part_idx: int
    src_hash: str
    expected_bytes: int
    expected_rows: int

    def sort_key(self) -> tuple[str, int, int, int, str]:
        return (self.table, self.seg_start, self.seg_end, self.part_idx, self.filename)


@dataclass(frozen=True)
class ShardPlan:
    shard_id: str
    table: str
    shard_index: int
    filename: str
    min_seg: int
    max_seg: int
    source_count: int
    expected_input_bytes: int
    expected_rows: int
    source_merkle_sha256: str
    sources: list[SourceFile]


def parse_manifest_tsv(
    manifest_path: Path, gcs_prefix: str = DEFAULT_GCS_PREFIX
) -> list[SourceFile]:
    """Parse all-extract-20261024/manifest.tsv and normalize virtual /all|/posts paths."""
    prefix = gcs_prefix.rstrip("/")
    seen_objects: set[str] = set()
    entries: list[SourceFile] = []

    with manifest_path.open("r", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\r\n")
        if header != "path\tbytes\trows":
            raise MigrationError(f"Unexpected manifest.tsv header: {header!r}")
        for lineno, raw in enumerate(fh, start=2):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise MigrationError(f"manifest.tsv:{lineno}: expected 3 columns, got {len(parts)}")
            mpath, bytes_s, rows_s = parts
            m = MANIFEST_PATH_RE.match(mpath)
            if not m:
                raise MigrationError(f"manifest.tsv:{lineno}: unexpected path format {mpath!r}")
            worker, filename = m.groups()
            fm = FILENAME_RE.match(filename)
            if not fm:
                raise MigrationError(f"manifest.tsv:{lineno}: unexpected filename {filename!r}")
            table, s0, s1, part_s, src_hash = fm.groups()
            expected_bytes = int(bytes_s)
            expected_rows = int(rows_s)
            if expected_bytes <= 0 or expected_rows < 0:
                raise MigrationError(f"manifest.tsv:{lineno}: invalid size/rows ({expected_bytes}, {expected_rows})")
            gcs_obj = f"{prefix}/{worker}/events/{filename}"
            if gcs_obj in seen_objects:
                raise MigrationError(f"Duplicate normalized GCS object in manifest.tsv: {gcs_obj}")
            seen_objects.add(gcs_obj)
            entries.append(
                SourceFile(
                    table=table,
                    worker=worker,
                    filename=filename,
                    gcs_object=gcs_obj,
                    manifest_path=mpath,
                    seg_start=int(s0),
                    seg_end=int(s1),
                    part_idx=int(part_s),
                    src_hash=src_hash,
                    expected_bytes=expected_bytes,
                    expected_rows=expected_rows,
                )
            )
    if not entries:
        raise MigrationError("manifest.tsv contains zero data rows")
    return entries


def _merkle_sha256(sources: Iterable[SourceFile]) -> str:
    h = hashlib.sha256()
    for s in sources:
        h.update(f"{s.gcs_object}\t{s.expected_bytes}\t{s.expected_rows}\n".encode("utf-8"))
    return h.hexdigest()


def build_shard_plan(
    sources: list[SourceFile],
    target_shard_bytes: int = DEFAULT_TARGET_SHARD_BYTES,
) -> list[ShardPlan]:
    """Deterministically pack contiguous segment-ordered source files into ~1 GiB shards."""
    if target_shard_bytes <= 0:
        raise MigrationError("target_shard_bytes must be positive")
    by_table: dict[str, list[SourceFile]] = {"events": [], "posts": []}
    for s in sources:
        if s.table not in by_table:
            raise MigrationError(f"Unknown table kind: {s.table!r}")
        by_table[s.table].append(s)

    plans: list[ShardPlan] = []
    for table in ("events", "posts"):
        items = sorted(by_table[table], key=lambda x: x.sort_key())
        if not items:
            continue
        batch: list[SourceFile] = []
        batch_bytes = 0
        shard_idx = 0

        def flush() -> None:
            nonlocal batch, batch_bytes, shard_idx
            if not batch:
                return
            min_seg = min(x.seg_start for x in batch)
            max_seg = max(x.seg_end for x in batch)
            exp_rows = sum(x.expected_rows for x in batch)
            shard_id = f"{table}-{shard_idx:04d}"
            filename = f"{table}-shard-{shard_idx:04d}-seg{min_seg:06d}-{max_seg:06d}.parquet"
            plans.append(
                ShardPlan(
                    shard_id=shard_id,
                    table=table,
                    shard_index=shard_idx,
                    filename=filename,
                    min_seg=min_seg,
                    max_seg=max_seg,
                    source_count=len(batch),
                    expected_input_bytes=batch_bytes,
                    expected_rows=exp_rows,
                    source_merkle_sha256=_merkle_sha256(batch),
                    sources=list(batch),
                )
            )
            batch = []
            batch_bytes = 0
            shard_idx += 1

        for item in items:
            if batch and batch_bytes + item.expected_bytes > target_shard_bytes:
                flush()
            batch.append(item)
            batch_bytes += item.expected_bytes
        flush()

    return plans


def file_digests(path: Path) -> dict[str, int | str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": sha.hexdigest(), "md5": md5.hexdigest()}


def compact_local_files(
    local_files: list[Path],
    out_path: Path,
    *,
    table: str,
    expected_rows: int,
    compression_level: int = 6,
    row_group_rows: int | None = None,
) -> dict:
    """Stream-compact ordered Parquet files into one ZSTD Parquet shard with page index.

    Buffers up to `row_group_rows` rows before writing each row group so compression
    matches/beats input size while bounding peak RAM well below 2 GiB.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if not local_files:
        raise MigrationError("compact_local_files received empty file list")
    rg_target = row_group_rows or ROW_GROUP_ROWS.get(table, 500_000)

    first_schema = pq.read_schema(local_files[0])
    tmp_path = out_path.with_name(out_path.name + ".partial")
    if tmp_path.exists():
        tmp_path.unlink()

    total_rows = 0
    min_seq: int | None = None
    max_seq: int | None = None
    min_time: str | None = None
    max_time: str | None = None
    buf_tables: list[pa.Table] = []
    buf_rows = 0

    def update_stats(tbl: pa.Table) -> None:
        nonlocal min_seq, max_seq, min_time, max_time
        if tbl.num_rows == 0:
            return
        if "seq" in tbl.column_names:
            mm = pc.min_max(tbl["seq"]).as_py()
            if mm and mm["min"] is not None:
                lo, hi = int(mm["min"]), int(mm["max"])
                min_seq = lo if min_seq is None else min(min_seq, lo)
                max_seq = hi if max_seq is None else max(max_seq, hi)
        if "time" in tbl.column_names:
            mm_t = pc.min_max(tbl["time"]).as_py()
            if mm_t and mm_t["min"] is not None:
                tlo, thi = str(mm_t["min"]), str(mm_t["max"])
                min_time = tlo if min_time is None else min(min_time, tlo)
                max_time = thi if max_time is None else max(max_time, thi)

    with pq.ParquetWriter(
        tmp_path,
        first_schema,
        compression="zstd",
        compression_level=compression_level,
        use_dictionary=True,
        write_statistics=True,
        write_page_index=True,
        version="2.6",
        data_page_size=1024 * 1024,
    ) as writer:

        def flush_buf() -> None:
            nonlocal buf_tables, buf_rows
            if not buf_tables:
                return
            combined = buf_tables[0] if len(buf_tables) == 1 else pa.concat_tables(buf_tables)
            writer.write_table(combined, row_group_size=rg_target)
            buf_tables = []
            buf_rows = 0

        for path in local_files:
            tbl = pq.read_table(path)
            if not tbl.schema.equals(first_schema):
                raise MigrationError(
                    f"Schema drift in {path.name}: expected {first_schema}, got {tbl.schema}"
                )
            update_stats(tbl)
            total_rows += tbl.num_rows
            buf_tables.append(tbl)
            buf_rows += tbl.num_rows
            if buf_rows >= rg_target:
                flush_buf()
        flush_buf()

    # Post-write independent footer verification
    meta = pq.read_metadata(tmp_path)
    out_schema = pq.read_schema(tmp_path)
    if meta.num_rows != total_rows:
        raise MigrationError(
            f"Parquet footer row count {meta.num_rows} != streamed count {total_rows}"
        )
    if total_rows != expected_rows:
        raise MigrationError(
            f"Compacted row count {total_rows} != manifest expected {expected_rows} for {out_path.name}"
        )
    if not out_schema.equals(first_schema):
        raise MigrationError(f"Output schema mismatch in {out_path.name}")

    os.replace(tmp_path, out_path)
    dig = file_digests(out_path)
    return {
        "output_bytes": dig["bytes"],
        "output_sha256": dig["sha256"],
        "output_md5": dig["md5"],
        "output_rows": total_rows,
        "num_row_groups": meta.num_row_groups,
        "min_seq": min_seq,
        "max_seq": max_seq,
        "min_time": min_time,
        "max_time": max_time,
    }


class SourceFetcher(Protocol):
    def download(self, src: SourceFile, dest: Path) -> None: ...


class LocalSourceFetcher:
    """Copies or hardlinks source Parquet files from a local mirror (used in tests)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def download(self, src: SourceFile, dest: Path) -> None:
        candidates = [
            self.root / src.gcs_object,
            self.root / src.worker / "events" / src.filename,
            self.root / src.filename,
        ]
        for cand in candidates:
            if cand.is_file():
                shutil.copy2(cand, dest)
                actual = dest.stat().st_size
                if actual != src.expected_bytes:
                    raise MigrationError(
                        f"Local size mismatch for {src.filename}: {actual} != {src.expected_bytes}"
                    )
                return
        raise MigrationError(f"Source file not found locally: {src.filename}")


class GCSSourceFetcher:
    """Downloads source Parquet files from GCS with strict size verification."""

    def __init__(self, bucket_name: str, project: str = "catbird-436600") -> None:
        from google.cloud import storage  # Lazy import so offline tests need no GCP SDK

        self.client = storage.Client(project=project)
        self.bucket = self.client.bucket(bucket_name)

    def download(self, src: SourceFile, dest: Path) -> None:
        blob = self.bucket.blob(src.gcs_object)
        tmp = dest.with_name(dest.name + ".dl")
        blob.download_to_filename(str(tmp), checksum="auto", timeout=300)
        actual = tmp.stat().st_size
        if actual != src.expected_bytes:
            tmp.unlink(missing_ok=True)
            raise MigrationError(
                f"GCS size mismatch for {src.gcs_object}: {actual} != {src.expected_bytes}"
            )
        os.replace(tmp, dest)


class DriveUploader(Protocol):
    def ensure_folder(self, parent_id: str, name: str) -> str: ...
    def upload_and_verify(
        self, parent_id: str, local_path: Path, expected_md5: str
    ) -> tuple[str, int]: ...


class GoogleDriveResumableUploader:
    """Zero-extra-dependency resumable Google Drive uploader with MD5 verification."""

    FIELDS = "id,name,size,md5Checksum,mimeType,parents,trashed"

    def __init__(self, oauth_path: Path, chunk_bytes: int = DRIVE_CHUNK_BYTES) -> None:
        cfg = json.loads(oauth_path.read_text(encoding="utf-8"))
        self.client_id = cfg["client_id"]
        self.client_secret = cfg["client_secret"]
        self.refresh_token = cfg["refresh_token"]
        self.chunk_bytes = chunk_bytes
        self._token = ""
        self._exp = 0.0
        self._lock = threading.Lock()

    def token(self) -> str:
        with self._lock:
            now = time.time()
            if self._token and now < self._exp - 60:
                return self._token
            body = urllib.parse.urlencode(
                {
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "refresh_token": self.refresh_token,
                    "grant_type": "refresh_token",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://oauth2.googleapis.com/token",
                data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self._token = data["access_token"]
            self._exp = now + float(data.get("expires_in", 3600))
            return self._token

    def _api(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict:
        for attempt in range(6):
            hdrs = {"Authorization": f"Bearer {self.token()}"}
            if headers:
                hdrs.update(headers)
            req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    raw = resp.read()
                    return json.loads(raw.decode("utf-8")) if raw else {}
            except urllib.error.HTTPError as err:
                if err.code == 403:
                    detail = err.read().decode("utf-8", errors="replace")
                    if any(
                        tok in detail
                        for tok in ("userRateLimitExceeded", "dailyLimitExceeded", "storageQuotaExceeded")
                    ):
                        raise QuotaPaused(
                            time.time() + 3600, 0, DEFAULT_DAILY_BYTE_CAP
                        ) from err
                    raise
                if err.code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(min(60, 2**attempt))
                    continue
                raise
        raise MigrationError(f"Drive API exhausted retries: {method} {url}")

    def _find_named(self, parent_id: str, name: str) -> list[dict]:
        esc = lambda s: s.replace("\\", "\\\\").replace("'", "\\'")
        q = f"'{esc(parent_id)}' in parents and name = '{esc(name)}' and trashed = false"
        params = urllib.parse.urlencode(
            {"q": q, "fields": f"files({self.FIELDS})", "pageSize": 10}
        )
        res = self._api("GET", f"https://www.googleapis.com/drive/v3/files?{params}")
        return res.get("files", [])

    def ensure_folder(self, parent_id: str, name: str) -> str:
        existing = self._find_named(parent_id, name)
        if len(existing) > 1:
            raise MigrationError(f"Duplicate Drive folders named {name!r} under {parent_id}")
        if existing:
            if existing[0].get("mimeType") != "application/vnd.google-apps.folder":
                raise MigrationError(f"Drive object {name!r} under {parent_id} is not a folder")
            return existing[0]["id"]
        res = self._api(
            "POST",
            "https://www.googleapis.com/drive/v3/files?fields=id",
            body=json.dumps(
                {
                    "name": name,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parents": [parent_id],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return res["id"]

    def _verify_file(self, file_id: str, parent_id: str, name: str, size: int, md5: str) -> None:
        url = (
            f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id, safe='')}"
            f"?fields={urllib.parse.quote(self.FIELDS)}"
        )
        info = self._api("GET", url)
        if (
            info.get("name") != name
            or str(info.get("size")) != str(size)
            or info.get("md5Checksum") != md5
            or info.get("trashed", False)
            or parent_id not in info.get("parents", [])
        ):
            raise MigrationError(f"Drive post-upload verification failed for {name}: {info}")

    def upload_and_verify(
        self, parent_id: str, local_path: Path, expected_md5: str
    ) -> tuple[str, int]:
        size = local_path.stat().st_size
        existing = self._find_named(parent_id, local_path.name)
        if len(existing) > 1:
            raise MigrationError(f"Duplicate Drive files named {local_path.name!r}")
        if existing:
            ex = existing[0]
            if (
                str(ex.get("size")) == str(size)
                and ex.get("md5Checksum") == expected_md5
                and not ex.get("trashed", False)
            ):
                return ex["id"], 0
            raise MigrationError(
                f"Existing Drive file conflict for {local_path.name}: "
                f"remote(size={ex.get('size')}, md5={ex.get('md5Checksum')}) != "
                f"local(size={size}, md5={expected_md5})"
            )

        meta = {"name": local_path.name, "parents": [parent_id]}
        init_req = urllib.request.Request(
            f"https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields={urllib.parse.quote(self.FIELDS)}",
            data=json.dumps(meta).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.token()}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(size),
                "X-Upload-Content-Type": "application/octet-stream",
            },
            method="POST",
        )
        with urllib.request.urlopen(init_req, timeout=60) as resp:
            session_uri = resp.headers["Location"]

        file_id: str | None = None
        with local_path.open("rb") as fh:
            offset = 0
            while offset < size:
                chunk = fh.read(min(self.chunk_bytes, size - offset))
                end = offset + len(chunk) - 1
                for attempt in range(6):
                    put_req = urllib.request.Request(
                        session_uri,
                        data=chunk,
                        headers={
                            "Content-Length": str(len(chunk)),
                            "Content-Range": f"bytes {offset}-{end}/{size}",
                        },
                        method="PUT",
                    )
                    try:
                        with urllib.request.urlopen(put_req, timeout=300) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                            file_id = body["id"]
                        break
                    except urllib.error.HTTPError as err:
                        if err.code == 308:
                            break
                        if err.code == 403:
                            detail = err.read().decode("utf-8", errors="replace")
                            if any(
                                tok in detail
                                for tok in ("userRateLimitExceeded", "dailyLimitExceeded", "storageQuotaExceeded")
                            ):
                                raise QuotaPaused(
                                    time.time() + 3600, 0, DEFAULT_DAILY_BYTE_CAP
                                ) from err
                            raise
                        if err.code in (429, 500, 502, 503, 504) and attempt < 5:
                            time.sleep(min(60, 2**attempt))
                            continue
                        raise
                offset = end + 1

        if not file_id:
            raise MigrationError(f"Drive resumable upload did not return file ID for {local_path.name}")
        self._verify_file(file_id, parent_id, local_path.name, size, expected_md5)
        return file_id, size


class MigrationJournal:
    """Durable SQLite ledger tracking completed shards and rolling 24h Drive upload bytes."""

    def __init__(self, db_path: Path, clock: Callable[[], float] = time.time) -> None:
        self.db_path = db_path
        self.clock = clock
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS shards (
                shard_id TEXT PRIMARY KEY,
                table_name TEXT NOT NULL,
                filename TEXT NOT NULL,
                status TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS upload_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                bytes INTEGER NOT NULL,
                shard_id TEXT NOT NULL,
                drive_file_id TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_upload_events_ts ON upload_events(ts);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        self.conn.close()

    def snapshot_to(self, dest_path: Path) -> None:
        """Create a crash-consistent standalone SQLite copy safe to upload to GCS mid-run."""
        tmp = dest_path.with_name(dest_path.name + ".tmp")
        if tmp.exists():
            tmp.unlink()
        dst_conn = sqlite3.connect(str(tmp))
        try:
            self.conn.backup(dst_conn)
        finally:
            dst_conn.close()
        os.replace(tmp, dest_path)

    def completed_shards(self) -> dict[str, dict]:
        cur = self.conn.execute(
            "SELECT shard_id, receipt_json FROM shards WHERE status = 'verified'"
        )
        return {row[0]: json.loads(row[1]) for row in cur.fetchall()}

    def rolling_24h_bytes(self) -> tuple[int, float | None]:
        cutoff = self.clock() - DRIVE_WINDOW_SECONDS
        row = self.conn.execute(
            "SELECT COALESCE(SUM(bytes), 0), MIN(ts) FROM upload_events WHERE ts >= ?",
            (cutoff,),
        ).fetchone()
        return int(row[0]), (float(row[1]) if row[1] is not None else None)

    def check_quota(self, next_bytes: int, daily_cap_bytes: int) -> None:
        used, oldest_ts = self.rolling_24h_bytes()
        if used + next_bytes > daily_cap_bytes:
            resume_at = (oldest_ts + DRIVE_WINDOW_SECONDS + 900) if oldest_ts else (self.clock() + 3600)
            raise QuotaPaused(resume_at, used, daily_cap_bytes)

    def record_verified_shard(
        self, shard_id: str, table_name: str, filename: str, receipt: dict, uploaded_bytes: int
    ) -> None:
        now = self.clock()
        with self.conn:
            if uploaded_bytes > 0:
                self.conn.execute(
                    "INSERT INTO upload_events(ts, bytes, shard_id, drive_file_id) VALUES (?, ?, ?, ?)",
                    (now, uploaded_bytes, shard_id, receipt["drive_file_id"]),
                )
            self.conn.execute(
                """
                INSERT INTO shards(shard_id, table_name, filename, status, receipt_json, updated_at)
                VALUES (?, ?, ?, 'verified', ?, ?)
                ON CONFLICT(shard_id) DO UPDATE SET
                    status='verified',
                    receipt_json=excluded.receipt_json,
                    updated_at=excluded.updated_at
                """,
                (shard_id, table_name, filename, json.dumps(receipt, sort_keys=True), now),
            )


def write_compacted_manifest_parquet(receipts: list[dict], out_path: Path) -> None:
    """Emit compacted_manifest.parquet so ClickHouse can prune shards by seq/time/table."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [
        {
            "shard_id": r["shard_id"],
            "table_name": r["table"],
            "filename": r["filename"],
            "drive_file_id": r["drive_file_id"],
            "min_seg": int(r["min_seg"]),
            "max_seg": int(r["max_seg"]),
            "min_seq": int(r["min_seq"]) if r["min_seq"] is not None else 0,
            "max_seq": int(r["max_seq"]) if r["max_seq"] is not None else 0,
            "min_time": r["min_time"] or "",
            "max_time": r["max_time"] or "",
            "rows": int(r["output_rows"]),
            "bytes": int(r["output_bytes"]),
            "sha256": r["output_sha256"],
            "md5": r["output_md5"],
            "source_file_count": int(r["source_file_count"]),
            "source_input_bytes": int(r["source_input_bytes"]),
        }
        for r in sorted(receipts, key=lambda x: (x["table"], x["shard_index"]))
    ]
    tbl = pa.Table.from_pylist(rows)
    pq.write_table(tbl, out_path, compression="zstd")


def run_migration(
    *,
    plans: list[ShardPlan],
    fetcher: SourceFetcher,
    uploader: DriveUploader,
    journal: MigrationJournal,
    work_dir: Path,
    drive_root_parent_id: str = "root",
    drive_root_name: str = DEFAULT_DRIVE_ROOT_NAME,
    drive_root_id_override: str = "",
    daily_byte_cap: int = DEFAULT_DAILY_BYTE_CAP,
    compression_level: int = 6,
    download_workers: int = 16,
    max_shards_this_run: int = 0,
    checkpoint_every_shards: int = 5,
    on_checkpoint: Callable[[Path], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict:
    """Execute resumable shard compaction + Drive upload + final completeness receipt."""
    stop = stop_event or threading.Event()
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir = work_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    root_id = drive_root_id_override or uploader.ensure_folder(drive_root_parent_id, drive_root_name)
    folder_ids = {
        "events": uploader.ensure_folder(root_id, "events"),
        "posts": uploader.ensure_folder(root_id, "posts"),
        "receipts": uploader.ensure_folder(root_id, "receipts"),
    }

    done_map = journal.completed_shards()
    processed_this_run = 0
    bytes_uploaded_this_run = 0
    last_checkpoint_count = 0

    def maybe_checkpoint(*, force: bool = False) -> None:
        nonlocal last_checkpoint_count
        if on_checkpoint is None:
            return
        if not force and (
            checkpoint_every_shards <= 0
            or processed_this_run - last_checkpoint_count < checkpoint_every_shards
        ):
            return
        snap_path = work_dir / "migration_state.snapshot.sqlite"
        journal.snapshot_to(snap_path)
        on_checkpoint(snap_path)
        last_checkpoint_count = processed_this_run

    try:
      for plan in plans:
        if stop.is_set():
            break
        if plan.shard_id in done_map:
            continue
        if max_shards_this_run and processed_this_run >= max_shards_this_run:
            break

        # Conservative pre-check using input bytes before downloading/compacting
        journal.check_quota(plan.expected_input_bytes, daily_byte_cap)

        shard_stage = work_dir / "stage" / plan.shard_id
        if shard_stage.exists():
            shutil.rmtree(shard_stage)
        src_dir = shard_stage / "src"
        src_dir.mkdir(parents=True, exist_ok=True)

        # Parallel download of tiny source files for this shard
        local_sources: list[Path] = [src_dir / s.filename for s in plan.sources]
        with cf.ThreadPoolExecutor(max_workers=download_workers) as pool:
            futs = {
                pool.submit(fetcher.download, s, dst): s
                for s, dst in zip(plan.sources, local_sources)
            }
            for fut in cf.as_completed(futs):
                fut.result()

        # Compact + verify row counts + schema
        out_parquet = shard_stage / plan.filename
        stats = compact_local_files(
            local_sources,
            out_parquet,
            table=plan.table,
            expected_rows=plan.expected_rows,
            compression_level=compression_level,
        )
        # Immediately release raw input copies before upload to keep scratch disk tiny
        shutil.rmtree(src_dir)

        # Exact post-compaction rolling quota check
        journal.check_quota(int(stats["output_bytes"]), daily_byte_cap)

        drive_file_id, uploaded_bytes = uploader.upload_and_verify(
            folder_ids[plan.table], out_parquet, str(stats["output_md5"])
        )

        receipt = {
            "schema": "catbird.all-extract-compacted-shard.v1",
            "shard_id": plan.shard_id,
            "shard_index": plan.shard_index,
            "table": plan.table,
            "filename": plan.filename,
            "min_seg": plan.min_seg,
            "max_seg": plan.max_seg,
            "source_file_count": plan.source_count,
            "source_input_bytes": plan.expected_input_bytes,
            "source_expected_rows": plan.expected_rows,
            "source_merkle_sha256": plan.source_merkle_sha256,
            "drive_root_id": root_id,
            "drive_folder_id": folder_ids[plan.table],
            "drive_file_id": drive_file_id,
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **stats,
        }
        receipt_path = receipts_dir / f"{plan.shard_id}.receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        r_dig = file_digests(receipt_path)
        uploader.upload_and_verify(folder_ids["receipts"], receipt_path, str(r_dig["md5"]))

        journal.record_verified_shard(plan.shard_id, plan.table, plan.filename, receipt, uploaded_bytes)
        done_map[plan.shard_id] = receipt
        shutil.rmtree(shard_stage)
        processed_this_run += 1
        bytes_uploaded_this_run += uploaded_bytes
        print(
            f"[shard {len(done_map)}/{len(plans)}] verified {plan.filename} "
            f"({stats['output_rows']:,} rows, {stats['output_bytes'] / (1024**2):.1f} MiB, "
            f"drive_id={drive_file_id})",
            flush=True,
        )
        maybe_checkpoint(force=False)
    except QuotaPaused:
        maybe_checkpoint(force=True)
        raise
    finally:
        if processed_this_run > last_checkpoint_count:
            maybe_checkpoint(force=True)

    all_done = len(done_map) == len(plans)
    summary: dict = {
        "status": "complete" if all_done else "in_progress",
        "drive_root_id": root_id,
        "shards_planned": len(plans),
        "shards_verified": len(done_map),
        "shards_processed_this_run": processed_this_run,
        "bytes_uploaded_this_run": bytes_uploaded_this_run,
    }

    if all_done:
        receipts = [done_map[p.shard_id] for p in plans]
        total_src_files = sum(r["source_file_count"] for r in receipts)
        total_src_bytes = sum(r["source_input_bytes"] for r in receipts)
        total_out_bytes = sum(r["output_bytes"] for r in receipts)
        total_out_rows = sum(r["output_rows"] for r in receipts)
        expected_total_files = sum(p.source_count for p in plans)
        expected_total_rows = sum(p.expected_rows for p in plans)
        if total_src_files != expected_total_files or total_out_rows != expected_total_rows:
            raise MigrationError(
                f"Final completeness invariant failed: files {total_src_files}/{expected_total_files}, "
                f"rows {total_out_rows}/{expected_total_rows}"
            )

        manifest_json = work_dir / "compacted_manifest.json"
        manifest_json.write_text(
            json.dumps(
                {
                    "schema": "catbird.all-extract-compacted-manifest.v1",
                    "drive_root_id": root_id,
                    "shards": receipts,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        manifest_pq = work_dir / "compacted_manifest.parquet"
        write_compacted_manifest_parquet(receipts, manifest_pq)

        sha_sums = work_dir / "SHA256SUMS.txt"
        sha_sums.write_text(
            "".join(f"{r['output_sha256']}  {r['table']}/{r['filename']}\n" for r in receipts),
            encoding="utf-8",
        )

        uploaded_meta: dict[str, dict] = {}
        for meta_path in (manifest_json, manifest_pq, sha_sums):
            dig = file_digests(meta_path)
            fid, _ = uploader.upload_and_verify(root_id, meta_path, str(dig["md5"]))
            uploaded_meta[meta_path.name] = {"drive_file_id": fid, **dig}

        final_receipt = {
            "schema": "catbird.all-extract-migration-complete.v1",
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gcs_source_prefix": f"gs://{DEFAULT_BUCKET}/{DEFAULT_GCS_PREFIX}/",
            "drive_root_id": root_id,
            "drive_folders": folder_ids,
            "shards_verified": len(receipts),
            "source_files_verified": total_src_files,
            "source_bytes_verified": total_src_bytes,
            "output_bytes_verified": total_out_bytes,
            "output_rows_verified": total_out_rows,
            "compression_delta_pct": round((total_out_bytes - total_src_bytes) / max(1, total_src_bytes) * 100.0, 2),
            "artifacts": uploaded_meta,
            "safe_to_delete_gcs_prefix": True,
        }
        final_path = work_dir / "migration-complete-receipt.json"
        final_path.write_text(json.dumps(final_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        fdig = file_digests(final_path)
        ffid, _ = uploader.upload_and_verify(root_id, final_path, str(fdig["md5"]))
        final_receipt["drive_file_id"] = ffid
        summary["final_receipt"] = final_receipt

    return summary


def summarize_plan(plans: list[ShardPlan], daily_cap_bytes: int) -> dict:
    by_table: dict[str, dict] = {}
    for p in plans:
        t = by_table.setdefault(
            p.table, {"shards": 0, "source_files": 0, "input_bytes": 0, "rows": 0}
        )
        t["shards"] += 1
        t["source_files"] += p.source_count
        t["input_bytes"] += p.expected_input_bytes
        t["rows"] += p.expected_rows
    total_bytes = sum(p.expected_input_bytes for p in plans)
    est_out_bytes = int(total_bytes * 0.978)  # Measured -2.2% at pyarrow zstd-6
    waves = max(1, (est_out_bytes + daily_cap_bytes - 1) // daily_cap_bytes)
    return {
        "total_shards": len(plans),
        "total_source_files": sum(p.source_count for p in plans),
        "total_input_bytes": total_bytes,
        "total_input_gib": round(total_bytes / (1024**3), 2),
        "est_output_bytes_zstd6": est_out_bytes,
        "est_output_gib_zstd6": round(est_out_bytes / (1024**3), 2),
        "total_rows": sum(p.expected_rows for p in plans),
        "daily_cap_bytes": daily_cap_bytes,
        "daily_cap_gib": round(daily_cap_bytes / (1024**3), 2),
        "estimated_waves": waves,
        "by_table": by_table,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="Local path to all-extract-20261024/manifest.tsv")
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--gcs-prefix", default=DEFAULT_GCS_PREFIX)
    ap.add_argument("--project", default="catbird-436600")
    ap.add_argument("--work-dir", type=Path, default=Path("/var/tmp/catbird-compact"))
    ap.add_argument("--oauth", type=Path, help="Drive OAuth JSON (from mint_drive_token.py)")
    ap.add_argument("--drive-root-name", default=DEFAULT_DRIVE_ROOT_NAME)
    ap.add_argument("--drive-root-id", default="", help="Optional existing Drive folder ID (needs full-Drive token)")
    ap.add_argument("--target-shard-bytes", type=int, default=DEFAULT_TARGET_SHARD_BYTES)
    ap.add_argument("--daily-byte-cap", type=int, default=DEFAULT_DAILY_BYTE_CAP)
    ap.add_argument("--compression-level", type=int, default=6)
    ap.add_argument("--download-workers", type=int, default=16)
    ap.add_argument("--max-shards", type=int, default=0, help="Optional cap on shards processed in this run")
    ap.add_argument(
        "--checkpoint-gcs-uri",
        default="",
        help="Optional gs://bucket/object URI for periodic SQLite checkpoint backups (survives Spot SIGKILL)",
    )
    ap.add_argument(
        "--checkpoint-every-shards",
        type=int,
        default=5,
        help="Sync SQLite quota/progress snapshot to --checkpoint-gcs-uri every N verified shards (default 5)",
    )
    ap.add_argument("--plan-only", action="store_true", help="Parse manifest, emit plan summary, exit 0 (no cloud I/O)")
    ap.add_argument("--write-plan", type=Path, help="Optional path to write full shard plan JSON")
    args = ap.parse_args(argv)

    sources = parse_manifest_tsv(args.manifest, gcs_prefix=args.gcs_prefix)
    plans = build_shard_plan(sources, target_shard_bytes=args.target_shard_bytes)
    plan_summary = summarize_plan(plans, args.daily_byte_cap)

    if args.write_plan:
        args.write_plan.parent.mkdir(parents=True, exist_ok=True)
        args.write_plan.write_text(
            json.dumps(
                {
                    "summary": plan_summary,
                    "shards": [
                        {k: v for k, v in asdict(p).items() if k != "sources"}
                        for p in plans
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if args.plan_only:
        print(json.dumps(plan_summary, indent=2))
        return 0

    if not args.oauth or not args.oauth.is_file():
        sys.exit("--oauth path to Drive OAuth credentials JSON is required unless --plan-only is set")

    stop_event = threading.Event()

    def _handle_stop(signum: int, _frame: object) -> None:
        print(f"Received signal {signum}; finishing current step and checkpointing...", file=sys.stderr, flush=True)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    journal = MigrationJournal(args.work_dir / "migration_state.sqlite")
    fetcher = GCSSourceFetcher(args.bucket, project=args.project)
    uploader = GoogleDriveResumableUploader(args.oauth)

    on_checkpoint: Callable[[Path], None] | None = None
    if args.checkpoint_gcs_uri:
        if not args.checkpoint_gcs_uri.startswith("gs://"):
            sys.exit(f"Invalid --checkpoint-gcs-uri: {args.checkpoint_gcs_uri}")
        ck_bucket, ck_object = args.checkpoint_gcs_uri[5:].split("/", 1)
        ck_blob = fetcher.client.bucket(ck_bucket).blob(ck_object)

        def _upload_checkpoint(snap_path: Path) -> None:
            ck_blob.upload_from_filename(str(snap_path), timeout=120)

        on_checkpoint = _upload_checkpoint

    try:
        result = run_migration(
            plans=plans,
            fetcher=fetcher,
            uploader=uploader,
            journal=journal,
            work_dir=args.work_dir,
            drive_root_name=args.drive_root_name,
            drive_root_id_override=args.drive_root_id,
            daily_byte_cap=args.daily_byte_cap,
            compression_level=args.compression_level,
            download_workers=args.download_workers,
            max_shards_this_run=args.max_shards,
            checkpoint_every_shards=args.checkpoint_every_shards,
            on_checkpoint=on_checkpoint,
            stop_event=stop_event,
        )
        print(json.dumps(result, indent=2))
        return 0
    except QuotaPaused as qp:
        print(
            json.dumps(
                {
                    "status": "quota_paused_clean",
                    "message": str(qp),
                    "resume_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(qp.resume_at_epoch)),
                    "rolling_24h_bytes": qp.rolling_bytes,
                    "daily_cap_bytes": qp.cap_bytes,
                },
                indent=2,
            )
        )
        return 0
    finally:
        journal.close()


if __name__ == "__main__":
    sys.exit(main())
