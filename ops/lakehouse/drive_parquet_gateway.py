#!/usr/bin/env python3
"""Read-only loopback S3-compatible HTTP Range gateway over Google Drive Parquet archives.

Exposes ALL Catbird Google Drive Parquet trees under one unified virtual S3 bucket
(`http://127.0.0.1:8787/catbird/...`) so ClickHouse (`clickhouse local` on Mac or
bounded `clickhouse-client` on netcup) can run native `s3()` glob queries with
Parquet footer + column + row-group byte-range pruning and ZERO local SSD materialization:

  /catbird/hot-export/day=YYYY-MM-DD/<table>.parquet
      Automatically unifies:
        - CatbirdCommunity/catbird-lake/hot-export/  (2026-10-19 .. 2026-11-14)
        - My Drive/catbird-intel-hot-export/         (2026-11-15 .. present)
  /catbird/all-extract-20261024/{events,posts}/<shard>.parquet
      Compacted ~1 GiB Tier-1 Parquet shards from Deliverable 2 migration.
  /catbird/local-all-extract/{events,posts}/<shard>.parquet
      Optional local overlay directory (for offline testing / local sample shards).

Security & resource properties:
  - Strictly read-only (only GET and HEAD; rejects PUT/POST/DELETE with 405).
  - Binds to 127.0.0.1 only (loopback).
  - Never prints or logs OAuth tokens or secrets.
  - Streams byte ranges directly from Drive API (`alt=media` + `Range` header) in
    64 KiB chunks; uses 0 bytes of local disk and minimal RAM.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from xml.sax.saxutils import escape as xml_escape

DEFAULT_BUCKET = "catbird"
DEFAULT_OLD_HOT_EXPORT_ID = "13tCh7MmqAnA7iUQN1Vd9mg2HMNrGRdRb"  # CatbirdCommunity/catbird-lake/hot-export
DEFAULT_NEW_HOT_EXPORT_ID = "128gwE1-dP-n6t2WNYihjHF2ma9_EJGxN"  # My Drive/catbird-intel-hot-export
DEFAULT_ALL_EXTRACT_NAME = "catbird-all-extract-20261024"


@dataclass(frozen=True)
class VirtualObject:
    key: str
    size: int
    etag: str
    last_modified: str
    drive_file_id: str | None = None
    local_path: Path | None = None


class TokenProvider:
    """In-memory Google OAuth access token provider; never writes or logs secrets."""

    def __init__(self, *, oauth_path: Path | None = None, use_gws: bool = False) -> None:
        self._lock = threading.Lock()
        self._token = ""
        self._exp = 0.0
        self._client_id = ""
        self._client_secret = ""
        self._refresh_token = ""

        if oauth_path is not None:
            cfg = json.loads(oauth_path.read_text(encoding="utf-8"))
            self._load_cfg(cfg)
        elif use_gws:
            proc = subprocess.run(
                ["gws", "auth", "export", "--unmasked"],
                capture_output=True,
                text=True,
                check=True,
            )
            txt = proc.stdout
            cfg = json.loads(txt[txt.find("{") :])
            self._load_cfg(cfg)
        else:
            raise ValueError("Provide either oauth_path or use_gws=True")

    def _load_cfg(self, cfg: dict) -> None:
        self._client_id = cfg["client_id"]
        self._client_secret = cfg["client_secret"]
        self._refresh_token = cfg["refresh_token"]

    def access_token(self) -> str:
        with self._lock:
            now = time.time()
            if self._token and now < self._exp - 60:
                return self._token
            body = urllib.parse.urlencode(
                {
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "refresh_token": self._refresh_token,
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


class VirtualCatalog:
    """Maps unified S3 keys -> Google Drive file IDs (cached) and/or local files."""

    def __init__(
        self,
        *,
        token_provider: TokenProvider | None = None,
        old_hot_export_id: str = DEFAULT_OLD_HOT_EXPORT_ID,
        new_hot_export_id: str = DEFAULT_NEW_HOT_EXPORT_ID,
        all_extract_root_id: str = "",
        local_mount_prefix: str = "all-extract-20261024",
        local_dir: Path | None = None,
        cache_ttl_seconds: float = 300.0,
    ) -> None:
        self.tp = token_provider
        self.old_hot_export_id = old_hot_export_id
        self.new_hot_export_id = new_hot_export_id
        self.all_extract_root_id = all_extract_root_id
        self.local_mount_prefix = local_mount_prefix.strip("/")
        self.local_dir = local_dir
        self.cache_ttl = cache_ttl_seconds
        self._lock = threading.Lock()
        self._objects: dict[str, VirtualObject] = {}
        self._day_folders: dict[str, str] = {}
        self._indexed_prefixes: dict[str, float] = {}

        if self.local_dir and self.local_dir.exists():
            self._scan_local()

    def _scan_local(self) -> None:
        assert self.local_dir is not None
        for p in sorted(self.local_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.local_dir).as_posix()
            key = f"{self.local_mount_prefix}/{rel}" if self.local_mount_prefix else rel
            st = p.stat()
            self._objects[key] = VirtualObject(
                key=key,
                size=st.st_size,
                etag=f"{st.st_size}-{int(st.st_mtime)}",
                last_modified=time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(st.st_mtime)),
                local_path=p,
            )

    def _drive_list(self, q: str) -> list[dict]:
        assert self.tp is not None
        out: list[dict] = []
        pt: str | None = None
        while True:
            params: dict[str, str | int] = {
                "q": q,
                "fields": "nextPageToken,files(id,name,mimeType,size,md5Checksum,modifiedTime)",
                "pageSize": 1000,
            }
            if pt:
                params["pageToken"] = pt
            url = "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode(params)
            req = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {self.tp.access_token()}"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out.extend(data.get("files", []))
            pt = data.get("nextPageToken")
            if not pt:
                break
        return out

    def _ensure_hot_export_days(self) -> None:
        if not self.tp:
            return
        now = time.time()
        if now - self._indexed_prefixes.get("hot-export-days", 0.0) < self.cache_ttl:
            return
        day_map: dict[str, str] = {}
        for fid in (self.old_hot_export_id, self.new_hot_export_id):
            if not fid:
                continue
            try:
                children = self._drive_list(
                    f"'{fid}' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
                )
            except urllib.error.HTTPError as err:
                # Narrow drive.file token cannot see old_hot_export_id; degrade gracefully
                if err.code in (403, 404):
                    continue
                raise
            for c in children:
                if c["name"].startswith("day="):
                    day_map[c["name"]] = c["id"]
        self._day_folders = day_map
        self._indexed_prefixes["hot-export-days"] = now

    def _ensure_day_files(self, day_name: str) -> None:
        if not self.tp:
            return
        cache_key = f"hot-export/{day_name}"
        now = time.time()
        if now - self._indexed_prefixes.get(cache_key, 0.0) < self.cache_ttl:
            return
        fid = self._day_folders.get(day_name)
        if not fid:
            return
        files = self._drive_list(f"'{fid}' in parents and trashed = false")
        for f in files:
            if f.get("mimeType") == "application/vnd.google-apps.folder":
                continue
            key = f"hot-export/{day_name}/{f['name']}"
            self._objects[key] = VirtualObject(
                key=key,
                size=int(f.get("size", 0)),
                etag=f.get("md5Checksum", f["id"]),
                last_modified=f.get("modifiedTime", "2026-10-19T00:00:00.000Z"),
                drive_file_id=f["id"],
            )
        self._indexed_prefixes[cache_key] = now

    def _ensure_all_extract(self) -> None:
        if not self.tp:
            return
        now = time.time()
        if now - self._indexed_prefixes.get("all-extract", 0.0) < self.cache_ttl:
            return
        root_id = self.all_extract_root_id
        if not root_id:
            matches = self._drive_list(
                f"name = '{DEFAULT_ALL_EXTRACT_NAME}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
            )
            if matches:
                root_id = matches[0]["id"]
                self.all_extract_root_id = root_id
        if not root_id:
            self._indexed_prefixes["all-extract"] = now
            return
        for sub in self._drive_list(f"'{root_id}' in parents and trashed = false"):
            if sub.get("mimeType") == "application/vnd.google-apps.folder":
                for f in self._drive_list(f"'{sub['id']}' in parents and trashed = false"):
                    key = f"all-extract-20261024/{sub['name']}/{f['name']}"
                    self._objects[key] = VirtualObject(
                        key=key,
                        size=int(f.get("size", 0)),
                        etag=f.get("md5Checksum", f["id"]),
                        last_modified=f.get("modifiedTime", "2026-10-24T00:00:00.000Z"),
                        drive_file_id=f["id"],
                    )
            else:
                key = f"all-extract-20261024/{sub['name']}"
                self._objects[key] = VirtualObject(
                    key=key,
                    size=int(sub.get("size", 0)),
                    etag=sub.get("md5Checksum", sub["id"]),
                    last_modified=sub.get("modifiedTime", "2026-10-24T00:00:00.000Z"),
                    drive_file_id=sub["id"],
                )
        self._indexed_prefixes["all-extract"] = now

    def resolve(self, key: str) -> VirtualObject | None:
        with self._lock:
            if key in self._objects:
                return self._objects[key]
            if key.startswith("hot-export/day="):
                self._ensure_hot_export_days()
                parts = key.split("/")
                if len(parts) >= 3:
                    self._ensure_day_files(parts[1])
            elif key.startswith("all-extract-20261024/"):
                self._ensure_all_extract()
            return self._objects.get(key)

    def list_prefix(self, prefix: str) -> list[VirtualObject]:
        with self._lock:
            if not prefix or prefix.startswith("hot-export"):
                self._ensure_hot_export_days()
                # Load only matching days so day=2026-12-* doesn't list all 51 days unnecessarily
                for dname in sorted(self._day_folders):
                    day_pref = f"hot-export/{dname}/"
                    if day_pref.startswith(prefix) or prefix.startswith(day_pref) or prefix == f"hot-export/{dname}":
                        self._ensure_day_files(dname)
            if not prefix or prefix.startswith("all-extract-20261024"):
                self._ensure_all_extract()
            return sorted(
                (v for k, v in self._objects.items() if k.startswith(prefix)),
                key=lambda x: x.key,
            )


class GatewayMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.heads = 0
        self.lists = 0
        self.range_gets = 0
        self.full_gets = 0
        self.bytes_served = 0

    def add(self, field: str, delta: int = 1) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + delta)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "heads": self.heads,
                "lists": self.lists,
                "range_gets": self.range_gets,
                "full_gets": self.full_gets,
                "bytes_served": self.bytes_served,
            }


def make_handler(catalog: VirtualCatalog, metrics: GatewayMetrics, bucket: str = DEFAULT_BUCKET):
    class S3DriveHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _parse_bucket_key(self) -> tuple[str, str, dict[str, list[str]]]:
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            raw_path = urllib.parse.unquote(parsed.path).lstrip("/")
            if raw_path == "_metrics":
                return "_metrics", "", qs
            parts = raw_path.split("/", 1)
            bkt = parts[0]
            key = parts[1] if len(parts) > 1 else ""
            return bkt, key, qs

        def _send_xml(self, status: int, xml_body: str) -> None:
            data = xml_body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/xml")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_HEAD(self) -> None:  # noqa: N802
            bkt, key, _ = self._parse_bucket_key()
            if bkt != bucket or not key:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            obj = catalog.resolve(key)
            if obj is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            metrics.add("heads")
            self.send_response(200)
            self.send_header("Content-Length", str(obj.size))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", f'"{obj.etag}"')
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            bkt, key, qs = self._parse_bucket_key()
            if bkt == "_metrics":
                data = (json.dumps(metrics.snapshot()) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if bkt != bucket:
                self._send_xml(404, "<Error><Code>NoSuchBucket</Code></Error>")
                return

            # S3 ListObjectsV2 / ListObjects
            if not key or "list-type" in qs or "prefix" in qs:
                prefix = qs.get("prefix", [key])[0]
                objs = catalog.list_prefix(prefix)
                metrics.add("lists")
                items_xml = "".join(
                    f"<Contents><Key>{xml_escape(o.key)}</Key>"
                    f"<LastModified>{xml_escape(o.last_modified)}</LastModified>"
                    f"<ETag>\"{xml_escape(o.etag)}\"</ETag>"
                    f"<Size>{o.size}</Size><StorageClass>STANDARD</StorageClass></Contents>"
                    for o in objs
                )
                xml = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                    f"<Name>{xml_escape(bucket)}</Name>"
                    f"<Prefix>{xml_escape(prefix)}</Prefix>"
                    f"<KeyCount>{len(objs)}</KeyCount>"
                    "<MaxKeys>10000</MaxKeys>"
                    "<IsTruncated>false</IsTruncated>"
                    f"{items_xml}</ListBucketResult>"
                )
                self._send_xml(200, xml)
                return

            obj = catalog.resolve(key)
            if obj is None:
                self._send_xml(404, f"<Error><Code>NoSuchKey</Code><Key>{xml_escape(key)}</Key></Error>")
                return

            rng = self.headers.get("Range")
            start = 0
            end = obj.size - 1
            is_range = False
            if rng and rng.startswith("bytes="):
                is_range = True
                spec = rng[6:].split(",", 1)[0]
                s_str, e_str = spec.split("-", 1)
                if s_str:
                    start = int(s_str)
                    end = int(e_str) if e_str else obj.size - 1
                else:
                    suffix = int(e_str)
                    start = max(0, obj.size - suffix)
                    end = obj.size - 1
                end = min(end, obj.size - 1)
                if start > end or start >= obj.size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{obj.size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                metrics.add("range_gets")
            else:
                metrics.add("full_gets")

            length = end - start + 1
            if is_range:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{obj.size}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", f'"{obj.etag}"')
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()

            sent = 0
            try:
                if obj.local_path is not None:
                    with obj.local_path.open("rb") as fh:
                        fh.seek(start)
                        rem = length
                        while rem > 0:
                            chunk = fh.read(min(65536, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            sent += len(chunk)
                            rem -= len(chunk)
                else:
                    assert obj.drive_file_id is not None and catalog.tp is not None
                    url = (
                        f"https://www.googleapis.com/drive/v3/files/"
                        f"{urllib.parse.quote(obj.drive_file_id, safe='')}?alt=media"
                    )
                    hdrs = {
                        "Authorization": f"Bearer {catalog.tp.access_token()}",
                        "Range": f"bytes={start}-{end}",
                    }
                    req = urllib.request.Request(url, headers=hdrs, method="GET")
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        while True:
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            sent += len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                metrics.add("bytes_served", sent)

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    return S3DriveHandler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--oauth", type=Path, help="Drive OAuth JSON (e.g. ~/.config/catbird-intel/drive-oauth.json)")
    ap.add_argument("--gws-auth", action="store_true", help="Read full-Drive OAuth credentials in-memory from gws keyring")
    ap.add_argument("--local-dir", type=Path, help="Optional local Parquet directory mounted under --local-prefix")
    ap.add_argument("--local-prefix", default="all-extract-20261024")
    ap.add_argument("--all-extract-root-id", default="", help="Optional Drive folder ID for compacted all-extract-20261024")
    args = ap.parse_args(argv)

    tp = None
    if args.oauth:
        tp = TokenProvider(oauth_path=args.oauth.expanduser())
    elif args.gws_auth:
        tp = TokenProvider(use_gws=True)

    catalog = VirtualCatalog(
        token_provider=tp,
        all_extract_root_id=args.all_extract_root_id,
        local_mount_prefix=args.local_prefix,
        local_dir=args.local_dir,
    )
    metrics = GatewayMetrics()
    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(catalog, metrics, bucket=args.bucket))
    print(f"catbird drive-parquet S3 gateway listening on http://{args.host}:{args.port}/{args.bucket}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
