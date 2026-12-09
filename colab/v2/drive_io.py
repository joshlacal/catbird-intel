#!/usr/bin/env python3
"""Zero-dependency Google Drive API v3 client for headless Colab VMs and Mac drivers.

Replaces interactive `colab drivemount` (which hangs waiting for a TTY/browser OAuth flow).
Supports two least-privilege credential modes (never passed on CLI args or `--env`):
  1. Ephemeral access-token file (`{"access_token": "...", "expires_at": <unix>}`), minted locally
     on Mac from `~/.config/catbird-intel/drive-oauth.json` for short runs (<50 min) so the
     refresh token NEVER leaves the Mac.
  2. Narrow `drive.file` OAuth JSON (`{"client_id", "client_secret", "refresh_token"}`) uploaded
     with mode 0600 for multi-hour runs and shredded in a `finally:` block before `colab stop`.

Verified Drive IDs accessible via `~/.config/catbird-intel/drive-oauth.json` (`drive.file`):
  - catbird-lake root:              19n0W_MnOGeaxisZqsO5_wjmSq9rp_Bvy
  - catbird-lake/training-banks:    1oY4s8S_Og34IX7PDbgHcV7L1wuElpP4n
      phase3_health_training_150k_v1_unlabeled.parquet: 17LSL-9fZSSbRtUqO8rhtPKKN5wa7j3AX
      SHA-256: 4bea16ece379a1c2f0e8d559bca97357b9eb653cc3f8083681d984cd07e0b538
  - catbird-lake/models:            12WuLSAT8xYg3dCHicdt-mH9llTB-kkh_
      catbird_jev_int8.onnx:        1pNPGFR9-4FIaeF9tN66Zfsox0bQNIG3d
  - catbird-lake/hot-export:        13tCh7MmqAnA7iUQN1Vd9mg2HMNrGRdRb  (day=2026-10-19..2026-11-14)
  - My Drive/catbird-intel-hot-export: 128gwE1-dP-n6t2WNYihjHF2ma9_EJGxN (day=2026-11-15..present)
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DRIVE_API = "https://www.googleapis.com/drive/v3/files"
UPLOAD_API = "https://www.googleapis.com/upload/drive/v3/files"
TOKEN_URL = "https://oauth2.googleapis.com/token"

# Canonical verified Drive IDs (accessible via catbird-436600 drive.file OAuth client)
DRIVE_IDS = {
    "catbird_lake": "19n0W_MnOGeaxisZqsO5_wjmSq9rp_Bvy",
    "training_banks": "1oY4s8S_Og34IX7PDbgHcV7L1wuElpP4n",
    "health_150k_parquet": "17LSL-9fZSSbRtUqO8rhtPKKN5wa7j3AX",
    "health_150k_manifest": "1gjw4htvASPS3hn3i10NhyGa7KvWYHhTW",
    "models": "12WuLSAT8xYg3dCHicdt-mH9llTB-kkh_",
    "catbird_jev_int8_onnx": "1pNPGFR9-4FIaeF9tN66Zfsox0bQNIG3d",
    "hot_export_archive": "13tCh7MmqAnA7iUQN1Vd9mg2HMNrGRdRb",
    "hot_export_live": "128gwE1-dP-n6t2WNYihjHF2ma9_EJGxN",
}
HEALTH_150K_SHA256 = "4bea16ece379a1c2f0e8d559bca97357b9eb653cc3f8083681d984cd07e0b538"
DEFAULT_MAC_OAUTH = os.path.expanduser("~/.config/catbird-intel/drive-oauth.json")

_REDACT_PATTERNS = [
    (re.compile(r"ya29\.[0-9A-Za-z._\-]+"), "ya29.<redacted>"),
    (re.compile(r"1//[0-9A-Za-z_\-]{20,}"), "1//<redacted>"),
    (re.compile(r"\b4/[0-9A-Za-z_\-]{20,}"), "4/<redacted>"),
    (
        re.compile(
            r"(?i)\b(access_token|refresh_token|client_secret|authorization)"
            r"(\"?\s*[:=]\s*\"?)(bearer\s+)?[^\s\"'&,}]{8,}"
        ),
        r"\1\2<redacted>",
    ),
]


def redact(text: str) -> str:
    out = text or ""
    for rx, repl in _REDACT_PATTERNS:
        out = rx.sub(repl, out)
    return out


def mint_ephemeral_access_token(oauth_path: str | pathlib.Path = DEFAULT_MAC_OAUTH) -> dict[str, Any]:
    """Exchange local refresh_token for a single-use ~1h access_token (never leaves Mac with refresh token)."""
    cfg = json.loads(pathlib.Path(oauth_path).expanduser().read_text("utf-8"))
    body = urllib.parse.urlencode(
        {
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "refresh_token": cfg["refresh_token"],
            "grant_type": "refresh_token",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        TOKEN_URL,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    now = time.time()
    return {
        "mode": "ephemeral_access_token",
        "access_token": data["access_token"],
        "expires_at": now + float(data.get("expires_in", 3600)),
        "scope": data.get("scope", cfg.get("scope", "")),
        "minted_at": now,
    }


def write_secret_json(path: str | pathlib.Path, payload: dict[str, Any]) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, p)


def shred_file(path: str | pathlib.Path) -> None:
    """Overwrite and unlink a local credential file cleanly."""
    p = pathlib.Path(path)
    if not p.exists():
        return
    try:
        size = p.stat().st_size
        with p.open("r+b") as fh:
            fh.write(b"\x00" * max(size, 64))
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        pass
    try:
        p.unlink()
    except OSError:
        pass


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HeadlessDriveClient:
    """Thread-safe Google Drive API v3 client backed by an ephemeral token or drive.file OAuth JSON."""

    def __init__(self, cred_path: str | pathlib.Path) -> None:
        self.cred_path = pathlib.Path(cred_path).expanduser()
        cfg = json.loads(self.cred_path.read_text("utf-8"))
        self._lock = threading.Lock()
        self._access_token: str = cfg.get("access_token", "")
        self._expires_at: float = float(cfg.get("expires_at", 0.0))
        self._client_id: str = cfg.get("client_id", "")
        self._client_secret: str = cfg.get("client_secret", "")
        self._refresh_token: str = cfg.get("refresh_token", "")
        if not self._access_token and not self._refresh_token:
            raise ValueError(f"Credential file {self.cred_path} has neither access_token nor refresh_token")

    def token(self) -> str:
        with self._lock:
            now = time.time()
            if self._access_token and now < self._expires_at - 90:
                return self._access_token
            if not self._refresh_token:
                if self._access_token and now < self._expires_at - 10:
                    return self._access_token
                raise RuntimeError("Ephemeral Drive access token expired and no refresh_token is loaded")
            body = urllib.parse.urlencode(
                {
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "refresh_token": self._refresh_token,
                    "grant_type": "refresh_token",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                TOKEN_URL,
                data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self._access_token = data["access_token"]
            self._expires_at = now + float(data.get("expires_in", 3600))
            return self._access_token

    def _json_req(
        self,
        method: str,
        url: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: int = 120,
    ) -> dict[str, Any]:
        for attempt in range(5):
            hdrs = {"Authorization": f"Bearer {self.token()}"}
            if headers:
                hdrs.update(headers)
            req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read()
                    return json.loads(raw.decode("utf-8")) if raw else {}
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(min(30, 2**attempt))
                    continue
                detail = redact(exc.read().decode("utf-8", errors="replace")[:300])
                raise RuntimeError(f"Drive API HTTP {exc.code} on {method}: {detail}") from None
            except urllib.error.URLError:
                if attempt < 4:
                    time.sleep(min(30, 2**attempt))
                    continue
                raise
        raise RuntimeError("Drive API request exhausted retries")

    def stat(self, file_id: str) -> dict[str, Any]:
        params = urllib.parse.urlencode({"fields": "id,name,mimeType,size,md5Checksum,modifiedTime,parents"})
        return self._json_req("GET", f"{DRIVE_API}/{urllib.parse.quote(file_id)}?{params}")

    def list_children(self, folder_id: str, page_size: int = 200) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            q: dict[str, Any] = {
                "q": f"'{folder_id}' in parents and trashed = false",
                "fields": "nextPageToken,files(id,name,mimeType,size,md5Checksum,modifiedTime)",
                "pageSize": page_size,
            }
            if page_token:
                q["pageToken"] = page_token
            res = self._json_req("GET", f"{DRIVE_API}?{urllib.parse.urlencode(q)}")
            out.extend(res.get("files", []))
            page_token = res.get("nextPageToken")
            if not page_token:
                break
        return out

    def ensure_folder(self, parent_id: str, name: str) -> str:
        for item in self.list_children(parent_id):
            if item.get("name") == name and item.get("mimeType") == "application/vnd.google-apps.folder":
                return item["id"]
        meta = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_id],
        }
        res = self._json_req(
            "POST",
            f"{DRIVE_API}?fields=id",
            body=json.dumps(meta).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return res["id"]

    def resolve_hot_export_days(self) -> list[tuple[str, str]]:
        """Return sorted [(day_str, folder_id)] across both catbird-lake/hot-export and catbird-intel-hot-export."""
        by_day: dict[str, str] = {}
        for root_key in ("hot_export_archive", "hot_export_live"):
            for item in self.list_children(DRIVE_IDS[root_key]):
                name = item.get("name", "")
                if name.startswith("day=") and item.get("mimeType") == "application/vnd.google-apps.folder":
                    by_day[name.split("=", 1)[1]] = item["id"]
        return sorted(by_day.items())

    def download_file(
        self,
        file_id: str,
        dst_path: str | pathlib.Path,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
        chunk_bytes: int = 8 << 20,
    ) -> dict[str, Any]:
        dst = pathlib.Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        url = f"{DRIVE_API}/{urllib.parse.quote(file_id)}?alt=media"
        t0 = time.monotonic()
        total = 0
        h = hashlib.sha256()
        for attempt in range(5):
            total = 0
            h = hashlib.sha256()
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.token()}"})
            try:
                with urllib.request.urlopen(req, timeout=600) as resp, part.open("wb") as fh:
                    while True:
                        buf = resp.read(chunk_bytes)
                        if not buf:
                            break
                        fh.write(buf)
                        h.update(buf)
                        total += len(buf)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                if attempt < 4:
                    time.sleep(min(30, 2**attempt))
                    continue
                raise RuntimeError(f"Drive download failed for {file_id}: {redact(str(exc))}") from None
        elapsed = max(time.monotonic() - t0, 1e-6)
        digest = h.hexdigest()
        if expected_size is not None and total != expected_size:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Drive download size mismatch for {file_id}: got {total}, expected {expected_size}")
        if expected_sha256 is not None and digest != expected_sha256:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Drive download SHA-256 mismatch for {file_id}: got {digest}, expected {expected_sha256}")
        os.replace(part, dst)
        return {
            "file_id": file_id,
            "path": str(dst),
            "bytes": total,
            "sha256": digest,
            "seconds": round(elapsed, 3),
            "mb_per_sec": round((total / (1024 * 1024)) / elapsed, 2),
        }

    def upload_file(
        self,
        parent_id: str,
        src_path: str | pathlib.Path,
        remote_name: str | None = None,
        overwrite: bool = True,
        chunk_bytes: int = 16 << 20,
    ) -> dict[str, Any]:
        src = pathlib.Path(src_path)
        name = remote_name or src.name
        size = src.stat().st_size
        existing = next((c for c in self.list_children(parent_id) if c.get("name") == name), None)
        if existing is not None:
            if not overwrite:
                raise FileExistsError(f"Drive file {name} already exists in {parent_id}")
            self._json_req("DELETE", f"{DRIVE_API}/{urllib.parse.quote(existing['id'])}")

        t0 = time.monotonic()
        meta = {"name": name, "parents": [parent_id]}
        init_req = urllib.request.Request(
            f"{UPLOAD_API}?uploadType=resumable&fields=id,size,md5Checksum",
            data=json.dumps(meta).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.token()}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(size),
            },
            method="POST",
        )
        with urllib.request.urlopen(init_req, timeout=60) as resp:
            session_uri = resp.headers["Location"]

        resp_obj: dict[str, Any] = {}
        if size == 0:
            put_req = urllib.request.Request(session_uri, data=b"", headers={"Content-Length": "0"}, method="PUT")
            with urllib.request.urlopen(put_req, timeout=60) as resp:
                raw = resp.read()
                resp_obj = json.loads(raw.decode("utf-8")) if raw else {}
        else:
            with src.open("rb") as fh:
                offset = 0
                while offset < size:
                    chunk = fh.read(chunk_bytes)
                    end = offset + len(chunk) - 1
                    for attempt in range(5):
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
                                raw = resp.read()
                                if raw:
                                    resp_obj = json.loads(raw.decode("utf-8"))
                            break
                        except urllib.error.HTTPError as exc:
                            if exc.code == 308:
                                break
                            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                                time.sleep(min(30, 2**attempt))
                                continue
                            raise RuntimeError(
                                f"Drive upload HTTP {exc.code} at offset {offset}: "
                                f"{redact(exc.read().decode('utf-8', errors='replace')[:250])}"
                            ) from None
                    offset += len(chunk)
        elapsed = max(time.monotonic() - t0, 1e-6)
        fid = resp_obj.get("id")
        if not fid:
            raise RuntimeError(f"Drive upload for {name} did not return a file id")
        info = self.stat(fid)
        remote_size = int(info.get("size", -1))
        if remote_size != size:
            raise RuntimeError(f"Drive upload size mismatch for {name}: remote={remote_size} local={size}")
        return {
            "file_id": fid,
            "name": name,
            "bytes": size,
            "sha256": sha256_file(src),
            "md5": info.get("md5Checksum"),
            "seconds": round(elapsed, 3),
            "mb_per_sec": round((size / (1024 * 1024)) / elapsed, 2) if size else 0.0,
        }
