#!/usr/bin/env python3
"""Safe headless Colab CLI runner for Catbird ML jobs (Job A, Job B, and smoke benchmarks).

Hard safety invariants enforced in code:
  1. Isolated session state: ALWAYS passes `--config <state_file>` (default /tmp/colab-swarm-worker.json).
  2. Strict GPU allowlist: ONLY accepts {L4, T4, A100, G4, H100}; refuses any unknown value so
     `colab` can NEVER silently fall back to A100.
  3. Spend gate: PRINT-ONLY dry-run unless `--execute` is passed; refuses `--cap > 3.0` unless
     `--approve-spend` is explicitly provided.
  4. Zero interactive TTY commands: NEVER invokes `colab auth`, `drivemount`, `repl`, or `console`.
  5. Credential hygiene: for runs <= 3.0 units (or --ephemeral-drive-token), mints a 1-hour
     access_token locally from `~/.config/catbird-intel/drive-oauth.json` and uploads ONLY that
     single-use token via `colab upload` (never on CLI args or `--env`). Refresh token never
     touches the VM on short runs.
  6. Leak-proof teardown: traps SIGINT/SIGTERM/SIGHUP and wraps execution in try/finally to
     ALWAYS stop its named session, record `colab usage` before/during/after, and assert
     `Active assignments: 0` (or zero remaining sessions created by this run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drive_io as DIO  # noqa: E402

ALLOWED_GPUS: dict[str, float] = {
    "T4": 1.19,
    "L4": 2.73,   # Live-measured on Josh's account 2026-12-09 (was 1.54/h in Oct 2026)
    "A100": 5.40,
    "G4": 8.90,   # RTX PRO 6000 96GB Blackwell, 48 vCPU (probed 2026-10-29; re-measured live every run)
    "H100": 11.50,
}
DEFAULT_COLAB_BIN = os.path.expanduser("~/.local/bin/colab")
DEFAULT_CONFIG_PATH = "/tmp/colab-swarm-worker.json"
REMOTE_ROOT = "/content/catbird_v2"
UPLOAD_CHUNK_BYTES = 12 * 1024 * 1024  # <=16 MiB avoids Colab contents-API HTTP 500
SMOKE_CAP_LIMIT = 3.0

_BAL_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units")
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr")
_ACTIVE_RE = re.compile(r"Active assignments:\s*([0-9]+)")
_CAPACITY_ERR_MARKERS = (
    "service unavailable",
    "503",
    "502",
    "resource exhausted",
    "resource_exhausted",
    "no capacity",
    "cannot currently connect",
    "quota exceeded",
    "too many requests",
    "429",
)


def parse_usage(text: str) -> dict[str, Any]:
    bal = _BAL_RE.search(text or "")
    rate = _RATE_RE.search(text or "")
    act = _ACTIVE_RE.search(text or "")
    return {
        "balance": float(bal.group(1)) if bal else None,
        "rate_per_hour": float(rate.group(1)) if rate else None,
        "active_assignments": int(act.group(1)) if act else None,
    }


def is_transient_capacity_error(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _CAPACITY_ERR_MARKERS)


def resolve_gpu_candidates(gpu: str | None, gpu_fallback: str | list[str] | None = None) -> list[str]:
    """Build ordered, deduplicated GPU candidate list from --gpu and/or --gpu-fallback."""
    ordered: list[str] = []
    if gpu:
        ordered.append(gpu.strip())
    if gpu_fallback:
        items = gpu_fallback.split(",") if isinstance(gpu_fallback, str) else list(gpu_fallback)
        for item in items:
            cleaned = item.strip()
            if cleaned and cleaned not in ordered:
                ordered.append(cleaned)
    if not ordered:
        ordered = ["L4"]
    return ordered


def validate_launch_args(gpu: str, cap: float, approve_spend: bool) -> float:
    if gpu not in ALLOWED_GPUS:
        raise ValueError(
            f"Refusing unrecognized --gpu {gpu!r}; allowed: {sorted(ALLOWED_GPUS)} "
            "(colab CLI silently falls back to A100 on unknown names)"
        )
    if cap <= 0:
        raise ValueError(f"--cap must be > 0, got {cap}")
    if cap > SMOKE_CAP_LIMIT and not approve_spend:
        raise ValueError(
            f"Refusing --cap {cap} > {SMOKE_CAP_LIMIT} compute units without explicit --approve-spend "
            "(Red-tier spend gate)"
        )
    return ALLOWED_GPUS[gpu]


def validate_gpu_candidates(candidates: list[str], cap: float, approve_spend: bool) -> list[tuple[str, float]]:
    if not candidates:
        raise ValueError("At least one GPU candidate is required")
    return [(cand, validate_launch_args(cand, cap, approve_spend)) for cand in candidates]


def chunk_file(src: pathlib.Path, out_dir: pathlib.Path, chunk_size: int = UPLOAD_CHUNK_BYTES) -> list[pathlib.Path]:
    if src.stat().st_size <= chunk_size:
        return [src]
    parts: list[pathlib.Path] = []
    with src.open("rb") as fh:
        idx = 0
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            part_path = out_dir / f"{src.name}.part.{idx:04d}"
            part_path.write_bytes(buf)
            parts.append(part_path)
            idx += 1
    return parts


class ColabSessionRunner:
    def __init__(
        self,
        *,
        colab_bin: str = DEFAULT_COLAB_BIN,
        config_path: str = DEFAULT_CONFIG_PATH,
        gpu: str | None = "L4",
        gpu_fallback: str | list[str] | None = None,
        high_mem: bool = False,
        cap: float = 3.0,
        approve_spend: bool = False,
        execute: bool = False,
        out_dir: pathlib.Path,
        session_prefix: str = "cbv2",
        retries_per_gpu: int | None = None,
        retry_delay_s: float = 10.0,
    ) -> None:
        self.gpu_candidates = resolve_gpu_candidates(gpu, gpu_fallback)
        validated = validate_gpu_candidates(self.gpu_candidates, cap, approve_spend)
        self.gpu, self.est_rate = validated[0]
        self.auto_high_mem_a100 = bool(gpu_fallback)
        self.base_high_mem = high_mem
        self.high_mem = self._high_mem_for_gpu(self.gpu)
        self.colab_bin = colab_bin
        self.config_path = config_path
        self.cap = cap
        self.execute = execute
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.session_prefix = session_prefix
        self.retries_per_gpu = (
            max(1, int(retries_per_gpu))
            if retries_per_gpu is not None
            else (2 if len(self.gpu_candidates) > 1 else 3)
        )
        self.retry_delay_s = max(0.0, float(retry_delay_s))
        self._ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self.session_name = f"{session_prefix}-{self.gpu.lower()}-{self._ts}"
        self.live = False
        self.log_path = self.out_dir / f"{self.session_name}.driver.log"

    def _high_mem_for_gpu(self, gpu: str) -> bool:
        return self.base_high_mem or (self.auto_high_mem_a100 and gpu == "A100")

    def _run_cli(
        self,
        *args: str,
        timeout: int = 300,
        stream: bool = False,
        extra_log_path: pathlib.Path | None = None,
    ) -> tuple[int, str]:
        cmd = [self.colab_bin, "--config", self.config_path, *args]
        rendered = DIO.redact("+ " + shlex.join(cmd))
        print(rendered, flush=True)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(rendered + "\n")
        if not self.execute:
            return 0, "[dry-run]"
        if not stream:
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
                out = DIO.redact((proc.stdout or "") + (proc.stderr or ""))
                rc = proc.returncode
            except subprocess.TimeoutExpired as exc:
                stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                out = DIO.redact(stdout + stderr + f"\n[runner] CLI timeout after {timeout}s")
                rc = 124
            with self.log_path.open("a", encoding="utf-8") as log:
                log.write(out + "\n")
            return rc, out

        # Live-streaming execution: redact and tee each line immediately to terminal + driver.log (+ exec.log)
        chunks: list[str] = []
        timed_out = threading.Event()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
            start_new_session=True,
        )

        def _kill_on_timeout() -> None:
            timed_out.set()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass
            time.sleep(2.0)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass

        timer = threading.Timer(float(timeout), _kill_on_timeout)
        timer.daemon = True
        timer.start()
        extra_fh = extra_log_path.open("a", encoding="utf-8") if extra_log_path is not None else None
        try:
            with self.log_path.open("a", encoding="utf-8") as log_fh:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    redacted = DIO.redact(raw_line)
                    chunks.append(redacted)
                    sys.stdout.write(redacted)
                    sys.stdout.flush()
                    log_fh.write(redacted)
                    log_fh.flush()
                    if extra_fh is not None:
                        extra_fh.write(redacted)
                        extra_fh.flush()
            proc.wait()
            if timed_out.is_set():
                msg = f"\n[runner] CLI timeout after {timeout}s\n"
                chunks.append(msg)
                sys.stdout.write(msg)
                sys.stdout.flush()
                with self.log_path.open("a", encoding="utf-8") as log_fh:
                    log_fh.write(msg)
                if extra_fh is not None:
                    extra_fh.write(msg)
                    extra_fh.flush()
                rc = 124
            else:
                rc = int(proc.returncode or 0)
        finally:
            timer.cancel()
            if proc.stdout is not None:
                proc.stdout.close()
            if extra_fh is not None:
                extra_fh.close()
        return rc, "".join(chunks)

    def _upload_one(self, local_path: pathlib.Path, remote_path: str, tmp_dir: pathlib.Path) -> None:
        parts = chunk_file(local_path, tmp_dir)
        if len(parts) == 1 and parts[0] == local_path:
            rc, out = self._run_cli("upload", "-s", self.session_name, str(local_path), remote_path, timeout=300)
            if rc != 0:
                raise RuntimeError(f"colab upload failed for {local_path.name}: {out[-400:]}")
            return
        for part in parts:
            rc, out = self._run_cli(
                "upload", "-s", self.session_name, str(part), f"{remote_path}.{part.name.split('.part.')[1]}", timeout=300
            )
            if rc != 0:
                raise RuntimeError(f"colab chunk upload failed for {part.name}: {out[-400:]}")
        join_script = tmp_dir / f"_join_{local_path.name}.py"
        join_script.write_text(
            "import glob, os, shutil\n"
            f"dst = {remote_path!r}\n"
            "parts = sorted(glob.glob(dst + '.[0-9][0-9][0-9][0-9]'))\n"
            "assert parts, f'No parts for {dst}'\n"
            "with open(dst + '.tmp', 'wb') as out:\n"
            "    for p in parts:\n"
            "        with open(p, 'rb') as fh:\n"
            "            shutil.copyfileobj(fh, out)\n"
            "os.replace(dst + '.tmp', dst)\n"
            "for p in parts:\n"
            "    os.remove(p)\n"
            "print('joined', dst, os.path.getsize(dst))\n",
            encoding="utf-8",
        )
        rc, out = self._run_cli("exec", "-s", self.session_name, "-f", str(join_script), "--timeout", "180", timeout=240)
        if rc != 0:
            raise RuntimeError(f"Remote chunk join failed for {remote_path}: {out[-400:]}")

    def stop_if_live(self, reason: str = "normal") -> None:
        if not self.live:
            return
        print(f"[runner] stopping session {self.session_name} ({reason})", flush=True)
        self._run_cli("stop", "-s", self.session_name, timeout=180)
        self.live = False

    def run_job(
        self,
        *,
        entry_script: pathlib.Path,
        extra_files: list[pathlib.Path],
        env_vars: dict[str, str],
        exec_timeout_s: int,
        download_files: list[tuple[str, pathlib.Path]],
        drive_oauth_path: str = DIO.DEFAULT_MAC_OAUTH,
        drive_mode: str = "ephemeral",  # "ephemeral" | "oauth_file" | "none"
    ) -> dict[str, Any]:
        t0 = time.time()
        receipt: dict[str, Any] = {
            "session": self.session_name,
            "gpu": self.gpu,
            "gpu_candidates": list(self.gpu_candidates),
            "gpu_attempts": [],
            "high_mem": self.high_mem,
            "cap_units": self.cap,
            "config_path": self.config_path,
            "execute": self.execute,
            "entry_script": str(entry_script),
            "drive_mode": drive_mode,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        }

        def _sig_handler(signum: int, _frame: Any) -> None:
            self.stop_if_live(f"signal-{signum}")
            raise SystemExit(128 + signum)

        prev_handlers = {}
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            prev_handlers[sig] = signal.signal(sig, _sig_handler)

        tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="catbird-colab-v2-"))
        ephemeral_cred_file = tmp_dir / ".drive_auth.json"

        try:
            _, u_before = self._run_cli("usage", timeout=60)
            _, s_before = self._run_cli("sessions", timeout=60)
            receipt["usage_before"] = parse_usage(u_before)
            receipt["sessions_before"] = s_before.strip()

            if not self.execute and len(self.gpu_candidates) > 1:
                plan = " -> ".join(
                    f"{g} (--high-mem)" if self._high_mem_for_gpu(g) else g for g in self.gpu_candidates
                )
                print(f"+ [dry-run] gpu fallback order: {plan}", flush=True)

            allocated = False
            last_rc = 1
            last_out = ""
            for cand_idx, cand_gpu in enumerate(self.gpu_candidates):
                cand_high_mem = self._high_mem_for_gpu(cand_gpu)
                cand_session = f"{self.session_prefix}-{cand_gpu.lower()}-{self._ts}"
                self.gpu = cand_gpu
                self.high_mem = cand_high_mem
                self.est_rate = ALLOWED_GPUS[cand_gpu]
                self.session_name = cand_session
                new_args = ["new", "-s", cand_session, "--gpu", cand_gpu]
                if cand_high_mem:
                    new_args.append("--high-mem")

                for attempt in range(1, self.retries_per_gpu + 1):
                    last_rc, last_out = self._run_cli(*new_args, timeout=600)
                    if last_rc == 0:
                        receipt["gpu_attempts"].append(
                            {
                                "gpu": cand_gpu,
                                "high_mem": cand_high_mem,
                                "session": cand_session,
                                "attempt": attempt,
                                "rc": 0,
                            }
                        )
                        allocated = True
                        break

                    # Verify zero orphan assignment landed server-side before any retry or GPU fallback
                    active_after: int | None = None
                    if self.execute:
                        _, chk_s = self._run_cli("sessions", timeout=60)
                        _, chk_u = self._run_cli("usage", timeout=60)
                        active_after = parse_usage(chk_u).get("active_assignments")
                        if active_after != 0:
                            self.live = True
                            receipt["gpu_attempts"].append(
                                {
                                    "gpu": cand_gpu,
                                    "high_mem": cand_high_mem,
                                    "session": cand_session,
                                    "attempt": attempt,
                                    "rc": last_rc,
                                    "active_assignments_after": active_after,
                                }
                            )
                            raise RuntimeError(
                                f"colab new --gpu {cand_gpu} failed (rc={last_rc}) and server did not confirm "
                                f"active_assignments=0 (got {active_after!r}); aborting to prevent orphan leak: {chk_s}"
                            )

                    transient = is_transient_capacity_error(last_out)
                    receipt["gpu_attempts"].append(
                        {
                            "gpu": cand_gpu,
                            "high_mem": cand_high_mem,
                            "session": cand_session,
                            "attempt": attempt,
                            "rc": last_rc,
                            "active_assignments_after": active_after,
                            "transient_capacity": transient,
                            "error_tail": last_out[-300:],
                        }
                    )
                    if not (transient and self.execute):
                        break
                    if attempt < self.retries_per_gpu:
                        print(
                            f"[runner] transient capacity error on {cand_gpu} "
                            f"(attempt {attempt}/{self.retries_per_gpu}, active_assignments=0); "
                            f"retrying in {self.retry_delay_s:.0f}s...",
                            flush=True,
                        )
                        if self.retry_delay_s > 0:
                            time.sleep(self.retry_delay_s)
                        continue
                    if cand_idx + 1 < len(self.gpu_candidates):
                        nxt = self.gpu_candidates[cand_idx + 1]
                        nxt_hm = " (--high-mem)" if self._high_mem_for_gpu(nxt) else ""
                        print(
                            f"[runner] {cand_gpu} unavailable after {attempt} attempt(s) "
                            f"(active_assignments=0); falling back to {nxt}{nxt_hm}...",
                            flush=True,
                        )
                    break

                if allocated:
                    break
                if not is_transient_capacity_error(last_out):
                    break

            if not allocated:
                raise RuntimeError(
                    f"colab new failed across candidate GPUs {self.gpu_candidates} "
                    f"(last gpu={self.gpu}, rc={last_rc}): {last_out[-500:]}"
                )
            self.live = True
            receipt["session"] = self.session_name
            receipt["gpu"] = self.gpu
            receipt["high_mem"] = self.high_mem

            # Capture live burn rate while VM is allocated!
            time.sleep(2 if self.execute else 0)
            _, u_during = self._run_cli("usage", timeout=60)
            receipt["usage_during_alloc"] = parse_usage(u_during)

            # Remote mkdir (Colab contents API will not create parent dirs)
            mkdir_py = tmp_dir / "_mkdir.py"
            mkdir_py.write_text(
                f"import os\nos.makedirs({REMOTE_ROOT!r}, exist_ok=True)\n"
                f"os.makedirs({REMOTE_ROOT + '/out'!r}, exist_ok=True)\nprint('mkdir ok')\n",
                encoding="utf-8",
            )
            rc, out = self._run_cli("exec", "-s", self.session_name, "-f", str(mkdir_py), "--timeout", "120", timeout=180)
            if rc != 0:
                if "WebSocketConnectionClosedException" in out or "WebSocket upgrades are not allowed" in out:
                    raise RuntimeError(
                        "Remote exec blocked by HTTP-only proxy (WebSocket wss:// upgrades rejected). "
                        "Run this exact command from the host terminal outside the sandbox proxy."
                    )
                raise RuntimeError(f"Remote mkdir failed: {out[-400:]}")

            # Upload code modules (drive_io.py + any extra modules + entry script)
            uploads: list[pathlib.Path] = [HERE / "drive_io.py", *extra_files]
            seen: set[str] = set()
            for fpath in uploads:
                key = str(fpath.resolve())
                if key in seen:
                    continue
                seen.add(key)
                self._upload_one(fpath, f"{REMOTE_ROOT}/{fpath.name}", tmp_dir)

            # Upload Drive credentials securely (NEVER in CLI args / --env!)
            if drive_mode == "ephemeral":
                if self.execute:
                    tok_obj = DIO.mint_ephemeral_access_token(drive_oauth_path)
                    DIO.write_secret_json(ephemeral_cred_file, tok_obj)
                    self._upload_one(ephemeral_cred_file, f"{REMOTE_ROOT}/.drive_auth.json", tmp_dir)
                else:
                    print(f"+ [dry-run] mint 1h ephemeral Drive token from {drive_oauth_path} -> {REMOTE_ROOT}/.drive_auth.json", flush=True)
            elif drive_mode == "oauth_file":
                if self.execute:
                    self._upload_one(pathlib.Path(drive_oauth_path).expanduser(), f"{REMOTE_ROOT}/.drive_auth.json", tmp_dir)
                else:
                    print(f"+ [dry-run] upload narrow drive.file OAuth JSON -> {REMOTE_ROOT}/.drive_auth.json", flush=True)

            # Bound exec timeout strictly by unit cap
            live_rate = receipt["usage_during_alloc"].get("rate_per_hour") or self.est_rate
            cap_wall_s = int(round((self.cap / max(live_rate, 0.5)) * 3600 * 0.90))
            bounded_timeout = max(60, min(exec_timeout_s, cap_wall_s))
            receipt["bounded_exec_timeout_s"] = bounded_timeout

            exec_args = ["exec", "-s", self.session_name, "-f", str(entry_script), "--timeout", str(bounded_timeout)]
            merged_env = {
                "CBV2_ROOT": REMOTE_ROOT,
                "CBV2_OUT": f"{REMOTE_ROOT}/out",
                "CBV2_DRIVE_CRED": f"{REMOTE_ROOT}/.drive_auth.json",
                "CBV2_UNIT_CAP": str(self.cap),
                "CBV2_LIVE_RATE": str(live_rate),
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "TOKENIZERS_PARALLELISM": "false",
                **env_vars,
            }
            for k, v in sorted(merged_env.items()):
                exec_args += ["--env", f"{k}={v}"]

            exec_t0 = time.time()
            exec_log_path = self.out_dir / f"{self.session_name}.exec.log"
            if exec_log_path.exists():
                exec_log_path.unlink()
            rc, exec_out = self._run_cli(
                *exec_args,
                timeout=bounded_timeout + 180,
                stream=True,
                extra_log_path=exec_log_path,
            )
            receipt["exec_rc"] = rc
            receipt["exec_seconds"] = round(time.time() - exec_t0, 2)
            if not self.execute:
                exec_log_path.write_text(exec_out, encoding="utf-8")

            # Check live usage again right after compute
            _, u_post_exec = self._run_cli("usage", timeout=60)
            receipt["usage_post_exec"] = parse_usage(u_post_exec)

            # Download requested result artifacts before stopping VM
            downloaded = []
            for remote_p, local_p in download_files:
                local_p.parent.mkdir(parents=True, exist_ok=True)
                d_rc, d_out = self._run_cli("download", "-s", self.session_name, remote_p, str(local_p), timeout=600)
                downloaded.append(
                    {
                        "remote": remote_p,
                        "local": str(local_p),
                        "rc": d_rc,
                        "bytes": local_p.stat().st_size if local_p.exists() else 0,
                        "sha256": DIO.sha256_file(local_p) if local_p.exists() else None,
                    }
                )
            receipt["downloads"] = downloaded
        finally:
            DIO.shred_file(ephemeral_cred_file)
            self.stop_if_live("finally")
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)
            try:
                for p in tmp_dir.iterdir():
                    DIO.shred_file(p)
                tmp_dir.rmdir()
            except OSError:
                pass

        # Mandatory post-stop verification: Active assignments MUST be 0
        time.sleep(2 if self.execute else 0)
        _, s_after = self._run_cli("sessions", timeout=60)
        _, u_after = self._run_cli("usage", timeout=60)
        receipt["sessions_after"] = s_after.strip()
        receipt["usage_after"] = parse_usage(u_after)
        receipt["total_wall_seconds"] = round(time.time() - t0, 2)
        receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        b0 = receipt["usage_before"].get("balance")
        b1 = receipt["usage_after"].get("balance")
        if b0 is not None and b1 is not None:
            receipt["measured_units_spent"] = round(b0 - b1, 4)
        else:
            receipt["measured_units_spent"] = None

        receipt_path = self.out_dir / f"{self.session_name}.runner_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[runner] receipt written: {receipt_path}", flush=True)
        if self.execute:
            active = receipt["usage_after"].get("active_assignments")
            if active != 0:
                raise RuntimeError(f"SAFETY ALERT: Active assignments after stop is {active!r} (expected 0)!")
        return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", required=True, type=pathlib.Path, help="Local Python script to run on Colab VM")
    ap.add_argument("--extra-file", action="append", default=[], type=pathlib.Path, help="Extra module files to upload")
    ap.add_argument("--gpu", default=None, help="Explicit GPU name (L4, T4, A100, G4, H100; default L4 if --gpu-fallback unset)")
    ap.add_argument(
        "--gpu-fallback",
        default=None,
        help="Comma-separated GPU fallback order on 503/capacity errors (e.g. G4,H100,A100; auto-adds --high-mem on A100)",
    )
    ap.add_argument("--high-mem", action="store_true", help="Request high host RAM (e.g. A100-80GB for Qwen4 N-gram table)")
    ap.add_argument("--retries-per-gpu", type=int, default=None, help="Retries per candidate GPU on transient 503 (default 2 w/ fallback, 3 single)")
    ap.add_argument("--cap", type=float, default=3.0, help="Hard compute-unit spend cap (default 3.0)")
    ap.add_argument("--approve-spend", action="store_true", help="Required if --cap > 3.0")
    ap.add_argument("--execute", action="store_true", help="Actually launch Colab VM (default is print-only dry-run)")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Isolated Colab CLI config JSON")
    ap.add_argument("--out-dir", required=True, type=pathlib.Path, help="Local directory for logs, receipts, downloads")
    ap.add_argument("--session-prefix", default="cbv2")
    ap.add_argument("--timeout", type=int, default=1200, help="Exec timeout in seconds")
    ap.add_argument("--drive-mode", choices=["ephemeral", "oauth_file", "none"], default="ephemeral")
    ap.add_argument("--drive-oauth", default=DIO.DEFAULT_MAC_OAUTH)
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env vars for remote script")
    ap.add_argument("--download", action="append", default=[], help="REMOTE_PATH:LOCAL_REL_NAME to download")
    args = ap.parse_args(argv)

    env_map: dict[str, str] = {}
    for item in args.env:
        if "=" not in item:
            raise SystemExit(f"Invalid --env {item!r}; expected KEY=VALUE")
        k, v = item.split("=", 1)
        env_map[k] = v

    downloads: list[tuple[str, pathlib.Path]] = []
    for item in args.download:
        if ":" not in item:
            raise SystemExit(f"Invalid --download {item!r}; expected REMOTE_PATH:LOCAL_NAME")
        rp, ln = item.split(":", 1)
        downloads.append((rp, args.out_dir / ln))

    runner = ColabSessionRunner(
        config_path=args.config,
        gpu=args.gpu,
        gpu_fallback=args.gpu_fallback,
        high_mem=args.high_mem,
        cap=args.cap,
        approve_spend=args.approve_spend,
        execute=args.execute,
        out_dir=args.out_dir,
        session_prefix=args.session_prefix,
        retries_per_gpu=args.retries_per_gpu,
    )
    receipt = runner.run_job(
        entry_script=args.script.resolve(),
        extra_files=[p.resolve() for p in args.extra_file],
        env_vars=env_map,
        exec_timeout_s=args.timeout,
        download_files=downloads,
        drive_oauth_path=args.drive_oauth,
        drive_mode=args.drive_mode,
    )
    print(json.dumps({k: receipt.get(k) for k in ("session", "gpu", "exec_rc", "exec_seconds", "measured_units_spent", "usage_after")}, indent=2))
    return int(receipt.get("exec_rc", 0) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
