#!/usr/bin/env python3
"""Hardware-aware bounded <=3-unit Colab smoke test + 1-shard benchmark for Job A & Job B.

Supports:
  - `--gpu G4` (96 GB Blackwell RTX PRO 6000) or `--gpu A100 --high-mem` (80 GB):
      Benchmarks Drive I/O + Job A teacher (`CBV2_TEACHER=qwen4-35b-a3b-fp8` or `inkling-2-mini`
      via vLLM) on 512 real multilingual posts + Job A students (`me5-small` & `mmbert-small`
      selective-INT8 ONNX) + Job B (`embeddinggemma-2` + `eg2-m2v-bsky-256d`) + Drive writeback.
  - `--gpu L4` (22.5 GB Ada):
      Benchmarks Drive I/O + Job B (`embeddinggemma-2` + `eg2-m2v-bsky-256d` on 10,000 real
      hot-export posts) + Job A student training & selective-INT8 ONNX export + Drive writeback
      (records explicit VRAM guard for 40GB+ Qwen4 / 32GB+ Inkling-2-Mini teachers).

Run from host terminal via `colab_runner.py` (with `--config /tmp/colab-swarm-worker.json --cap 3.0`).
"""
from __future__ import annotations

import collections
import gc
import importlib.metadata as md
import json
import os
import pathlib
import subprocess
import sys
import time
import traceback
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = pathlib.Path(os.environ.get("CBV2_ROOT", "/content/catbird_v2"))
OUT = pathlib.Path(os.environ.get("CBV2_OUT", str(ROOT / "out")))
DRIVE_CRED = pathlib.Path(os.environ.get("CBV2_DRIVE_CRED", str(ROOT / ".drive_auth.json")))
TEACHER_KEY = os.environ.get("CBV2_TEACHER", "qwen4-35b-a3b-fp8")  # or "inkling-2-mini" or "skip"
TEACHER_N = int(os.environ.get("CBV2_TEACHER_N", "512"))
JOB_B_N = int(os.environ.get("CBV2_JOB_B_N", "10000"))
JOB_B_BS = int(os.environ.get("CBV2_JOB_B_BS", "256"))
SKIP_JOB_B = os.environ.get("CBV2_SKIP_JOB_B", "0") == "1"

sys.path.insert(0, str(ROOT))
import drive_io as DIO  # noqa: E402
import job_a_health as JA  # noqa: E402
import job_b_embedder as JB  # noqa: E402


def pkg_ver(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def sh(cmd: list[str], timeout: int = 600) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as exc:
        return -1, str(exc)


def ensure_deps(need_vllm_teacher: str | None) -> dict[str, Any]:
    from packaging.version import Version

    t0 = time.monotonic()
    pkgs: list[str] = []
    for pkg in ("onnx", "onnxruntime", "onnxscript", "tiktoken"):
        if pkg_ver(pkg) is None:
            pkgs.append(pkg)
    st_v = pkg_ver("sentence-transformers")
    if st_v is None or Version(st_v) < Version("6.2.0"):
        pkgs.append("sentence-transformers>=6.2.0")
    tf_v = pkg_ver("transformers")
    if tf_v is None or Version(tf_v) < Version("5.27.0"):
        pkgs.append("transformers>=5.27.0")

    rc, out = 0, ""
    if pkgs:
        rc, out = sh(["uv", "pip", "install", "--system", "-q", *pkgs], timeout=300)
        if rc != 0:
            rc, out = sh([sys.executable, "-m", "pip", "install", "-q", *pkgs], timeout=300)

    vllm_install: dict[str, Any] = {"skipped": need_vllm_teacher is None}
    if need_vllm_teacher and rc == 0:
        vt0 = time.monotonic()
        if need_vllm_teacher == "qwen4-35b-a3b-fp8":
            vcmd = [
                "uv", "pip", "install", "--system", "-q", "--pre",
                "--extra-index-url", "https://wheels.vllm.ai/nightly",
                "vllm>=0.35.0rc1",
            ]
        else:
            vcmd = ["uv", "pip", "install", "--system", "-q", "vllm>=0.35.0"]
        vrc, vout = sh(vcmd, timeout=420)
        vllm_install = {"cmd": vcmd, "rc": vrc, "seconds": round(time.monotonic() - vt0, 2), "tail": vout[-400:] if vrc != 0 else ""}

    return {
        "requested": pkgs,
        "rc": rc,
        "seconds": round(time.monotonic() - t0, 2),
        "tail": out[-400:] if rc != 0 else "",
        "vllm_install": vllm_install,
        "installed_versions": {
            p: pkg_ver(p)
            for p in ("torch", "transformers", "sentence-transformers", "vllm", "tiktoken", "pyarrow", "onnx", "onnxruntime", "numpy")
        },
    }


def spearman_1d(a: list[float], b: list[float]) -> float | None:
    import numpy as np

    if len(a) < 10:
        return None
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if np.std(xa) < 1e-12 or np.std(xb) < 1e-12:
        return None
    ra = np.argsort(np.argsort(xa)).astype(np.float64)
    rb = np.argsort(np.argsort(xb)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return round(float(np.dot(ra, rb) / max(np.linalg.norm(ra) * np.linalg.norm(rb), 1e-12)), 4)


def run() -> int:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    work = ROOT / "work"
    work.mkdir(parents=True, exist_ok=True)

    host_ram_gb = round((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3), 2)
    receipt: dict[str, Any] = {
        "schema": "catbird-colab-v2-smoke-bench",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "host_ram_gb": host_ram_gb,
        "cpu_count": os.cpu_count(),
        "nvidia_smi": sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])[1],
        "preinstalled": {
            p: pkg_ver(p)
            for p in ("torch", "transformers", "sentence-transformers", "vllm", "pyarrow", "onnx", "onnxruntime", "numpy")
        },
    }
    print("[smoke] runtime:", json.dumps(receipt), flush=True)

    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU available on Colab runtime")
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        receipt["gpu_name"] = torch.cuda.get_device_name(0)
        receipt["vram_gb"] = vram_gb
        receipt["cuda_version"] = torch.version.cuda
        receipt["compute_capability"] = list(torch.cuda.get_device_capability(0))

        # Check whether requested modern teacher fits on this GPU
        run_teacher = None
        if TEACHER_KEY != "skip" and TEACHER_KEY in JA.TEACHER_SPECS:
            fits, why = JA.check_teacher_hardware_fit(TEACHER_KEY, vram_gb, host_ram_gb)
            receipt["teacher_fit_check"] = {"teacher": TEACHER_KEY, "fits": fits, "reason": why}
            if fits:
                run_teacher = TEACHER_KEY
            else:
                print(f"[smoke] skipping {TEACHER_KEY} on this GPU: {why}", flush=True)

        # 1. Dependencies
        receipt["deps"] = ensure_deps(run_teacher)
        print("[smoke] deps:", json.dumps(receipt["deps"]), flush=True)

        # 2. Non-interactive Google Drive READ benchmark ($0 GCS egress)
        dc = DIO.HeadlessDriveClient(DRIVE_CRED)
        health_pq = work / "phase3_health_training_150k_v1_unlabeled.parquet"
        dl_health = dc.download_file(DIO.DRIVE_IDS["health_150k_parquet"], health_pq, expected_sha256=DIO.HEALTH_150K_SHA256)
        hot_days = dc.resolve_hot_export_days()
        latest_day, latest_fid = hot_days[-1]
        latest_files = {c["name"]: c for c in dc.list_children(latest_fid)}
        posts_pq = work / f"{latest_day}_posts.parquet"
        dl_posts = dc.download_file(latest_files["posts.parquet"]["id"], posts_pq)

        import pyarrow.parquet as pq

        ptbl = pq.read_table(posts_pq, columns=["text", "langs", "is_deleted"])
        clean_dec_texts: list[str] = []
        lang_counts: collections.Counter[str] = collections.Counter()
        for tx, lg, isd in zip(ptbl["text"].to_pylist(), ptbl["langs"].to_pylist(), ptbl["is_deleted"].to_pylist()):
            if isd or not tx:
                continue
            s = tx.strip()
            if len(s) >= 12:
                clean_dec_texts.append(s)
                lang_counts[str(lg[0]).lower().split("-")[0] if lg else "<empty>"] += 1

        receipt["drive_read"] = {
            "health_150k": dl_health,
            "hot_export_days_visible": len(hot_days),
            "hot_export_range": [hot_days[0][0], hot_days[-1][0]],
            "latest_day": latest_day,
            "latest_posts_download": dl_posts,
            "latest_posts_total_rows": ptbl.num_rows,
            "latest_posts_clean_ge12chars": len(clean_dec_texts),
            "latest_posts_top_langs": lang_counts.most_common(10),
        }
        del ptbl
        gc.collect()
        print("[smoke] Drive read done:", json.dumps({k: v for k, v in receipt["drive_read"].items() if k != "latest_posts_top_langs"}), flush=True)

        # 3. Job A: 1-shard modern teacher (Qwen4-35B-A3B-FP8 or Inkling-2-Mini) if hardware fits
        ja_dir = work / "job_a"
        labeled_rows: list[dict[str, Any]] = []
        if run_teacher:
            try:
                teacher_rec = JA.label_with_vllm_teacher(
                    teacher_key=run_teacher,
                    input_parquet=health_pq,
                    out_dir=ja_dir,
                    shard_size=TEACHER_N,
                    limit=TEACHER_N,
                )
                labeled_rows = [
                    json.loads(line)
                    for line in (ja_dir / "labels_shard_0000.jsonl").read_text("utf-8").splitlines()
                    if line.strip()
                ]
                valid = [r for r in labeled_rows if r.get("teacher_politicalness") is not None]
                teacher_rec["spearman_vs_regex_pol"] = spearman_1d(
                    [r["teacher_politicalness"] for r in valid],
                    [float(r.get("regex_baseline_politicalness") or 0.0) for r in valid],
                )
                receipt["job_a_teacher"] = teacher_rec
            except Exception as exc:
                receipt["job_a_teacher"] = {"error": f"{type(exc).__name__}: {DIO.redact(str(exc))}", "traceback": DIO.redact(traceback.format_exc()[-1000:])}
                gc.collect()
                torch.cuda.empty_cache()

        # 4. Job A student 1-shard timing + selective-INT8 ONNX export & parity gate
        # If running on L4 without teacher labels, use clearly-tagged regex_baseline proxy targets for timing/export bench ONLY
        student_rows = labeled_rows
        student_target_kind = f"real_teacher:{run_teacher}" if labeled_rows else "timing_and_onnx_parity_proxy_only"
        if not student_rows:
            raw_h = pq.read_table(health_pq).slice(0, TEACHER_N).to_pylist()
            student_rows = [
                {
                    **r,
                    "teacher_politicalness": float(r.get("regex_baseline_politicalness") or 0.05),
                    "teacher_outraged": float(r.get("regex_baseline_heat") or 0.05),
                    "teacher_critical": float(r.get("regex_baseline_heat") or 0.05),
                    "teacher_engagement_bait": float(r.get("regex_baseline_engagement_bait") or 0.05),
                    "teacher_spam": float(r.get("regex_baseline_spam") or 0.05),
                }
                for r in raw_h
            ]

        receipt["job_a_students"] = {"target_kind": student_target_kind}
        for bk in ("me5-small", "mmbert-small"):
            try:
                s_rec = JA.train_student(
                    labeled_rows=student_rows,
                    out_dir=ja_dir / f"student_{bk}",
                    backbone_key=bk,
                    epochs=3,
                    batch_size=32,
                    max_length=128,
                )
                receipt["job_a_students"][bk] = s_rec
            except Exception as exc:
                receipt["job_a_students"][bk] = {"error": f"{type(exc).__name__}: {DIO.redact(str(exc))}"}
                gc.collect()
                torch.cuda.empty_cache()

        # 5. Job B: 1-shard EmbeddingGemma-2 + static-MLP (`eg2-m2v-bsky-256d`) on Drive hot-export posts
        if SKIP_JOB_B:
            receipt["job_b_skipped"] = True
        else:
            try:
                jb_texts = clean_dec_texts[:JOB_B_N]
                t_eg0 = time.monotonic()
                eg_model, eg_prompt = JB.load_eg2_teacher("cuda")
                eg_load_s = round(time.monotonic() - t_eg0, 2)
                eg_tok = JB.eg2_tokenizer(eg_model)
                eg_vecs, eg_stats = JB.embed_texts_eg2(eg_model, eg_prompt, jb_texts, batch_size=JOB_B_BS)
                eg_stats["load_seconds"] = eg_load_s
                receipt["job_b_eg2_teacher"] = eg_stats

                del eg_model
                gc.collect()
                torch.cuda.empty_cache()

                receipt["job_b_student"] = JB.distill_static_mlp(
                    texts=jb_texts,
                    teacher_vecs=eg_vecs,
                    tokenizer=eg_tok,
                    out_dir=work / "job_b",
                    compact_vocab=32768,
                    max_length=96,
                    epochs=20,
                    batch_size=256,
                )
            except Exception as exc:
                receipt["job_b_error"] = {"error": f"{type(exc).__name__}: {DIO.redact(str(exc))}", "traceback": DIO.redact(traceback.format_exc()[-1000:])}

        # 6. Non-interactive Google Drive WRITE verification
        receipt["total_script_seconds"] = round(time.monotonic() - t0, 2)
        receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        receipt["status"] = "ok"
        out_receipt = OUT / "smoke_bench_receipt.json"
        out_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        runs_fid = dc.ensure_folder(DIO.DRIVE_IDS["catbird_lake"], "colab-runs")
        smoke_fid = dc.ensure_folder(runs_fid, f"smoke-{time.strftime('%Y%m%d', time.gmtime())}")
        up_info = dc.upload_file(smoke_fid, out_receipt, remote_name="smoke_bench_receipt.json", overwrite=True)
        receipt["drive_write"] = {"folder_id": smoke_fid, **up_info}
        out_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("[smoke] Drive write verified:", json.dumps(receipt["drive_write"]), flush=True)
        return 0
    except Exception as exc:
        receipt["status"] = "error"
        receipt["error"] = f"{type(exc).__name__}: {DIO.redact(str(exc))}"
        receipt["traceback"] = DIO.redact(traceback.format_exc()[-1500:])
        receipt["total_script_seconds"] = round(time.monotonic() - t0, 2)
        (OUT / "smoke_bench_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("[smoke] ERROR:", receipt["error"], flush=True)
        return 1
    finally:
        DIO.shred_file(DRIVE_CRED)


if __name__ == "__main__":
    raise SystemExit(run())
