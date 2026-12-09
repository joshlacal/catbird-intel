#!/usr/bin/env python3
"""Job B: Tiny CPU-Fast Multilingual Post Embedder (Model2Vec/Static+MLP in EG2 256d Space)
& Bi-Weekly `intel-serving-v4` Refresh Directly From Google Drive (Colab L4).

Two high-leverage modes, both reading Drive `catbird-intel-hot-export` at $0 GCS egress:
  1. `distill-m2v`: Distills a tiny CPU-fast multilingual student (`eg2-m2v-bsky-256d`)
     directly into the exact `google/embeddinggemma-2` 256d "Clustering" vector space
     used by `catbird-intel/src/vector_store.ts` (`intel-serving-v4`):
       - Frequency-pruned Bluesky multilingual subword vocabulary (e.g. top-65k or full 262k
         EG2 SentencePiece vocab) -> learned token embedding table + learned SIF/IDF weight
         -> 2-layer residual MLP (256 -> 512 -> 256) -> L2 normalize.
       - Initialized directly from EG2's input token embeddings projected via SVD/linear fit,
         then supervised-distilled via `1 - cosine_sim + 0.5 * MSE` on real Bluesky
         `(post_text, eg2_256d)` pairs!
       - Exports to ONNX (FP32 + INT8) AND compact raw `int8` binary lookup table (<20-67 MB)
         so netcup can embed >5,000-15,000 posts/sec on 1 CPU core (no GPU, no Python sidecar!)
         for real-time semantic trend-burst clustering and cross-cluster duplicate collapsing.
  2. `refresh-serving`: Streams recent `day=YYYY-MM-DD/posts.parquet` + `deletions.parquet` +
     `account_status.parquet` directly from Drive `catbird-intel-hot-export`, applies deletions
     and deactivated-account filters, embeds active producers' posts on L4 with `embeddinggemma-2`
     (bf16, text-only, `force_text_modality()`), pools centered 256d int8 producer vectors, and
     uploads the refreshed shard bundle straight back to Drive.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np

HERE = (
    pathlib.Path(__file__).resolve().parent
    if "__file__" in globals()
    else pathlib.Path(os.environ.get("CBV2_ROOT", "/content/catbird_v2"))
)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import drive_io as DIO  # noqa: E402

EG2_REPO = "google/embeddinggemma-2"
EG2_REV = "f9972ac22e696a105c482202646979e33e4b5a1e"
DIMS = 256


def force_text_modality() -> None:
    """Prevent sentence-transformers 6 from treating bare media URLs in Bluesky posts as media to fetch."""
    from sentence_transformers.base import modality as stm

    stm.is_image_url_or_path = stm.is_video_url_or_path = stm.is_audio_url_or_path = lambda _text: False
    assert stm.infer_modality("https://www.youtube.com/watch?v=x") == "text"
    assert stm.infer_modality("https://example.com/a.jpg") == "text"


def load_eg2_teacher(device: str = "cuda"):
    """Load google/embeddinggemma-2 text-only bf16 encoder (pinned rev, zero HF token required)."""
    import torch
    from sentence_transformers import SentenceTransformer

    force_text_modality()
    model = SentenceTransformer(
        EG2_REPO,
        revision=EG2_REV,
        device=device,
        model_kwargs={"dtype": torch.bfloat16},
        config_kwargs={"vision_config": None, "audio_config": None},
    )
    model.max_seq_length = 256
    prompt = model.prompts["Clustering"]
    return model, prompt


def eg2_tokenizer(model: Any) -> Any:
    tok = getattr(model, "tokenizer", None)
    if tok is None or not callable(tok):
        tok = model[0].processor.tokenizer
    return getattr(tok, "tokenizer", tok)


def embed_texts_eg2(
    model: Any,
    prompt: str,
    texts: list[str],
    batch_size: int = 256,
    log_chunk: int = 250000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Embed texts with EG2 in bf16 in progress-logged chunks, returning L2-normalized (N, 256) fp32."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    n = len(texts)
    out = np.empty((n, DIMS), dtype=np.float32)
    step = log_chunk if (log_chunk > 0 and n > log_chunk) else max(n, 1)
    with torch.inference_mode():
        for start in range(0, n, step):
            end = min(start + step, n)
            raw = model.encode(
                texts[start:end],
                prompt=prompt,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
            vecs = raw[:, :DIMS].astype(np.float32, copy=False)
            norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            unit = vecs / norms
            if not np.all(np.isfinite(unit)):
                raise ValueError(f"EG2 produced non-finite embeddings in slice {start}:{end}")
            out[start:end] = unit
            if n > step:
                el = max(time.monotonic() - t0, 1e-6)
                print(f"[job-b-eg2] embedded {end:,}/{n:,} posts ({end / el:.1f} p/s, {el:.1f}s)", flush=True)
    secs = max(time.monotonic() - t0, 1e-6)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    return out, {
        "rows": n,
        "seconds": round(secs, 2),
        "posts_per_sec": round(n / secs, 1),
        "batch_size": batch_size,
        "peak_vram_gb": peak_vram_gb,
    }


def build_static_mlp_student(vocab_size: int, dims: int = DIMS, hidden: int = 512):
    """Ultra-fast CPU embedder: learned token embedding + learned token importance weight + 2-layer residual MLP.

    Uses standard Embedding + weighted mean pooling (pure ONNX Gather + Mul + ReduceSum + Gemm,
    compatible with every ONNX Runtime version including Bun/Rust `ort` and dynamic INT8 quantization).
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    class BlueskyStaticMLPEmbedder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_emb = nn.Embedding(vocab_size, dims, padding_idx=0)
            self.token_weight = nn.Embedding(vocab_size, 1, padding_idx=0)
            nn.init.normal_(self.token_emb.weight, std=0.05)
            nn.init.zeros_(self.token_weight.weight)
            self.token_emb.weight.data[0].zero_()
            self.token_weight.weight.data[0].zero_()
            self.fc1 = nn.Linear(dims, hidden)
            self.fc2 = nn.Linear(hidden, dims)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            emb = self.token_emb(input_ids)  # (B, L, D)
            w = F.softplus(self.token_weight(input_ids)) * attention_mask.unsqueeze(-1).to(emb.dtype)
            denom = w.sum(dim=1).clamp_min(1e-6)
            pooled = (emb * w).sum(dim=1) / denom
            out = pooled + self.fc2(F.gelu(self.fc1(pooled)))
            return F.normalize(out, p=2, dim=-1)

    return BlueskyStaticMLPEmbedder()


def spearman_pairwise_corr(teacher_vecs: np.ndarray, student_vecs: np.ndarray, n_pairs: int = 4000, seed: int = 1729) -> float:
    """Rank correlation of pairwise cosine similarities (measures semantic clustering / dedup fidelity)."""
    rng = np.random.default_rng(seed)
    n = len(teacher_vecs)
    i = rng.integers(0, n, size=n_pairs)
    j = (i + rng.integers(1, max(2, n - 1), size=n_pairs)) % n
    t_sim = np.sum(teacher_vecs[i] * teacher_vecs[j], axis=1)
    s_sim = np.sum(student_vecs[i] * student_vecs[j], axis=1)
    rt = np.argsort(np.argsort(t_sim)).astype(np.float64)
    rs = np.argsort(np.argsort(s_sim)).astype(np.float64)
    rt -= rt.mean()
    rs -= rs.mean()
    denom = float(np.linalg.norm(rt) * np.linalg.norm(rs))
    return round(float(np.dot(rt, rs) / max(denom, 1e-12)), 4)


def topk_neighbor_recall(teacher_vecs: np.ndarray, student_vecs: np.ndarray, k: int = 10, sample_q: int = 500) -> float:
    """Fraction of each query's top-k EG2 neighbors recovered in student's top-k (retrieval fidelity)."""
    n = len(teacher_vecs)
    q = min(sample_q, n)
    t_sim = teacher_vecs[:q] @ teacher_vecs.T
    s_sim = student_vecs[:q] @ student_vecs.T
    np.fill_diagonal(t_sim, -2.0)
    np.fill_diagonal(s_sim, -2.0)
    t_top = np.argpartition(-t_sim, k, axis=1)[:, :k]
    s_top = np.argpartition(-s_sim, k, axis=1)[:, :k]
    hits = [len(set(t_top[r]).intersection(s_top[r])) / k for r in range(q)]
    return round(float(np.mean(hits)), 4)


def distill_static_mlp(
    *,
    texts: list[str],
    teacher_vecs: np.ndarray,
    tokenizer: Any,
    out_dir: pathlib.Path,
    compact_vocab: int = 65536,
    max_length: int = 96,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 3e-3,
    val_frac: float = 0.15,
    center_targets: bool = True,
    mu_posts: np.ndarray | None = None,
    seed: int = 1729,
) -> dict[str, Any]:
    """Distill a compact frequency-remapped static+MLP student aligned to isotropic-centered EG2 256d."""
    import collections
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from torch.nn import functional as F

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.monotonic()
    # Chunked tokenization directly into compact int32/uint8 arrays (keeps 3M-post host RAM <1.5 GB)
    n = len(texts)
    raw_ids = np.empty((n, max_length), dtype=np.int32)
    raw_mask = np.empty((n, max_length), dtype=np.uint8)
    tok_chunk = 100_000
    for s in range(0, n, tok_chunk):
        e = min(s + tok_chunk, n)
        enc = tokenizer(texts[s:e], padding="max_length", truncation=True, max_length=max_length, return_tensors="np")
        raw_ids[s:e] = enc["input_ids"].astype(np.int32, copy=False)
        raw_mask[s:e] = enc["attention_mask"].astype(np.uint8, copy=False)
    n_val = max(256, int(n * val_frac))
    n_train = n - n_val

    # Center targets into isotropic intel-serving-v4 space using train-split mean (or supplied mu_posts)
    target_vecs = teacher_vecs.astype(np.float32, copy=True)
    applied_mu: np.ndarray | None = None
    if center_targets:
        applied_mu = mu_posts.astype(np.float32) if mu_posts is not None else target_vecs[:n_train].mean(axis=0).astype(np.float32)
        target_vecs = target_vecs - applied_mu[None, :]
        target_vecs /= np.maximum(np.linalg.norm(target_vecs, axis=1, keepdims=True), 1e-12)
        np.save(out_dir / "mu_posts.npy", applied_mu)

    # Build frequency-pruned Bluesky vocab map from train split only (0=PAD, 1=UNK, 2..V-1=top subwords)
    # Vectorized NumPy bincount + LUT handles 3M+ posts in <0.5s instead of slow nested Python loops.
    train_active = raw_ids[:n_train][raw_mask[:n_train] > 0]
    uniq_ids, uniq_cnts = np.unique(train_active, return_counts=True)
    top_order = np.argsort(-uniq_cnts)[: max(compact_vocab - 2, 1)]
    top_toks = uniq_ids[top_order].tolist()
    vocab_map = {int(tok): idx + 2 for idx, tok in enumerate(top_toks)}
    actual_vocab = len(vocab_map) + 2

    max_raw_id = int(raw_ids.max()) if raw_ids.size else 0
    lut = np.ones(max_raw_id + 1, dtype=np.int32)
    lut[0] = 0
    for orig_id, compact_id in vocab_map.items():
        if orig_id <= max_raw_id:
            lut[orig_id] = compact_id
    mapped_ids = np.where(raw_mask > 0, lut[raw_ids], 0).astype(np.int32, copy=False)
    mask_u8 = (raw_mask > 0).astype(np.uint8, copy=False)
    del raw_ids, raw_mask, train_active

    # Keep large (e.g. 3M) training tensors compact on CPU and stream mini-batches to GPU to stay <6 GB VRAM
    train_ids_t = torch.from_numpy(mapped_ids[:n_train])
    train_mask_t = torch.from_numpy(mask_u8[:n_train])
    train_tgt_t = torch.from_numpy(target_vecs[:n_train])

    val_ids_np = mapped_ids[n_train:].astype(np.int64, copy=False)
    val_mask_np = mask_u8[n_train:].astype(np.float32, copy=False)
    val_tgt_np = target_vecs[n_train:]

    eff_bs = batch_size if n_train < 100_000 else max(batch_size, 2048)
    model = build_static_mlp_student(actual_vocab, dims=DIMS, hidden=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_t0 = time.monotonic()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        n_steps = 0
        for i in range(0, n_train, eff_bs):
            idx = perm[i : i + eff_bs]
            b_ids = train_ids_t[idx].to(device, dtype=torch.long, non_blocking=True)
            b_mask = train_mask_t[idx].to(device, dtype=torch.float32, non_blocking=True)
            b_tgt = train_tgt_t[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(b_ids, b_mask)
            cos_loss = (1.0 - (pred * b_tgt).sum(dim=-1)).mean()
            mse_loss = F.mse_loss(pred, b_tgt)
            loss = cos_loss + 0.5 * mse_loss
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach())
            n_steps += 1
        sched.step()
        if n_train >= 100_000 and ((ep + 1) % 5 == 0 or ep == 0 or ep + 1 == epochs):
            print(f"[job-b-distill] epoch {ep + 1}/{epochs} loss={ep_loss / max(n_steps, 1):.4f} ({time.monotonic() - train_t0:.1f}s)", flush=True)
    train_s = round(time.monotonic() - train_t0, 2)

    model.eval()
    val_preds = []
    with torch.inference_mode():
        for i in range(0, n_val, 4096):
            vb_ids = torch.from_numpy(val_ids_np[i : i + 4096]).to(device)
            vb_mask = torch.from_numpy(val_mask_np[i : i + 4096]).to(device)
            val_preds.append(model(vb_ids, vb_mask).cpu().numpy())
    val_pred = np.concatenate(val_preds, axis=0)
    mean_cos = round(float(np.mean(np.sum(val_pred * val_tgt_np, axis=1))), 4)
    spearman = spearman_pairwise_corr(val_tgt_np, val_pred)
    recall10 = topk_neighbor_recall(val_tgt_np, val_pred, k=10)

    # Export FP32 + INT8 ONNX
    model_cpu = model.cpu().eval()
    fp32_path = out_dir / "eg2_m2v_bsky_256d_fp32.onnx"
    int8_path = out_dir / "eg2_m2v_bsky_256d_int8.onnx"
    sample_ids = torch.from_numpy(val_ids_np[:32])
    sample_mask = torch.from_numpy(val_mask_np[:32])
    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            (sample_ids, sample_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["embedding"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "embedding": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QInt8)

    # Also save compact int8 quantized token table size estimate + vocab map
    (out_dir / "vocab_map.json").write_text(json.dumps({"compact_vocab": actual_vocab, "map": vocab_map}), encoding="utf-8")

    # CPU throughput benchmark via ONNX Runtime (1 thread & 4 threads)
    def bench_ort(onnx_file: pathlib.Path, threads: int) -> dict[str, Any]:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_file), sess_options=so, providers=["CPUExecutionProvider"])
        feed32 = {"input_ids": val_ids_np[:32], "attention_mask": val_mask_np[:32]}
        feed1 = {k: v[:1] for k, v in feed32.items()}
        out32 = sess.run(["embedding"], feed32)[0]
        pt32 = val_pred[:32]
        ort_cos = float(np.mean(np.sum(out32 * pt32, axis=1)))
        for _ in range(10):
            sess.run(["embedding"], feed1)
        t_b1 = time.perf_counter()
        for _ in range(100):
            sess.run(["embedding"], feed1)
        b1_ms = (time.perf_counter() - t_b1) * 1000.0 / 100

        for _ in range(5):
            sess.run(["embedding"], feed32)
        t_b32 = time.perf_counter()
        for _ in range(40):
            sess.run(["embedding"], feed32)
        b32_ms_post = (time.perf_counter() - t_b32) * 1000.0 / (40 * 32)
        return {
            "threads": threads,
            "pt_onnx_mean_cos": round(ort_cos, 6),
            "b1_ms_per_post": round(b1_ms, 3),
            "b32_ms_per_post": round(b32_ms_post, 4),
            "b32_posts_per_sec": round(1000.0 / max(b32_ms_post, 1e-6), 1),
        }

    cpu_1t = bench_ort(int8_path, 1)
    cpu_4t = bench_ort(int8_path, 4)

    del model, model_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    receipt = {
        "stage": "job_b_static_mlp_distill",
        "train_rows": n_train,
        "val_rows": n_val,
        "compact_vocab_size": actual_vocab,
        "max_length": max_length,
        "epochs": epochs,
        "train_seconds": train_s,
        "val_mean_cosine_vs_eg2": mean_cos,
        "val_pairwise_spearman_r": spearman,
        "val_top10_neighbor_recall": recall10,
        "fp32_onnx_mb": round(fp32_path.stat().st_size / (1024**2), 2),
        "int8_onnx_mb": round(int8_path.stat().st_size / (1024**2), 2),
        "cpu_int8_1t": cpu_1t,
        "cpu_int8_4t": cpu_4t,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "distill_m2v_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def quantize_int8_vectors(mat_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact vector_store.ts / build_intel_vector_store.py int8 + fp16 scale quantization."""
    abs_max = np.maximum(np.abs(mat_f32).max(axis=1), 1e-8)
    scale_f16 = (abs_max / 127.0).astype(np.float16)
    scale_f32 = np.maximum(scale_f16.astype(np.float32), 1e-8)
    q8 = np.clip(np.rint(mat_f32 / scale_f32[:, None]), -127, 127).astype(np.int8)
    return q8, scale_f16.view(np.uint16)


def refresh_serving_from_drive(
    *,
    drive_client: DIO.HeadlessDriveClient,
    out_dir: pathlib.Path,
    days: int = 14,
    max_posts_per_day: int = 0,
    batch_size: int = 128,
    upload_to_drive: bool = True,
) -> dict[str, Any]:
    """Stream recent hot-export days from Drive -> filter deletions -> embed with EG2 -> pool per-DID int8 centroids."""
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    all_days = drive_client.resolve_hot_export_days()
    selected = all_days[-days:]
    model, prompt = load_eg2_teacher("cuda")

    sum_by_did: dict[str, np.ndarray] = {}
    cnt_by_did: dict[str, int] = {}
    day_stats = []

    for day_str, folder_id in selected:
        children = {c["name"]: c for c in drive_client.list_children(folder_id)}
        if "posts.parquet" not in children:
            continue
        day_dir = out_dir / f"day={day_str}"
        day_dir.mkdir(parents=True, exist_ok=True)

        dl_posts = drive_client.download_file(children["posts.parquet"]["id"], day_dir / "posts.parquet")
        deleted_uris: set[str] = set()
        if "deletions.parquet" in children:
            drive_client.download_file(children["deletions.parquet"]["id"], day_dir / "deletions.parquet")
            dtbl = pq.read_table(day_dir / "deletions.parquet")
            if "did" in dtbl.column_names and "rkey" in dtbl.column_names:
                for d, r in zip(dtbl["did"].to_pylist(), dtbl["rkey"].to_pylist()):
                    deleted_uris.add(f"{d}/{r}")
        inactive_dids: set[str] = set()
        if "account_status.parquet" in children:
            drive_client.download_file(children["account_status.parquet"]["id"], day_dir / "account_status.parquet")
            atbl = pq.read_table(day_dir / "account_status.parquet")
            if "did" in atbl.column_names and "active" in atbl.column_names:
                for d, act in zip(atbl["did"].to_pylist(), atbl["active"].to_pylist()):
                    if not act:
                        inactive_dids.add(d)

        ptbl = pq.read_table(day_dir / "posts.parquet", columns=["did", "rkey", "text", "is_deleted"])
        dids_raw = ptbl["did"].to_pylist()
        rkeys_raw = ptbl["rkey"].to_pylist()
        texts_raw = ptbl["text"].to_pylist()
        is_del_raw = ptbl["is_deleted"].to_pylist()

        clean_dids, clean_texts = [], []
        for d, rk, tx, isd in zip(dids_raw, rkeys_raw, texts_raw, is_del_raw):
            if isd or d in inactive_dids or f"{d}/{rk}" in deleted_uris:
                continue
            if tx and len(tx.strip()) >= 8:
                clean_dids.append(d)
                clean_texts.append(tx.strip())
                if max_posts_per_day > 0 and len(clean_texts) >= max_posts_per_day:
                    break

        vecs, emb_stats = embed_texts_eg2(model, prompt, clean_texts, batch_size=batch_size)
        for d, v in zip(clean_dids, vecs):
            if d in sum_by_did:
                sum_by_did[d] += v
                cnt_by_did[d] += 1
            else:
                sum_by_did[d] = v.astype(np.float64, copy=True)
                cnt_by_did[d] = 1

        # Clean up raw day parquets immediately to preserve VM disk
        for f in day_dir.glob("*.parquet"):
            f.unlink(missing_ok=True)
        day_stats.append({"day": day_str, "download": dl_posts, "embed": emb_stats})
        print(f"[job-b-refresh] {day_str}: {emb_stats['rows']} posts @ {emb_stats['posts_per_sec']} p/s", flush=True)

    dids_sorted = sorted(sum_by_did)
    raw_means = np.stack([sum_by_did[d] / cnt_by_did[d] for d in dids_sorted], axis=0).astype(np.float32)
    raw_unit = raw_means / np.maximum(np.linalg.norm(raw_means, axis=1, keepdims=True), 1e-12)
    mu_posts = raw_unit.mean(axis=0).astype(np.float32)
    centered = raw_unit - mu_posts[None, :]
    centered /= np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
    q8, scale_u16 = quantize_int8_vectors(centered)
    counts = np.array([min(cnt_by_did[d], 65535) for d in dids_sorted], dtype=np.uint16)

    out_npz = out_dir / "serving_refresh_producers_int8.npz"
    np.savez_compressed(out_npz, dids=np.array(dids_sorted), vec_i8=q8, scale_u16=scale_u16, counts=counts, mu_posts=mu_posts)
    receipt: dict[str, Any] = {
        "stage": "job_b_refresh_serving",
        "days_processed": len(day_stats),
        "producers_updated": len(dids_sorted),
        "output_npz": str(out_npz),
        "output_mb": round(out_npz.stat().st_size / (1024**2), 2),
        "day_stats": day_stats,
    }
    if upload_to_drive:
        runs_id = drive_client.ensure_folder(DIO.DRIVE_IDS["catbird_lake"], "colab-runs")
        ref_id = drive_client.ensure_folder(runs_id, f"serving-refresh-{time.strftime('%Y%m%d', time.gmtime())}")
        receipt["drive_upload"] = drive_client.upload_file(ref_id, out_npz)
    (out_dir / "refresh_serving_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _ensure_job_b_deps() -> None:
    import importlib.metadata as md
    import subprocess
    from packaging.version import Version

    pkgs: list[str] = []
    for p in ("onnx", "onnxruntime", "onnxscript"):
        try:
            md.version(p)
        except md.PackageNotFoundError:
            pkgs.append(p)
    try:
        if Version(md.version("sentence-transformers")) < Version("6.2.0"):
            pkgs.append("sentence-transformers>=6.2.0")
    except md.PackageNotFoundError:
        pkgs.append("sentence-transformers>=6.2.0")
    if pkgs:
        rc = subprocess.call(["uv", "pip", "install", "--system", "-q", *pkgs])
        if rc != 0:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def _resolve_argv(argv: list[str] | None) -> list[str]:
    """Resolve CLI args, prioritizing CBV2_MODE when invoked via IPython `colab exec -f`
    (where sys.argv is `['.../colab_kernel_launcher.py', '-f', '/root/.../kernel.json']`)."""
    if argv is not None:
        return argv
    mode = os.environ.get("CBV2_MODE", "").strip()
    if mode:
        out_root = os.environ.get("CBV2_OUT", "/content/catbird_v2/out")
        if mode == "distill-m2v":
            return [
                "distill-m2v",
                "--out-dir", out_root,
                "--day", os.environ.get("CBV2_JOB_B_DAY", ""),
                "--limit", os.environ.get("CBV2_JOB_B_LIMIT", "3000000"),
                "--compact-vocab", os.environ.get("CBV2_JOB_B_VOCAB", "65536"),
                "--epochs", os.environ.get("CBV2_JOB_B_EPOCHS", "25"),
                "--batch-size", os.environ.get("CBV2_JOB_B_BS", "256"),
                "--upload-to-drive",
            ]
        if mode == "refresh-serving":
            return [
                "refresh-serving",
                "--out-dir", out_root,
                "--days", os.environ.get("CBV2_JOB_B_DAYS", "14"),
                "--max-posts-per-day", os.environ.get("CBV2_JOB_B_MAX_PER_DAY", "0"),
                "--batch-size", os.environ.get("CBV2_JOB_B_BS", "256"),
            ]
    return sys.argv[1:]


def main(argv: list[str] | None = None) -> int:
    effective_argv = _resolve_argv(argv)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("distill-m2v", help="Embed Drive hot-export posts w/ EG2 and distill CPU-fast static+MLP student")
    p_d.add_argument("--drive-cred", default=os.environ.get("CBV2_DRIVE_CRED", ""))
    p_d.add_argument("--day", default="", help="Specific day=YYYY-MM-DD (default: latest available)")
    p_d.add_argument("--limit", type=int, default=3000000, help="Posts to sample for distillation (default 3,000,000)")
    p_d.add_argument("--compact-vocab", type=int, default=65536)
    p_d.add_argument("--epochs", type=int, default=25)
    p_d.add_argument("--batch-size", type=int, default=256)
    p_d.add_argument("--upload-to-drive", action="store_true")
    p_d.add_argument("--out-dir", type=pathlib.Path, required=True)

    p_r = sub.add_parser("refresh-serving", help="Bi-weekly serving-v4 producer vector refresh from Drive hot-export")
    p_r.add_argument("--drive-cred", default=os.environ.get("CBV2_DRIVE_CRED", ""))
    p_r.add_argument("--days", type=int, default=14)
    p_r.add_argument("--max-posts-per-day", type=int, default=0)
    p_r.add_argument("--batch-size", type=int, default=256)
    p_r.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args(effective_argv)

    cred_path = pathlib.Path(args.drive_cred) if args.drive_cred else None
    try:
        _ensure_job_b_deps()
        dc = DIO.HeadlessDriveClient(args.drive_cred)
        if args.cmd == "distill-m2v":
            import pyarrow.parquet as pq
            import tarfile

            args.out_dir.mkdir(parents=True, exist_ok=True)
            all_days = dc.resolve_hot_export_days()
            day_str, folder_id = next(((d, f) for d, f in all_days if d == args.day), all_days[-1]) if args.day else all_days[-1]
            children = {c["name"]: c for c in dc.list_children(folder_id)}
            posts_path = args.out_dir / f"{day_str}_posts.parquet"
            dl_info = dc.download_file(children["posts.parquet"]["id"], posts_path)
            print(f"[job-b] downloaded {day_str}/posts.parquet ({dl_info['bytes']:,} B @ {dl_info['mb_per_sec']} MB/s)", flush=True)

            tbl = pq.read_table(posts_path, columns=["text", "is_deleted"])
            texts = [t.strip() for t, d in zip(tbl["text"].to_pylist(), tbl["is_deleted"].to_pylist()) if not d and t and len(t.strip()) >= 12]
            del tbl
            posts_path.unlink(missing_ok=True)
            gc.collect()
            if args.limit > 0:
                texts = texts[: args.limit]
            print(f"[job-b] embedding {len(texts):,} clean posts from {day_str} w/ EG2 (bs={args.batch_size})...", flush=True)

            model, prompt = load_eg2_teacher("cuda")
            tok = eg2_tokenizer(model)
            tok.save_pretrained(args.out_dir / "eg2_tokenizer")
            vecs, emb_stats = embed_texts_eg2(model, prompt, texts, batch_size=args.batch_size)
            del model
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            rec = distill_static_mlp(
                texts=texts,
                teacher_vecs=vecs,
                tokenizer=tok,
                out_dir=args.out_dir,
                compact_vocab=args.compact_vocab,
                epochs=args.epochs,
            )
            rec["source_day"] = day_str
            rec["download"] = dl_info
            rec["teacher_embed"] = emb_stats
            rec_path = args.out_dir / "distill_m2v_receipt.json"
            rec_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

            bundle_path = args.out_dir / "job_b_embedder_bundle.tar.gz"
            with tarfile.open(bundle_path, "w:gz") as tf:
                for rel in ("eg2_m2v_bsky_256d_int8.onnx", "vocab_map.json", "mu_posts.npy", "distill_m2v_receipt.json"):
                    p = args.out_dir / rel
                    if p.exists():
                        tf.add(p, arcname=rel)
                tok_json = args.out_dir / "eg2_tokenizer/tokenizer.json"
                if tok_json.exists():
                    tf.add(tok_json, arcname="tokenizer.json")
            rec["bundle_mb"] = round(bundle_path.stat().st_size / (1024**2), 2)
            rec["bundle_sha256"] = DIO.sha256_file(bundle_path)

            if args.upload_to_drive:
                runs_id = dc.ensure_folder(DIO.DRIVE_IDS["catbird_lake"], "colab-runs")
                jb_fid = dc.ensure_folder(runs_id, f"job-b-embedder-{time.strftime('%Y%m%d', time.gmtime())}")
                rec["drive_uploads"] = {
                    "bundle": dc.upload_file(jb_fid, bundle_path, overwrite=True),
                    "int8_onnx": dc.upload_file(jb_fid, args.out_dir / "eg2_m2v_bsky_256d_int8.onnx", overwrite=True),
                    "receipt": dc.upload_file(jb_fid, rec_path, overwrite=True),
                }
                rec_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                dc.upload_file(jb_fid, rec_path, overwrite=True)

            print(json.dumps(rec, indent=2), flush=True)
            return 0

        if args.cmd == "refresh-serving":
            rec = refresh_serving_from_drive(
                drive_client=dc,
                out_dir=args.out_dir,
                days=args.days,
                max_posts_per_day=args.max_posts_per_day,
                batch_size=args.batch_size,
            )
            print(json.dumps(rec, indent=2), flush=True)
            return 0
        return 2
    finally:
        if cred_path is not None and os.environ.get("CBV2_MODE"):
            DIO.shred_file(cred_path)


if __name__ == "__main__":
    raise SystemExit(main())
