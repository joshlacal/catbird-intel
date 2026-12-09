#!/usr/bin/env python3
"""Lightweight zero-PyTorch CPU embedder sidecar for Catbird Intelligence (netcup).

Serves the distilled `eg2-m2v-bsky-256d-int8.onnx` static+MLP student (trained on 3M
Bluesky posts against isotropic-centered EmbeddingGemma-2 256d vectors) using ONLY
`numpy`, `onnxruntime`, and Rust `tokenizers` — zero PyTorch, zero transformers, zero
network calls.

HTTP contract (drop-in replacement for `ops/eg2_embed_sidecar.py` on 127.0.0.1:3211):
  - `GET /health`
      -> 200 {"ok": true, "model": "eg2-m2v-bsky-256d-int8", "dims": 256, ...}
  - `POST /embed` (1..64 non-empty texts, <=4000 chars each, body <=64 KiB)
      -> 200 {"embeddings": [{"scaleFp16": <uint16>, "q8B64": "<base64-256-int8>"}, ...]}
  - `POST /embed_batch` (1..512 non-empty texts, <=4000 chars each, body <=1 MiB)
      Request: {"texts": [...], "includeQuantized": true, "includeFloat32": false}
               (or alias "format": "quantized" | "float32" | "both")
      -> 200 {"model": ..., "dims": 256, "count": N, "elapsedMs": ...,
              "embeddings": [...] (if quantized), "vectors": [[f32,...], ...] (if float32)}

Important: `eg2_m2v_bsky_256d_int8.onnx` was distilled directly against isotropic-centered
`unit(eg2 - mu_posts)` targets and outputs L2-normalized centered 256d vectors directly.
Do NOT subtract `mu_posts` a second time.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import gc
import json
import os
import pathlib
import struct
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

import numpy as np

DIMS = 256
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 3211
DEFAULT_THREADS = 2
DEFAULT_MAX_LENGTH = 96
DEFAULT_SUB_BATCH = 64
DEFAULT_MODEL_NAME = "eg2-m2v-bsky-256d-int8"
DEFAULT_MODEL_DIR = pathlib.Path.home() / "catbird-lake-local/models/eg2-m2v-bsky-256d"

EMBED_MAX_BODY_BYTES = 64 * 1024
EMBED_MAX_TEXTS = 64
BATCH_MAX_BODY_BYTES = 1024 * 1024
BATCH_MAX_TEXTS = 512
MAX_TEXT_CHARS = 4_000


def current_rss_mb() -> float | None:
    """Return current process resident set size in MiB (Linux /proc or macOS ps)."""
    try:
        status = pathlib.Path("/proc/self/status")
        if status.exists():
            for line in status.read_text("utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    try:
        import subprocess

        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
            timeout=2,
        ).strip()
        if out:
            return round(int(out) / 1024.0, 2)
    except Exception:
        pass
    return None


def _try_malloc_trim() -> None:
    """Ask glibc (Linux/netcup) to return freed startup parse arenas to the OS."""
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def quantize_vector(vector: np.ndarray) -> dict[str, int | str]:
    """Quantize a 256d vector to Catbird vector_store.ts {scaleFp16, q8B64} format."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.shape != (DIMS,):
        raise ValueError(f"Expected vector of shape ({DIMS},), got {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("Embedding model returned an invalid zero/non-finite vector")
    unit = arr / norm
    maximum = float(np.max(np.abs(unit)))
    scale = maximum / 127.0 if maximum else 0.0
    if scale > 0.0:
        q8 = np.rint(unit / scale).clip(-127, 127).astype(np.int8)
    else:
        q8 = np.zeros(DIMS, dtype=np.int8)
    scale_bits = struct.unpack("<H", np.float16(scale).tobytes())[0]
    return {
        "scaleFp16": int(scale_bits),
        "q8B64": base64.b64encode(q8.tobytes()).decode("ascii"),
    }


def dequantize_vector(entry: dict[str, Any]) -> np.ndarray:
    """Inverse of quantize_vector (useful for tests and client parity checks)."""
    scale_u16 = np.uint16(int(entry["scaleFp16"]))
    scale = float(np.frombuffer(scale_u16.tobytes(), dtype=np.float16)[0])
    q8 = np.frombuffer(base64.b64decode(entry["q8B64"]), dtype=np.int8)
    if q8.shape != (DIMS,):
        raise ValueError(f"Decoded q8B64 length {q8.shape} != ({DIMS},)")
    vec = q8.astype(np.float32) * scale
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def build_vocab_lut(vocab_map_path: pathlib.Path, tokenizer_vocab_size: int) -> tuple[np.ndarray, int]:
    """Load vocab_map.json into a compact int32 lookup table (0=PAD, 1=UNK) and free JSON dict."""
    raw = json.loads(vocab_map_path.read_text("utf-8"))
    mapping = raw["map"]
    compact_vocab = int(raw["compact_vocab"])
    max_key = max((int(k) for k in mapping.keys()), default=0)
    lut_size = max(int(tokenizer_vocab_size), max_key + 1)
    lut = np.ones(lut_size, dtype=np.int32)
    lut[0] = 0
    for orig_s, compact_id in mapping.items():
        lut[int(orig_s)] = int(compact_id)
    del raw, mapping
    gc.collect()
    return lut, compact_vocab


class EmbedBackend(Protocol):
    model_name: str
    dims: int
    vocab_size: int
    max_length: int
    threads: int

    def embed_float32(self, texts: list[str]) -> np.ndarray:
        ...


class M2VOnnxEmbedder:
    """Zero-PyTorch CPU embedder backed by Rust `tokenizers` + `onnxruntime` INT8 ONNX."""

    def __init__(
        self,
        model_dir: str | pathlib.Path = DEFAULT_MODEL_DIR,
        *,
        threads: int = DEFAULT_THREADS,
        max_length: int = DEFAULT_MAX_LENGTH,
        sub_batch_size: int = DEFAULT_SUB_BATCH,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = pathlib.Path(model_dir).expanduser().resolve()
        self.model_name = model_name
        self.dims = DIMS
        self.max_length = int(max_length)
        self.threads = max(1, int(threads))
        self.sub_batch_size = max(1, int(sub_batch_size))

        onnx_path = self.model_dir / "eg2_m2v_bsky_256d_int8.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        vmap_path = self.model_dir / "vocab_map.json"
        for required in (onnx_path, tok_path, vmap_path):
            if not required.exists():
                raise FileNotFoundError(f"Missing required EG2-M2V bundle file: {required}")

        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=self.max_length)
        tok.enable_padding(pad_id=0, pad_token="<pad>", length=None)
        self._tokenizer = tok

        self._lut, self.vocab_size = build_vocab_lut(vmap_path, tok.get_vocab_size())
        self._lut_len = int(self._lut.shape[0])

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

        # Validate output shape on a warmup call and reclaim startup parse memory
        warm = self.embed_float32(["warmup"])
        if warm.shape != (1, DIMS) or not np.all(np.isfinite(warm)):
            raise RuntimeError(f"Warmup output invalid: shape={warm.shape}")
        gc.collect()
        _try_malloc_trim()

    def _encode_inputs(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        encs = self._tokenizer.encode_batch(texts)
        seq_len = max((len(e.ids) for e in encs), default=1)
        seq_len = max(1, min(seq_len, self.max_length))
        batch = len(encs)
        raw_ids = np.zeros((batch, seq_len), dtype=np.int64)
        mask = np.zeros((batch, seq_len), dtype=np.float32)
        for i, enc in enumerate(encs):
            n = min(len(enc.ids), seq_len)
            if n > 0:
                raw_ids[i, :n] = enc.ids[:n]
                mask[i, :n] = enc.attention_mask[:n]
        in_range = (raw_ids >= 0) & (raw_ids < self._lut_len)
        safe_idx = np.where(in_range, raw_ids, 0)
        mapped = np.where(mask > 0.0, np.where(in_range, self._lut[safe_idx], 1), 0).astype(np.int64, copy=False)
        return mapped, mask

    def embed_float32(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DIMS), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), self.sub_batch_size):
            batch_texts = texts[start : start + self.sub_batch_size]
            input_ids, attention_mask = self._encode_inputs(batch_texts)
            out = self._session.run(
                ["embedding"],
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )[0]
            arr = np.asarray(out, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
                raise ValueError("ONNX model returned zero/non-finite embedding")
            chunks.append(arr / norms)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)


class _PayloadTooLargeError(ValueError):
    pass


def _validate_texts(body: Any, *, max_texts: int) -> list[str]:
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    texts = body.get("texts")
    if not isinstance(texts, list) or not (1 <= len(texts) <= max_texts):
        raise ValueError(f"texts must contain 1..{max_texts} strings")
    for text in texts:
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"Each text must be a non-empty string of at most {MAX_TEXT_CHARS} characters")
    return texts


def _resolve_batch_flags(body: dict[str, Any]) -> tuple[bool, bool]:
    fmt = body.get("format")
    if fmt is not None:
        if fmt == "quantized":
            return True, False
        if fmt == "float32":
            return False, True
        if fmt == "both":
            return True, True
        raise ValueError("format must be one of 'quantized', 'float32', or 'both'")
    inc_q = body.get("includeQuantized", True)
    inc_f = body.get("includeFloat32", False)
    if not isinstance(inc_q, bool) or not isinstance(inc_f, bool):
        raise ValueError("includeQuantized and includeFloat32 must be booleans")
    if not inc_q and not inc_f:
        raise ValueError("At least one of includeQuantized or includeFloat32 must be true")
    return inc_q, inc_f


def make_handler(embedder: EmbedBackend, *, quiet: bool = False) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "CatbirdEG2M2V/1"
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/health":
                self._json(404, {"error": "NotFound"})
                return
            payload: dict[str, Any] = {
                "ok": True,
                "model": embedder.model_name,
                "dims": embedder.dims,
                "vocabSize": embedder.vocab_size,
                "maxLength": embedder.max_length,
                "threads": embedder.threads,
                "backend": "onnxruntime-int8",
            }
            rss = current_rss_mb()
            if rss is not None:
                payload["rssMb"] = rss
            self._json(200, payload)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/embed":
                self._handle_embed(max_body=EMBED_MAX_BODY_BYTES, max_texts=EMBED_MAX_TEXTS, batch_mode=False)
                return
            if path == "/embed_batch":
                self._handle_embed(max_body=BATCH_MAX_BODY_BYTES, max_texts=BATCH_MAX_TEXTS, batch_mode=True)
                return
            self._json(404, {"error": "NotFound"})

        def _handle_embed(self, *, max_body: int, max_texts: int, batch_mode: bool) -> None:
            try:
                raw_len = self.headers.get("content-length")
                if raw_len is None:
                    raise ValueError("Missing Content-Length header")
                length = int(raw_len)
                if length < 2:
                    raise ValueError("Invalid request body size")
                if length > max_body:
                    raise _PayloadTooLargeError(f"Request body exceeds {max_body} bytes")
                body: Any = json.loads(self.rfile.read(length))
                texts = _validate_texts(body, max_texts=max_texts)
                t0 = time.perf_counter()
                vecs = embedder.embed_float32(texts)
                if not batch_mode:
                    embeddings = [quantize_vector(v) for v in vecs]
                    self._json(200, {"embeddings": embeddings})
                    return

                inc_q, inc_f = _resolve_batch_flags(body)
                resp: dict[str, Any] = {
                    "model": embedder.model_name,
                    "dims": embedder.dims,
                    "count": len(texts),
                }
                if inc_q:
                    resp["embeddings"] = [quantize_vector(v) for v in vecs]
                if inc_f:
                    resp["vectors"] = [[round(float(x), 6) for x in v] for v in vecs]
                resp["elapsedMs"] = round((time.perf_counter() - t0) * 1000.0, 3)
                self._json(200, resp)
            except _PayloadTooLargeError as error:
                self._json(413, {"error": "PayloadTooLarge", "message": str(error)})
            except (ValueError, json.JSONDecodeError) as error:
                self._json(400, {"error": "InvalidRequest", "message": str(error)})
            except Exception:
                self._json(500, {"error": "EmbeddingFailed"})

        def log_message(self, format: str, *args: object) -> None:
            if not quiet:
                print(f"{self.address_string()} {format % args}", flush=True)

        def _json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.send_header("connection", "close")
            self.end_headers()
            self.wfile.write(encoded)

    return Handler


def create_server(
    embedder: EmbedBackend,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _ReusableThreadingHTTPServer((host, port), make_handler(embedder, quiet=quiet))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--model-dir",
        default=os.environ.get("EG2_M2V_MODEL_DIR", str(DEFAULT_MODEL_DIR)),
        help="Directory containing eg2_m2v_bsky_256d_int8.onnx, tokenizer.json, vocab_map.json",
    )
    ap.add_argument("--host", default=os.environ.get("EG2_M2V_HOST", DEFAULT_HOST))
    ap.add_argument("--port", type=int, default=int(os.environ.get("EG2_M2V_PORT", str(DEFAULT_PORT))))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("EG2_M2V_THREADS", str(DEFAULT_THREADS))))
    ap.add_argument("--max-length", type=int, default=int(os.environ.get("EG2_M2V_MAX_LENGTH", str(DEFAULT_MAX_LENGTH))))
    ap.add_argument("--sub-batch-size", type=int, default=int(os.environ.get("EG2_M2V_BATCH_SIZE", str(DEFAULT_SUB_BATCH))))
    ap.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    embedder = M2VOnnxEmbedder(
        args.model_dir,
        threads=args.threads,
        max_length=args.max_length,
        sub_batch_size=args.sub_batch_size,
    )
    rss = current_rss_mb()
    load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    server = create_server(embedder, host=args.host, port=args.port, quiet=args.quiet)
    print(
        f"EG2-M2V ONNX sidecar listening on http://{args.host}:{args.port} "
        f"(model={embedder.model_name}, dims={embedder.dims}, threads={embedder.threads}, "
        f"loadMs={load_ms}, rssMb={rss})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
