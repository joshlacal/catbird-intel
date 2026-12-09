"""Unit & integration tests for ops/eg2_m2v_embed_sidecar.py."""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import struct
import sys
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

OPS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(OPS_DIR))

import eg2_m2v_embed_sidecar as SC  # noqa: E402


class _FakeEmbedder:
    """Deterministic lightweight EmbedBackend so HTTP tests run in any Python venv."""

    model_name = "eg2-m2v-bsky-256d-int8-fake"
    dims = SC.DIMS
    vocab_size = 65536
    max_length = 96
    threads = 1

    def embed_float32(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(SC.DIMS).astype(np.float32)
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.stack(rows, axis=0)


class _LoopbackMixin:
    def _open(self, url: str, *, method: str = "GET", body: bytes | None = None) -> tuple[int, dict]:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        headers = {"content-type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with opener.open(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            try:
                return err.code, json.loads(err.read().decode("utf-8"))
            finally:
                err.close()


class TestSidecarUnit(unittest.TestCase, _LoopbackMixin):
    def test_zero_pytorch_or_transformers_imported(self) -> None:
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)
        self.assertNotIn("sentence_transformers", sys.modules)

    def test_quantize_and_dequantize_matches_vector_store_format(self) -> None:
        rng = np.random.default_rng(42)
        raw = rng.standard_normal(SC.DIMS).astype(np.float32) * 3.7
        unit = raw / np.linalg.norm(raw)
        q = SC.quantize_vector(raw)

        self.assertIsInstance(q["scaleFp16"], int)
        self.assertTrue(0 <= q["scaleFp16"] <= 65535)
        raw_bytes = base64.b64decode(q["q8B64"])
        self.assertEqual(len(raw_bytes), SC.DIMS)

        # Verify fp16 LE encoding matches ops/eg2_embed_sidecar.py & src/vector_store.ts
        expected_scale = float(np.max(np.abs(unit))) / 127.0
        expected_bits = struct.unpack("<H", np.float16(expected_scale).tobytes())[0]
        self.assertEqual(q["scaleFp16"], expected_bits)

        recon = SC.dequantize_vector(q)
        cos = float(np.dot(unit, recon))
        self.assertGreater(cos, 0.9995)

        with self.assertRaises(ValueError):
            SC.quantize_vector(np.zeros(SC.DIMS, dtype=np.float32))
        with self.assertRaises(ValueError):
            SC.quantize_vector(np.ones(128, dtype=np.float32))

    def test_build_vocab_lut(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "vocab_map.json"
            p.write_text(json.dumps({"compact_vocab": 4, "map": {"10": 2, "25": 3}}), encoding="utf-8")
            lut, compact_vocab = SC.build_vocab_lut(p, tokenizer_vocab_size=32)
            self.assertEqual(compact_vocab, 4)
            self.assertEqual(lut.shape, (32,))
            self.assertEqual(int(lut[0]), 0)   # PAD
            self.assertEqual(int(lut[1]), 1)   # UNK
            self.assertEqual(int(lut[5]), 1)   # unmapped -> UNK
            self.assertEqual(int(lut[10]), 2)
            self.assertEqual(int(lut[25]), 3)

    def test_http_contract_and_error_handling(self) -> None:
        server = SC.create_server(_FakeEmbedder(), host="127.0.0.1", port=0, quiet=True)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            st, body = self._open(f"{base}/health")
            self.assertEqual(st, 200)
            self.assertTrue(body["ok"])
            self.assertEqual(body["dims"], SC.DIMS)
            self.assertEqual(body["model"], "eg2-m2v-bsky-256d-int8-fake")

            # Drop-in /embed contract (vector_store.ts)
            st, body = self._open(f"{base}/embed", method="POST", body=json.dumps({"texts": ["hello world", "catbird"]}).encode())
            self.assertEqual(st, 200)
            self.assertEqual(len(body["embeddings"]), 2)
            for item in body["embeddings"]:
                self.assertIsInstance(item["scaleFp16"], int)
                self.assertEqual(len(base64.b64decode(item["q8B64"])), SC.DIMS)

            # /embed_batch default (quantized)
            st, body = self._open(f"{base}/embed_batch", method="POST", body=json.dumps({"texts": ["a", "b", "c"]}).encode())
            self.assertEqual(st, 200)
            self.assertEqual(body["count"], 3)
            self.assertIn("embeddings", body)
            self.assertNotIn("vectors", body)
            self.assertIsInstance(body["elapsedMs"], float)

            # /embed_batch float32-only via format alias
            st, body = self._open(
                f"{base}/embed_batch",
                method="POST",
                body=json.dumps({"texts": ["alpha", "beta"], "format": "float32"}).encode(),
            )
            self.assertEqual(st, 200)
            self.assertNotIn("embeddings", body)
            self.assertEqual(len(body["vectors"]), 2)
            self.assertEqual(len(body["vectors"][0]), SC.DIMS)

            # /embed_batch both
            st, body = self._open(
                f"{base}/embed_batch",
                method="POST",
                body=json.dumps({"texts": ["alpha"], "includeFloat32": True, "includeQuantized": True}).encode(),
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(body["embeddings"]), 1)
            self.assertEqual(len(body["vectors"]), 1)

            # Validation errors
            st, _ = self._open(f"{base}/nope")
            self.assertEqual(st, 404)
            st, _ = self._open(f"{base}/nope", method="POST", body=b"{}")
            self.assertEqual(st, 404)
            st, _ = self._open(f"{base}/embed", method="POST", body=b"not-json")
            self.assertEqual(st, 400)
            st, _ = self._open(f"{base}/embed", method="POST", body=json.dumps({"texts": []}).encode())
            self.assertEqual(st, 400)
            st, _ = self._open(f"{base}/embed", method="POST", body=json.dumps({"texts": ["   "]}).encode())
            self.assertEqual(st, 400)
            st, _ = self._open(f"{base}/embed", method="POST", body=json.dumps({"texts": ["x"] * 65}).encode())
            self.assertEqual(st, 400)
            st, _ = self._open(f"{base}/embed", method="POST", body=json.dumps({"texts": ["a" * 4001]}).encode())
            self.assertEqual(st, 400)
            st, _ = self._open(
                f"{base}/embed_batch",
                method="POST",
                body=json.dumps({"texts": ["ok"], "includeQuantized": False, "includeFloat32": False}).encode(),
            )
            self.assertEqual(st, 400)
            # >64 KiB body on /embed -> 413
            big_payload = json.dumps({"texts": ["x" * 2000] * 40}).encode()
            self.assertGreater(len(big_payload), SC.EMBED_MAX_BODY_BYTES)
            st, _ = self._open(f"{base}/embed", method="POST", body=big_payload)
            self.assertEqual(st, 413)
        finally:
            server.shutdown()
            server.server_close()


class TestLiveOnnxBundleIfAvailable(unittest.TestCase, _LoopbackMixin):
    def test_real_eg2_m2v_bundle(self) -> None:
        model_dir = SC.DEFAULT_MODEL_DIR
        if not (model_dir / "eg2_m2v_bsky_256d_int8.onnx").exists():
            self.skipTest(f"Live bundle not present at {model_dir}")
        try:
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime/tokenizers not installed in this Python env")

        embedder = SC.M2VOnnxEmbedder(model_dir, threads=2)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

        texts = [
            "Sonic the Hedgehog 4 | Official Trailer (2027 movie)",
            "The new Sonic 4 movie teaser trailer just dropped on YouTube",
            "Apple Fights $2 Billion EU Antitrust Fine Over Spotify Complaint",
            "Apple challenges the EU's $2B antitrust fine over App Store anti-steering rules",
            "Chrome DevRel CSS Wrapped 2026 release with 33 new CSS features",
        ]
        vecs = embedder.embed_float32(texts)
        self.assertEqual(vecs.shape, (len(texts), SC.DIMS))
        norms = np.linalg.norm(vecs, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-5))

        # Dynamic batch padding must match fixed max_length=96
        embedder._tokenizer.enable_padding(pad_id=0, pad_token="<pad>", length=embedder.max_length)
        vecs_fixed = embedder.embed_float32(texts)
        embedder._tokenizer.enable_padding(pad_id=0, pad_token="<pad>", length=None)
        self.assertLess(float(np.max(np.abs(vecs - vecs_fixed))), 1e-5)

        # Semantic similarity sanity
        self.assertGreater(float(np.dot(vecs[0], vecs[1])), 0.80)  # Sonic 4 paraphrase
        self.assertGreater(float(np.dot(vecs[2], vecs[3])), 0.70)  # Apple EU paraphrase
        self.assertLess(float(np.dot(vecs[0], vecs[4])), 0.40)     # Sonic 4 vs Chrome CSS

        # Live loopback HTTP parity check
        server = SC.create_server(embedder, host="127.0.0.1", port=0, quiet=True)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            st, body = self._open(
                f"http://127.0.0.1:{port}/embed",
                method="POST",
                body=json.dumps({"texts": texts[:2]}).encode(),
            )
            self.assertEqual(st, 200)
            q0 = SC.dequantize_vector(body["embeddings"][0])
            q1 = SC.dequantize_vector(body["embeddings"][1])
            self.assertGreater(float(np.dot(q0, q1)), 0.80)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
