"""Unit tests for colab/v2 headless Drive I/O, runner safety guards, and Job A/B math."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

V2_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2_DIR))

import colab_runner as CR  # noqa: E402
import drive_io as DIO  # noqa: E402
import job_a_health as JA  # noqa: E402
import job_b_embedder as JB  # noqa: E402


class TestDriveIOAndSafety(unittest.TestCase):
    def test_redact_strips_oauth_tokens(self) -> None:
        raw = "Authorization: Bearer ya29.a0AfB_secret_token_value refresh_token=1//04abcdef1234567890123456"
        cleaned = DIO.redact(raw)
        self.assertNotIn("ya29.a0AfB", cleaned)
        self.assertNotIn("1//04abcdef", cleaned)
        self.assertIn("<redacted>", cleaned)
        bare = "token leaked: ya29.abcDEF1234567890"
        self.assertIn("ya29.<redacted>", DIO.redact(bare))

    def test_gpu_allowlist_blocks_unknown_name(self) -> None:
        self.assertEqual(CR.validate_launch_args("L4", 3.0, False), CR.ALLOWED_GPUS["L4"])
        with self.assertRaises(ValueError):
            CR.validate_launch_args("L4-highmem", 1.0, False)
        with self.assertRaises(ValueError):
            CR.validate_launch_args("RTX4090", 1.0, False)

    def test_spend_cap_requires_explicit_approval_above_3_units(self) -> None:
        with self.assertRaises(ValueError):
            CR.validate_launch_args("L4", 3.5, approve_spend=False)
        self.assertEqual(CR.validate_launch_args("L4", 15.0, approve_spend=True), CR.ALLOWED_GPUS["L4"])

    def test_parse_usage(self) -> None:
        sample = "Current balance: 7500.00 compute units\nUsage rate: 1.54/hr\nActive assignments: 1\n"
        parsed = CR.parse_usage(sample)
        self.assertEqual(parsed["balance"], 7500.0)
        self.assertEqual(parsed["rate_per_hour"], 1.54)
        self.assertEqual(parsed["active_assignments"], 1)

    def test_dry_run_never_executes_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / "out"
            dummy = pathlib.Path(td) / "dummy.py"
            dummy.write_text("print('hi')\n")
            runner = CR.ColabSessionRunner(
                colab_bin="/nonexistent/colab",
                config_path="/tmp/test-colab-state.json",
                gpu="L4",
                cap=2.0,
                execute=False,
                out_dir=out_dir,
            )
            rec = runner.run_job(
                entry_script=dummy,
                extra_files=[],
                env_vars={},
                exec_timeout_s=600,
                download_files=[],
                drive_mode="ephemeral",
            )
            self.assertFalse(rec["execute"])
            self.assertEqual(rec["gpu"], "L4")
            self.assertTrue((out_dir / f"{runner.session_name}.runner_receipt.json").exists())


class TestJobAAndJobBMath(unittest.TestCase):
    def test_author_split_blocks_holdout_bucket_zero(self) -> None:
        bad_rows = [
            {"uri": "at://did:plc:a/app.bsky.feed.post/1", "author_did": "did:plc:a", "author_split_bucket": 0},
            {"uri": "at://did:plc:b/app.bsky.feed.post/2", "author_did": "did:plc:b", "author_split_bucket": 1},
        ]
        with self.assertRaises(ValueError):
            JA.check_author_split_isolation(bad_rows)

    def test_split_train_val_disjoint_authors(self) -> None:
        rows = [
            {"uri": f"u{i}", "author_did": f"did:plc:{i % 19}", "author_split_bucket": (i % 19) + 1}
            for i in range(40)
        ]
        tr, va = JA.split_train_val(rows, val_bucket=19)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(va), 0)
        self.assertEqual({r["author_did"] for r in tr} & {r["author_did"] for r in va}, set())

    def test_teacher_hardware_fit_guards(self) -> None:
        # Neither Qwen4-35B-A3B-FP8 nor Inkling-2-Mini fits on 22.5GB L4
        ok_l4_q, _ = JA.check_teacher_hardware_fit("qwen4-35b-a3b-fp8", vram_gb=22.5, host_ram_gb=53.0)
        ok_l4_i, _ = JA.check_teacher_hardware_fit("inkling-2-mini", vram_gb=22.5, host_ram_gb=53.0)
        self.assertFalse(ok_l4_q)
        self.assertFalse(ok_l4_i)
        # Both fit cleanly on G4 (96 GB Blackwell) and A100-80GB (--high-mem)
        ok_g4_q, _ = JA.check_teacher_hardware_fit("qwen4-35b-a3b-fp8", vram_gb=96.0, host_ram_gb=180.0)
        ok_g4_i, _ = JA.check_teacher_hardware_fit("inkling-2-mini", vram_gb=96.0, host_ram_gb=180.0)
        self.assertTrue(ok_g4_q)
        self.assertTrue(ok_g4_i)
        # Qwen4 refuses low host RAM (<32 GB) for its 20.5 GB N-gram table
        ok_low_ram, _ = JA.check_teacher_hardware_fit("qwen4-35b-a3b-fp8", vram_gb=80.0, host_ram_gb=16.0)
        self.assertFalse(ok_low_ram)

    def test_parse_5axis_json_scores(self) -> None:
        raw = '<think>brief note</think>\n{"politicalness": 7, "outraged": 2, "critical": 5, "engagement_bait": 0, "spam": 1}'
        parsed = JA.parse_5axis_json_scores(raw)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed["teacher_politicalness"], 7 / 9, places=4)
        self.assertEqual(parsed["teacher_engagement_bait"], 0.0)
        self.assertIsNone(JA.parse_5axis_json_scores("not json"))

    def test_from_pretrained_no_kernels_passes_flag_and_falls_back(self) -> None:
        calls: list[dict] = []

        class ModernAutoModel:
            @staticmethod
            def from_pretrained(src, **kw):
                calls.append({"src": src, "kw": dict(kw)})
                obj = type("Dummy", (), {"_use_kernels": True})()
                return obj

        m = JA._from_pretrained_no_kernels(ModernAutoModel, "repo/x", attn_implementation="eager")
        self.assertFalse(calls[-1]["kw"]["use_kernels"])
        self.assertEqual(calls[-1]["kw"]["attn_implementation"], "eager")
        self.assertFalse(m._use_kernels)

        # Older transformers 4.x raises TypeError on unknown kwarg `use_kernels`
        legacy_calls: list[dict] = []

        class LegacyAutoModel:
            @staticmethod
            def from_pretrained(src, attn_implementation="eager"):
                legacy_calls.append({"src": src, "attn": attn_implementation})
                return type("LegacyDummy", (), {})()

        m2 = JA._from_pretrained_no_kernels(LegacyAutoModel, "repo/y", attn_implementation="eager")
        self.assertIsNotNone(m2)
        self.assertEqual(len(legacy_calls), 1)

    def test_cpu_onnx_export_path_pure_pytorch(self) -> None:
        """Verify CPU-skeleton reload + ONNX FP32 & per-channel selective-INT8 export (no CUDA kernels)."""
        import torch
        from torch import nn

        class TinyEncoder(nn.Module):
            def __init__(self, vocab: int = 128, dim: int = 32) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, dim, padding_idx=0)
                self.proj = nn.Linear(dim, dim)
                self.health_head = nn.Linear(dim, len(JA.HEALTH_AXES))

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
                h = torch.nn.functional.gelu(self.proj(self.emb(input_ids)))
                mask = attention_mask.unsqueeze(-1).to(h.dtype)
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                return self.health_head(pooled)

        class TinyTok:
            def __call__(self, texts, padding=True, truncation=True, max_length=16, return_tensors="pt"):
                bsz = len(texts)
                ids = torch.tensor([[1 + (ord(c) % 120) for c in t[:max_length]] + [0] * max(0, max_length - len(t)) for t in texts], dtype=torch.long)
                mask = (ids > 0).long()
                return {"input_ids": ids, "attention_mask": mask}

        src_m = TinyEncoder()
        state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}
        export_m = TinyEncoder().cpu().eval()
        export_m.load_state_dict(state, strict=True)

        # Verify pure CPU forward matches before/after state reload
        tok = TinyTok()
        sample_texts = [f"post number {i} hello world!" for i in range(8)]
        enc = tok(sample_texts, max_length=16)
        with torch.no_grad():
            a = src_m.eval()(enc["input_ids"], enc["attention_mask"])
            b = export_m(enc["input_ids"], enc["attention_mask"])
        self.assertTrue(torch.allclose(a, b, atol=1e-6))

        # Run full ONNX export + per-channel selective-INT8 parity check whenever onnx/onnxruntime are installed
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            return
        with tempfile.TemporaryDirectory() as td:
            res = JA.export_selective_int8_onnx(
                export_m, tok, sample_texts, pathlib.Path(td), stem="tiny_health", max_length=16
            )
            self.assertTrue(pathlib.Path(res["fp32_path"]).exists())
            self.assertTrue(pathlib.Path(res["int8_path"]).exists())
            self.assertLess(res["fp32_max_prob_abs_err"], 1e-4)
            self.assertTrue(res["int8_parity_pass_lt_0_03"])

    def test_ipython_colab_exec_argv_and_no_dunder_file(self) -> None:
        """Simulate IPython `colab exec -f` where __file__ is undefined and sys.argv has kernel flags."""
        import os
        from unittest import mock

        # 1. Verify _resolve_argv ignores IPython kernel launcher sys.argv when CBV2_MODE is set
        kernel_argv = ["/usr/local/lib/python3.13/dist-packages/colab_kernel_launcher.py", "-f", "/root/.local/share/jupyter/runtime/kernel-1234.json"]
        env = {
            "CBV2_MODE": "distill-m2v",
            "CBV2_OUT": "/content/catbird_v2/out",
            "CBV2_JOB_B_DAY": "2026-12-08",
            "CBV2_JOB_B_LIMIT": "3000000",
            "CBV2_JOB_B_VOCAB": "65536",
            "CBV2_JOB_B_EPOCHS": "25",
            "CBV2_JOB_B_BS": "256",
        }
        with mock.patch.object(sys, "argv", kernel_argv), mock.patch.dict(os.environ, env, clear=False):
            resolved = JB._resolve_argv(None)
        self.assertEqual(resolved[0], "distill-m2v")
        self.assertIn("--upload-to-drive", resolved)
        self.assertIn("3000000", resolved)
        self.assertNotIn("-f", resolved)

        # 2. Verify both job_a_health.py and job_b_embedder.py execute their top-level imports without __file__
        for fname in ("job_a_health.py", "job_b_embedder.py"):
            src = (V2_DIR / fname).read_text(encoding="utf-8")
            ns: dict = {"__name__": "__not_main__"}  # intentionally NO __file__ key!
            with mock.patch.dict(os.environ, {"CBV2_ROOT": str(V2_DIR)}, clear=False):
                exec(compile(src, f"<ipython-{fname}>", "exec"), ns)
            self.assertEqual(ns["HERE"], V2_DIR)
            self.assertIn("DIO", ns)

    def test_job_b_vectorized_distill_static_mlp(self) -> None:
        """Verify chunked tokenization, vectorized LUT remap, centered mu_posts, and ONNX export."""
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            return
        rng = np.random.default_rng(7)
        n = 600
        texts = [f"bluesky post {i % 37} topic {i % 11} hello world" for i in range(n)]
        vecs = rng.normal(size=(n, JB.DIMS)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        class DummyTok:
            def __call__(self, batch, padding="max_length", truncation=True, max_length=16, return_tensors="np"):
                ids = np.zeros((len(batch), max_length), dtype=np.int64)
                mask = np.zeros((len(batch), max_length), dtype=np.int64)
                for r, t in enumerate(batch):
                    toks = [1 + (abs(hash(w)) % 400) for w in t.split()[:max_length]]
                    ids[r, : len(toks)] = toks
                    mask[r, : len(toks)] = 1
                return {"input_ids": ids, "attention_mask": mask}

        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td)
            rec = JB.distill_static_mlp(
                texts=texts,
                teacher_vecs=vecs,
                tokenizer=DummyTok(),
                out_dir=out_dir,
                compact_vocab=256,
                max_length=16,
                epochs=2,
                batch_size=128,
                val_frac=0.5,
            )
            self.assertTrue((out_dir / "eg2_m2v_bsky_256d_int8.onnx").exists())
            self.assertTrue((out_dir / "mu_posts.npy").exists())
            self.assertTrue((out_dir / "vocab_map.json").exists())
            self.assertGreater(rec["cpu_int8_1t"]["pt_onnx_mean_cos"], 0.99)

    def test_job_b_quantize_and_metrics(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(64, 256)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q8, scale_u16 = JB.quantize_int8_vectors(x)
        self.assertEqual(q8.shape, (64, 256))
        self.assertEqual(q8.dtype, np.int8)
        self.assertEqual(scale_u16.dtype, np.uint16)
        recon = q8.astype(np.float32) * scale_u16.view(np.float16).astype(np.float32)[:, None]
        recon /= np.linalg.norm(recon, axis=1, keepdims=True)
        cos = float(np.mean(np.sum(x * recon, axis=1)))
        self.assertGreater(cos, 0.999)
        self.assertGreater(JB.spearman_pairwise_corr(x, recon, n_pairs=200), 0.999)
        self.assertGreater(JB.topk_neighbor_recall(x, recon, k=5, sample_q=32), 0.95)


if __name__ == "__main__":
    unittest.main()
