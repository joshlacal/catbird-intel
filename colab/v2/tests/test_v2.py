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
