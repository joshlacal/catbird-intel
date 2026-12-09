# Catbird Colab v2 Pipeline, Modern Teacher Audit & Live L4 Benchmark Report (2026-12-09)

## 0. Cold-Reader Summary

Catbird has **7,499.99 Google Colab Compute Units** available (`0` active assignments) and terabytes of Bluesky data already stored in Google Drive (free to read from Colab, `$0` GCS egress). We audited the existing Colab training pipelines, solved **non-interactive Google Drive read/write access** without `colab drivemount` (which hangs headless agents), evaluated **Qwen/Qwen4-35B-A3B-FP8** and **thinkingmachines/Inkling-2-Mini** (per Josh's directive replacing old Qwen2.5) alongside Gemini Decision 1 (coordinated with `@gemini-researcher`), and built runnable, safety-gated scripts for the top two offline ML jobs that directly upgrade netcup localized trends & feeds at `$0/mo` ongoing GPU cost.

**Live Colab L4 Smoke Test Results (`cbv2-l4-20261209T152106Z`, executed 2026-12-09 by Josh from host terminal):**
- **Status**: `exec_rc=0`, `195.52s` remote execution (`256.49s` total wall), **`0.01` compute units spent** (`7500.00 -> 7499.99`, **`Active assignments: 0`** confirmed!).
- **Live L4 Hardware & Rate**: `NVIDIA L4` (`22.03 GiB` VRAM, CUDA `13.0`, Python `3.13.16`, `52.96 GiB` host RAM, `12` Xeon vCPU), live hourly rate **`2.73 units/hr`** (up +77% from Oct's `1.54/hr`).
- **Headless Drive I/O (100% live-verified on Colab VM, `$0` GCS egress)**:
  - Downloaded `phase3_health_training_150k_v1_unlabeled.parquet` (`22,436,763 B`) in `4.20s` (SHA-256 exact match).
  - Resolved all **51/51** hot-export days (`2026-10-19..2026-12-08`) across both Drive folders.
  - Downloaded `day=2026-12-08/posts.parquet` (`602,061,890 B`, **`3,574,877` rows**, `3,046,231` clean `>=12` chars; `en=1.79M`, `<empty>=390K`, `ja=313K`, `de=118K`, `es=90K`, `pt=84K`, `fr=62K`) in `20.71s` (**`27.73 MB/s`**).
  - Uploaded `smoke_bench_receipt.json` (`15,677 B`) straight back to Google Drive (`CatbirdCommunity/catbird-lake/colab-runs/smoke-20261209/`, `file_id=1T_nt_0MOx4cF7YiFrKJFri22V4xP4oaT`) in `2.52s`, then shredded the ephemeral 1-hour Drive token before `colab stop`.
- **Job B (`embeddinggemma-2` + `eg2-m2v-bsky-256d`) crushed it on live Dec 8 Bluesky data**:
  - Embedded `10,000` real Dec 8 posts at **`272.0 posts/s`** (`36.76s`) using only **`4.36 / 22.03 GiB` VRAM** at `batch_size=128` (now tuned to `batch_size=256` + vectorized LUT + compact `int32`/`uint8` mini-batch streaming for 3M-post scaling!).
  - Distilled an **`8.29 MB` INT8 ONNX** embedder (`33.13 MB` FP32) in **`2.59s`** on L4: held-out `val_pairwise_spearman_r = 0.6073` (on only 8,500 train rows!), `pt_onnx_mean_cos = 0.999804`, running **`27,566 posts/s` on 1 Colab Xeon core** (`0.036 ms/post`) and **`45,264 posts/s` on 4 cores** (`0.022 ms/post`) — and `112,975–162,521 posts/s` on Apple Silicon!
- **Real `transformers 5.27.0` Colab bug caught & fixed in Job A ONNX export**:
  - On Colab (`transformers==5.27.0`, CUDA 13), HF Transformers >=5.25 flipped `use_kernels` to **default `True`** (PR `#47773`), silently attaching CUDA-only Hub custom ops (`_activation_cuda_96f42ba::gelu_forward` on `me5-small`; `_rotary_cuda_1f615e8::apply_rotary` on `mmbert-small`) that crashed when moving to `.cpu()` for `torch.onnx.export`.
  - **Fixed cleanly in `colab/v2/job_a_health.py`** with double protection: (1) explicit `use_kernels=False` on `AutoModel.from_pretrained(...)` (with `transformers 4.x` fallback), AND (2) rebuilding a pure-PyTorch CPU skeleton via `AutoModel.from_config(cfg, attn_implementation="eager")` + `load_state_dict(best_state)` before `torch.onnx.export`! Covered by new unit tests (`12/12` `colab/v2/tests` + `80/80` legacy `colab/tests` PASS).

---

## 1. Audit of Existing Pipelines & Non-Interactive Drive I/O (Deliverable 1)

### 1.1 Existing Codebase Audit
- **`catbird-intel/colab/real_pipeline/` (rev 3, Oct 20, unexecuted template)**: English-only scope (drops ~40% of the 150K bank), uses old `Qwen2.5-32B-Instruct-AWQ` + English-only `Political_DEBATE_large_v1.0` + English-only `ettin-encoder-68m`. Kept untouched (`80/80` legacy unit tests PASS).
- **`catbird-intel/graph/c5distill/` & `catbird-intel/graph/s12mm/`**: Proven Colab CLI patterns inherited into `colab/v2/colab_runner.py` (isolated `--config`, remote `mkdir` before `colab upload`, chunked `<=12 MiB` uploads, trap-guarded `colab stop`, orphan-checked 503 retry, pre/post `colab usage` + `colab sessions` receipts).
- **Current production netcup baseline**: `src/health_scorer.ts` and `ops/refresh-phase2.sh:36-37` rely on English-only regexes (`POL_REGEX`, `HEAT_REGEX`); `ops/eg2_embed_sidecar.py` runs 270M `embeddinggemma-2` on Mac MPS (too heavy for netcup's 8 vCPU / 15 GiB RAM / 0 swap host).

### 1.2 Non-Interactive Google Drive Access — LIVE-VERIFIED ON COLAB (`colab/v2/drive_io.py`)
- Josh's existing narrow `drive.file` OAuth credential (`~/.config/catbird-intel/drive-oauth.json`, project `catbird-436600`) provides direct Drive API v3 R/W (zero `colab drivemount`, zero TTY, zero GCS egress, zero shared-project rate limits) to:
  - `CatbirdCommunity/catbird-lake/training-banks/phase3_health_training_150k_v1_unlabeled.parquet` (`17LSL-9fZSSbRtUqO8rhtPKKN5wa7j3AX`, `22.44 MB`, SHA-256 `4bea16ec...`)
  - `CatbirdCommunity/catbird-lake/models/catbird_jev_int8.onnx` (`1pNPGFR9-4FIaeF9tN66Zfsox0bQNIG3d`, `13.01 MB`)
  - **All 51/51** hot-export days (`2026-10-19..2026-11-14` in `catbird-lake/hot-export` AND `2026-11-15..2026-12-08` in `My Drive/catbird-intel-hot-export`, bridged automatically by `resolve_hot_export_days()`)
  - **Direct Drive writeback** to `CatbirdCommunity/catbird-lake/colab-runs/` for preemption-proof checkpointing.
- **Credential hygiene**: Short runs (`<= 50m`) use `--drive-mode ephemeral` (single-use 1h `access_token` minted on Mac, uploaded via `colab upload` mode `0600`, shredded in `finally:`; refresh token never leaves Mac). Multi-hour runs (e.g., 3M Job B.1 ~3h) use `--drive-mode oauth_file` (narrow `drive.file` JSON only, shredded in `finally:` + VM destroyed on `colab stop`).
- **Note on Antigravity sandbox proxy**: Inside the Antigravity agent sandbox, `HTTP_PROXY=http://127.0.0.1:57764` blocks `wss://` WebSocket upgrades (`403 Forbidden`) needed by `colab exec`; running `colab_runner.py` from Josh's host Mac terminal works 100% cleanly as proved by `cbv2-l4-20261209T152106Z`.

---

## 2. Modern Open-Weight Teacher Evaluation (Per Josh's Directive #11)

Verified directly against official HuggingFace `config.json`, `model.safetensors.index.json`, `README.md`, `recipes.vllm.ai`, and PyPI/nightly wheels on 2026-12-09 (old `Qwen2.5` fully removed):

| Dimension | `Qwen/Qwen4-35B-A3B-FP8` (**Primary Rec**) | `thinkingmachines/Inkling-2-Mini` (**Challenger**) | `gemini-decision-1` (via `@gemini-researcher` #8/#18) |
|---|---|---|---|
| **License & ToS** | **Apache-2.0** (0 ToS risk, `$0` cash) | **Apache-2.0** (0 ToS risk, `$0` cash) | Proprietary API; `terms.md` L37–40 distillation gray zone + unconfigurable safety-400 drops on heated tail |
| **Architecture** | 35B MoE (**3B active**) + 20B N-gram table (host RAM) + 2B MTP; 40L Gated DeltaNet + QSA (3:1); multimodal | 26.4B MoE (**3.5B base / ~5.4B eff.** via 3× looped 12L core = 48 visits); multimodal | Managed API (`$0.10/1M in`, `$0 out`) |
| **Checkpoint / Memory** | **56.07 GB** (33 safetensors, block FP8): **39.7 GB VRAM** + **20.5 GB Host RAM** (N-gram table offloaded to RAM by default) | **18.80 GB** (2 safetensors, native **NVFP4 + MXFP8**): **~20–24 GB VRAM** (card recommends **>=32 GB VRAM**), low host RAM | N/A |
| **Colab L4 (22.0 GiB, `2.73/hr`)** | **NO FIT** (needs >=48 GB VRAM) | **NO FIT** (card requires >=32 GB VRAM) | N/A |
| **Colab A100-80GB (`--high-mem`)** | **FITS** (`--high-mem` for 20.5 GB N-gram table; SM80 lacks native FP8 Tensor Cores) | **FITS** (SM80 w/ BF16 expert activations; no native FP4) | N/A |
| **Colab G4 (96 GB Blackwell, `~8.90/hr`)** | **BEST FIT** — native FP8 + NVFP4 KV cache, 56 GB free VRAM, massive host RAM, `--language-model-only` | **BEST FIT** — native NVFP4 + MXFP8 Tensor Cores, 18.8 GB downloads 3× faster, 77 GB free VRAM | N/A |
| **HF / vLLM Support** | `vLLM 0.36.0+` nightly + `tiktoken` + `trust_remote_code=True`; `transformers==5.27.0` on PyPI supports `qwen4_moe` | `vllm==0.35.0` **already on PyPI**; `transformers` main supports `inkling2_loop` | Live REST `POST /v1beta/decisions` |
| **Multilingual (40% non-EN bank!)** | **Strong** (100+ languages; critical for Bluesky `ja`/`de`/`es`/`pt`/`fr`) | **Official card §7 caveat**: *"Output quality can be lower outside English."* | Strong |
| **Non-Thinking / 1-Tok Calibration** | **EXACT**: `reasoning_effort="off"` / `enable_thinking=False` → 1-token `0..9` digit logprobs w/ prefix caching | **Official card §7 caveat**: *"Setting reasoning effort to its minimum does not fully disable reasoning."* Requires single-pass JSON. | Calibrated 4-level score probs |

---

## 3. Empirical Benchmarks & Root-Cause Findings

### 3.1 Live Colab L4 Smoke Receipt (`colab/v2/receipts/live_l4_smoke_20261209.json`)
- **Run**: `cbv2-l4-20261209T152106Z` — `exec_rc=0`, `195.52s` exec (`256.49s` total), **`0.01` compute units spent**, **`Active assignments: 0`** (`balance: 7499.99`).
- **Deps install (`uv pip`)**: `1.63s` (`transformers==5.27.0`, `sentence-transformers==6.3.0`, `onnx==1.23.2`, `onnxruntime==1.32.0`, keeping preinstalled `torch==2.14.1+cu130`).
- **Drive Read**: `health_150k` (`22.44 MB`, `4.20s`, SHA-256 verified) + `2026-12-08/posts.parquet` (`602.06 MB`, `3.57M` rows, `20.71s`, **`27.73 MB/s`**).
- **Job B EG2 Teacher (10,000 real Dec 8 posts, `bs=128`)**: **`272.0 posts/s`** (`36.76s`), peak VRAM **`4.36 / 22.03 GiB`**, load `25.1s`.
- **Job B Distilled Student (`eg2-m2v-bsky-256d`, 8,500 train / 1,500 val, 20 epochs, isotropic centered)**:
  - Trained in **`2.59s`** on L4!
  - Held-out `val_pairwise_spearman_r = 0.6073`, `val_top10_neighbor_recall = 0.2036`, `val_mean_cosine_vs_eg2 = 0.5093`.
  - Exported **`8.29 MB` INT8 ONNX** (`33.13 MB` FP32), PyTorch↔INT8 cosine **`0.999804`**.
  - Colab Xeon CPU throughput: **`27,566 posts/s` (1t, `0.036 ms/post`)** / **`45,264 posts/s` (4t, `0.022 ms/post`)**!

### 3.2 Local Empirical Receipts (`colab/v2/receipts/{empirical_verification,parity_and_centered}_20261209.json`)
- **Job A `mmBERT-small` ONNX Quantization Root Cause**: 22-layer ModernBERT GeGLU fails `<0.03` dynamic INT8 even with `per_channel=True` + head/MLP excluded (`0.1023 -> 0.0434 -> 0.0302`, `43.9–76.7 p/s` 4t) — same root cause as Oct 20's Ettin-68M `0.0668` failure. Defaulting Job A student to 12-layer BERT/XLM-R **`intfloat/multilingual-e5-small`** (no GeGLU outlier spikes, ~2× faster CPU inference) or FP16/QAT for `mmBERT-small`.
- **Job B Isotropic Centering (`eg2 - muPosts`) Ablation on 41,267 REAL Bluesky `s12m` pairs**: Centering lifted held-out `val_pairwise_spearman_r` from `0.5227 -> 0.5708` (+0.048) and `val_top10_neighbor_recall` from `0.1850 -> 0.2212` (+19.6% relative) on only 0.1% of `s12m`, at `112,975 p/s` (1t) / `162,521 p/s` (4t) on Apple Silicon.

---

## 4. Exact Scaling Projections & Ready-to-Run Host-Terminal Commands

*(Anchored directly to live Dec 9 L4 measurements: `2.73 units/hr` and `272.0 posts/s` at `bs=128`; `bs=256` expected ~`330–380 p/s`.)*

| Job | GPU & Live Rate | Workload | Projected Wall Time | Projected Units | Cap Flag |
|---|---|---|---|---:|---|
| **Re-check 1 (Job A ONNX fix + Job B `bs=256`)** | L4 (`2.73/hr`) | 512p `me5-small` + `mmbert-small` CPU ONNX parity + 10Kp EG2 `bs=256` | ~2.5–3.5 min | **~0.10–0.16** | `--cap 3.0` |
| **Smoke 2 (Modern Teacher G4 gate)** | G4 (`~8.90/hr`) | Drive R/W + 512p `Qwen4-35B-A3B-FP8` (+ optional `Inkling-2-Mini`) | ~10–12 min | **~1.5–1.8** | `--cap 3.0` |
| **Job B.1 — FULL CPU Post Embedder (`eg2-m2v-bsky-256d`)** | L4 (`2.73/hr`) | **3,000,000 real Dec 8 posts** from Drive (`272 p/s` @ `bs=128` → 3.06h; ~2.3–2.6h @ `bs=256`) + 25ep 65k-vocab distill (~5m) + Drive bundle upload | ~2.4–3.2 hr | **~6.6–8.8 units** | `--approve-spend --cap 12.0` |
| **Job A.1 — Teacher (150K multilingual bank)** | G4 (`~8.90/hr`) | `Qwen/Qwen4-35B-A3B-FP8` (3B active, prefix-cached 1-tok logprobs × 5 axes) | ~0.5–1.2 hr | **~6–13 units** | gated on Smoke 2 |
| **Job A.2 — Student (`me5-small` + `mmBERT-small`)** | L4 (`2.73/hr`) | 150K posts × 3 epochs + per-channel selective-INT8 ONNX export | ~0.5–0.8 hr | **~1.5–2.5 units** | gated on Job A.1 |
| **Job B.2 — Bi-Weekly `intel-serving-v4` Refresh** | L4 (`2.73/hr`) | 5M fresh active-producer posts from Drive `catbird-intel-hot-export` every 14d | ~3.8–5.1 hr | **~10–14u / 2wk** | recurring |

### Ready-to-Run 1-Line Host-Terminal Commands (Run Outside Sandbox Proxy)

```bash
# 1) Fast L4 re-check (~3 min, ~0.12 units, cap 3.0): verifies `use_kernels=False` + CPU-skeleton ONNX
#    export parity for BOTH `me5-small` & `mmbert-small` AND benchmarks Job B EG2 at `batch_size=256`:
~/catbird-lake-local/s4-venv/bin/python \
  /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/colab_runner.py \
  --script /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/smoke_bench.py \
  --extra-file /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/job_a_health.py \
  --extra-file /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/job_b_embedder.py \
  --gpu L4 --cap 3.0 --timeout 900 --execute \
  --env CBV2_TEACHER=skip --env CBV2_TEACHER_N=512 --env CBV2_JOB_B_N=10000 --env CBV2_JOB_B_BS=256 \
  --config /tmp/colab-swarm-worker.json \
  --out-dir ~/catbird-lake-local/colab-v2-smoke-l4-r2 \
  --download /content/catbird_v2/out/smoke_bench_receipt.json:smoke_bench_receipt.json

# 2) FULL Job B.1 Production Run (~2.5-3.2 hr, ~6.8-8.8 units, hard cap 12.0 units):
#    Streams 3,000,000 live Dec-8 Bluesky posts from Drive -> embeds with EG2 (bs=256) -> distills
#    65k-vocab ~16.6 MB INT8 ONNX `eg2-m2v-bsky-256d` + `vocab_map.json` + `mu_posts.npy` -> uploads
#    bundle to Drive `catbird-lake/colab-runs/job-b-embedder-YYYYMMDD/` AND downloads locally!
~/catbird-lake-local/s4-venv/bin/python \
  /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/colab_runner.py \
  --script /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/job_b_embedder.py \
  --gpu L4 --cap 12.0 --approve-spend --timeout 14400 --drive-mode oauth_file --execute \
  --env CBV2_MODE=distill-m2v --env CBV2_JOB_B_DAY=2026-12-08 --env CBV2_JOB_B_LIMIT=3000000 \
  --env CBV2_JOB_B_VOCAB=65536 --env CBV2_JOB_B_EPOCHS=25 --env CBV2_JOB_B_BS=256 \
  --config /tmp/colab-swarm-worker.json \
  --out-dir ~/catbird-lake-local/colab-v2-job-b-3m \
  --download /content/catbird_v2/out/distill_m2v_receipt.json:distill_m2v_receipt.json \
  --download /content/catbird_v2/out/job_b_embedder_bundle.tar.gz:job_b_embedder_bundle.tar.gz

# 3) G4 96GB Blackwell Smoke (~10-12 min, ~1.5-1.8 units, cap 3.0): benchmarks Qwen4-35B-A3B-FP8 teacher
#    (swap CBV2_TEACHER=inkling-2-mini for Inkling-2-Mini NVFP4 challenger):
~/catbird-lake-local/s4-venv/bin/python \
  /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/colab_runner.py \
  --script /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/smoke_bench.py \
  --extra-file /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/job_a_health.py \
  --extra-file /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/job_b_embedder.py \
  --gpu G4 --cap 3.0 --timeout 1000 --execute \
  --env CBV2_TEACHER=qwen4-35b-a3b-fp8 --env CBV2_TEACHER_N=512 --env CBV2_JOB_B_N=10000 --env CBV2_JOB_B_BS=256 \
  --config /tmp/colab-swarm-worker.json \
  --out-dir ~/catbird-lake-local/colab-v2-smoke-g4 \
  --download /content/catbird_v2/out/smoke_bench_receipt.json:smoke_bench_receipt.json
```
