# Catbird Colab v2 Pipeline, Modern Teacher Audit & Empirical Benchmark Report (2026-12-09)

## 0. Cold-Reader Summary

Catbird has **7,500.00 Google Colab Compute Units** sitting idle (`0` active assignments) and terabytes of Bluesky data already stored in Google Drive (free to read from Colab, `$0` GCS egress). We audited the existing Colab training pipelines, solved **non-interactive Google Drive read/write access** without `colab drivemount` (which hangs headless agents), evaluated **Qwen/Qwen4-35B-A3B-FP8** and **thinkingmachines/Inkling-2-Mini** (per Josh's directive replacing old Qwen2.5) alongside Gemini Decision 1 (coordinated with `@gemini-researcher`), and built runnable, safety-gated scripts for the top two offline ML jobs that directly upgrade netcup localized trends & feeds at `$0/mo` ongoing GPU cost.

**What just happened and what blocked remote Colab execution:**
- Live Colab API allocation (`colab new --gpu L4`) and teardown (`colab stop`) **succeeded** (`0.00` compute units spent; **`Active assignments: 0`** verified), revealing a critical live billing fact: **L4 hourly burn rate is now `2.73 units/hr`** on Josh's account (up +77% from October's `1.54 units/hr`), and Josh's account is eligible for **all GPUs (`H100, G4, A100, L4, T4`) and TPUs (`V6E1, V5E1`)**.
- Remote kernel execution (`colab exec`) hit a **hard Antigravity sandbox proxy block**: `HTTP_PROXY=http://127.0.0.1:57764` explicitly rejects WebSocket upgrades (`403 Forbidden: WebSocket upgrades are not allowed` on `wss://*.prod.r.colab.dev/api/kernels/.../channels`). Per operating policy, we did **not** bypass the sandbox proxy; instead we verified every non-WebSocket piece empirically (live Drive Read/Write via ephemeral 1-hour OAuth token, Job A `mmBERT-small` selective-INT8 ONNX parity & CPU latency, and Job B 41,267-pair real Bluesky `s12m` isotropic-centered distillation) at **`0.00` Colab units spent**, and packaged exact 1-line commands for Josh to run the bounded `<= 3.0`-unit G4/L4 smoke tests directly from his host Mac terminal outside the sandbox proxy.

---

## 1. Audit of Existing Pipelines & Non-Interactive Drive I/O (Deliverable 1)

### 1.1 Existing Codebase Audit
- **`catbird-intel/colab/real_pipeline/` (rev 3, Oct 20, unexecuted template)**: English-only scope (drops ~40% of the 150K bank), uses old `Qwen2.5-32B-Instruct-AWQ` + English-only `Political_DEBATE_large_v1.0` + English-only `ettin-encoder-68m`. Its Oct 20 dynamic INT8 ONNX export failed the `<0.03` max-probability-error gate (`0.0668` max error). Kept completely untouched so all 80 sealed revision-3 unit tests continue to pass (`80/80 PASS`).
- **`catbird-intel/graph/c5distill/` & `catbird-intel/graph/s12mm/` (Oct 28–30, battle-tested)**: Proven Colab CLI patterns we inherited into `colab/v2/colab_runner.py`: isolated `--config`, remote `mkdir` before `colab upload`, chunked `<=12 MiB` uploads (Colab contents API returns HTTP 500 above 16 MiB), trap-guarded `colab stop`, and pre/post `colab usage` + `colab sessions` receipts. Historical C5 (`mmBERT-base` 307M, 90.6M training tokens across 3 tasks on L4) spent **`2.48` units**; historical S7g (`google/embeddinggemma-2` text-only on L4) achieved **`432 posts/s`**.
- **Current production netcup baseline**: `src/health_scorer.ts` and `ops/refresh-phase2.sh:36-37` rely on English-only regexes (`POL_REGEX`, `HEAT_REGEX`); `ops/eg2_embed_sidecar.py` runs 270M `embeddinggemma-2` on Mac MPS (too heavy for netcup's 8 vCPU / 15 GiB RAM / 0 swap host).

### 1.2 Non-Interactive Google Drive Access — SOLVED (`colab/v2/drive_io.py`)
- **Why `colab drivemount` cannot be used**: Requires an interactive TTY/browser OAuth consent flow and hangs headless agents.
- **Proven zero-TTY solution**: Josh's existing narrow `drive.file` OAuth credential (`~/.config/catbird-intel/drive-oauth.json`, minted on project `catbird-436600` — zero shared-project rate limits!) ALREADY has direct Google Drive API v3 read + write access to every core Catbird lakehouse folder created by that OAuth client:
  - `CatbirdCommunity/catbird-lake/training-banks/phase3_health_training_150k_v1_unlabeled.parquet` (`id=17LSL-9fZSSbRtUqO8rhtPKKN5wa7j3AX`, `22,436,763` bytes, SHA-256 `4bea16ece379a1c2f0e8d559bca97357b9eb653cc3f8083681d984cd07e0b538`)
  - `CatbirdCommunity/catbird-lake/models/catbird_jev_int8.onnx` (`id=1pNPGFR9-4FIaeF9tN66Zfsox0bQNIG3d`, `13,011,621` bytes)
  - **All 51 days** of hot-export (`2026-10-19..2026-11-14` in `catbird-lake/hot-export` `13tCh7MmqAnA7iUQN1Vd9mg2HMNrGRdRb` **and** `2026-11-15..2026-12-08` in `My Drive/catbird-intel-hot-export` `128gwE1-dP-n6t2WNYihjHF2ma9_EJGxN`, bridged automatically by `resolve_hot_export_days()`)
  - **Direct Drive writeback** to `CatbirdCommunity/catbird-lake/colab-runs/` for preemption-proof shard checkpointing.
- **Credential hygiene**: For short runs (`<= 3.0` units / `< 50 min`), `colab_runner.py` exchanges `drive-oauth.json` locally on the Mac for a **single-use 1-hour `access_token`**, uploads only that ephemeral token via `colab upload` (mode `0600`, never on CLI args or `--env`), and shreds it in `finally:` before `colab stop` destroys the VM. The refresh token never leaves the Mac.
- **Scope exception noted**: `My Drive/catbird-s12m-vectors-20261029a-clean` (`1e3M9gzFo0zwYIQQxOlJhMnP4WCkXQ2jm`) was uploaded by the Antigravity `gdrive` plugin's OAuth client (`project_number:1071006060591`), so `drive.file` returns 0 items for it. Two zero-cost paths: (a) stream `day=YYYY-MM-DD/posts.parquet` directly from `catbird-intel-hot-export` in Colab (already works via `drive_io.py`!) or stage a compact 1–2 GB `(text, eg2_256d)` training subset once from Mac's local `~/catbird-lake-local/s12m-*` into `catbird-lake/colab-staging/` using `drive-oauth.json`; or (b) run a 1-time 10s `mint_drive_token.py --scope drive.readonly`.

**Live verified Drive I/O receipts (2026-12-09, `0.00` Colab units):**
- **READ**: Downloaded `phase3_health_training_150k_v1_unlabeled.parquet` (`22,436,763` bytes) in `1.362s` (`15.71 MB/s` over Mac residential link; 80–200+ MB/s expected on Google-internal Colab backbone), SHA-256 **exact match**. Verified all **51/51** hot-export days (`2026-10-19..2026-12-08`; `day=2026-12-08/posts.parquet` = `602,061,890` bytes).
- **WRITE**: Uploaded `empirical_verification_receipt.json` (`3,913` bytes) to `CatbirdCommunity/catbird-lake/colab-runs/smoke-20261209/` (`folder_id=1FmTa2VchfoN3rlzFYdXN5kfGCrnZUq7Y`, `file_id=1fi9f4o2BYS_7T3QJk9wrEkRN2VKlxVg2`, `md5=ad023a556482bc373134311e7c2a0360`) in `1.23s`, byte-size verified.

---

## 2. Modern Open-Weight Teacher Evaluation (Per Josh's Directive #11)

Verified directly against official HuggingFace `config.json`, `model.safetensors.index.json`, `README.md`, `recipes.vllm.ai`, and PyPI/nightly wheels on 2026-12-09 (old `Qwen2.5` fully removed):

| Dimension | `Qwen/Qwen4-35B-A3B-FP8` (**Primary Rec**) | `thinkingmachines/Inkling-2-Mini` (**Challenger**) | `gemini-decision-1` (via `@gemini-researcher` #8/#18) |
|---|---|---|---|
| **License & ToS** | **Apache-2.0** (0 ToS risk, `$0` cash) | **Apache-2.0** (0 ToS risk, `$0` cash) | Proprietary API; `terms.md` L37–40 distillation gray zone + unconfigurable safety-400 drops on heated tail |
| **Architecture** | 35B MoE (**3B active**) + 20B N-gram table (host RAM) + 2B MTP; 40L Gated DeltaNet + QSA (3:1); multimodal | 26.4B MoE (**3.5B base / ~5.4B eff.** via 3× looped 12L core = 48 visits); multimodal | Managed API (`$0.10/1M in`, `$0 out`) |
| **Checkpoint / Memory** | **56.07 GB** (33 safetensors, block FP8): **39.7 GB VRAM** + **20.5 GB Host RAM** (N-gram table offloaded to RAM by default) | **18.80 GB** (2 safetensors, native **NVFP4 + MXFP8**): **~20–24 GB VRAM** (card recommends **>=32 GB VRAM**), low host RAM | N/A |
| **Colab L4 (22.5 GB, `2.73/hr`)** | **NO FIT** (needs >=48 GB VRAM) | **NO FIT** (card requires >=32 GB VRAM; 48 looped KV caches overflow L4) | N/A |
| **Colab A100-80GB (`--high-mem`, `~5.40–7.52/hr`)** | **FITS** (`--high-mem` for 20.5 GB N-gram table; note SM80 lacks native FP8 Tensor Cores → dequant overhead) | **FITS** (SM80 supported w/ BF16 expert activations; no native FP4) | N/A |
| **Colab G4 (96 GB Blackwell RTX PRO 6000, SM120, `~8.90/hr`)** | **BEST FIT** — native FP8 + NVFP4 KV cache (`--kv-cache-dtype nvfp4`), 56 GB free VRAM for huge batches, massive host RAM for N-gram table, `--language-model-only` skips vision encoder | **BEST FIT** — native Blackwell NVFP4 + MXFP8 Tensor Cores, downloads **3× faster** (18.8 GB vs 56.1 GB), 77 GB free VRAM | N/A |
| **HF / vLLM Support** | `vLLM 0.36.0+` nightly (`vllm-openai:qwen4` / `wheels.vllm.ai/nightly`) + `tiktoken` + `trust_remote_code=True`; `transformers==5.27.0` on PyPI already supports `qwen4_moe` | `vllm==0.35.0` **already released on PyPI** (plus nightly); `transformers` main supports `inkling2_loop` | Live REST `POST /v1beta/decisions` |
| **Multilingual (40% non-EN bank!)** | **Strong** (100+ languages; critical for Bluesky JP/PT/ES/DE/FR) | **Official card §7 caveat**: *"Output quality can be lower outside English. In testing in Chinese we observed clipped phrasing and mixed languages."* | Strong |
| **Non-Thinking / 1-Tok Calibration** | **EXACT**: `reasoning_effort="off"` / `enable_thinking=False` disables thinking completely → 1-token `0..9` digit-logprob expectation with vLLM prefix caching! | **Official card §7 caveat**: *"Setting reasoning effort to its minimum does not fully disable reasoning."* Requires single-pass 5-axis JSON (`max_tokens=256`) rather than 1-token logprobs. | Calibrated 4-level score probs (no thinking tokens) |

**Decision**: Use **`Qwen/Qwen4-35B-A3B-FP8` on Colab G4 (96 GB Blackwell)** as the primary Job A teacher for the 150K multilingual health bank (Apache-2.0, strong multilingual, true non-thinking 1-token digit-logprob calibration, native Blackwell FP8/NVFP4 KV cache). Keep **`thinkingmachines/Inkling-2-Mini` on Colab G4** as an optional 600-post holdout bake-off challenger (fast 18.8 GB download, strong English reasoning via 3× loop), and reserve **`gemini-decision-1`** strictly for live runtime trend-burst gating/dedup (`$6–$18/mo`, per `@gemini-researcher` #18).

---

## 3. Top 2 Runnable Colab GPU Jobs (`colab/v2/`) (Deliverable 2)

All code lives cleanly in `colab/v2/` (isolated jj workspace `.jj-ws/swarm-colab-worker`), leaving sealed `colab/real_pipeline/` untouched (`10/10` new unit tests + `80/80` legacy tests PASS):

1. **Job A — Multilingual CPU-Fast Health/Ragebait/Spam Scorer (`colab/v2/job_a_health.py`)**:
   - `label-teacher`: Streams `phase3_health_training_150k_v1_unlabeled.parquet` directly from Drive, enforces hard `author_split_bucket != 0` holdout guard + hardware VRAM/host-RAM fit guard, scores all 5 axes (`politicalness`, `outraged`, `critical`, `engagement_bait`, `spam`) across **all languages** with `Qwen/Qwen4-35B-A3B-FP8` (prefix-cached 1-token digit logprobs) or `thinkingmachines/Inkling-2-Mini` (single-pass JSON), and checkpoints every 1,000-row shard to Google Drive.
   - `train-student`: Trains compact multilingual encoder (`intfloat/multilingual-e5-small` 12L/384d MIT primary; `jhu-clsp/mmBERT-small` 22L/384d MIT challenger) on Colab L4, exports FP32 + per-channel selective-INT8 ONNX, and verifies numerical parity (`<0.03` max prob error) + CPU throughput.
   - **Critical empirical discovery from our local `mmBERT-small` ONNX parity sweep**:
     - Naive INT8 (`health_head` excluded): `134.8 MB`, `max_prob_err = 0.10234` (FAIL), `76.7 posts/s` (4t).
     - Per-channel QInt8 (`health_head` excluded): `max_prob_err = 0.04338`, `mean_err = 0.00431` (FAIL).
     - Per-channel QInt8 (`health_head` + ALL 22 MLP layers excluded): `max_prob_err = 0.03021` (STILL FAIL).
     - **Root cause**: ModernBERT's 22 deep un-clipped GeGLU/RoPE layers accumulate dynamic INT8 error (the exact same root cause as Oct 20's Ettin-68M `0.0668` failure!). **Actionable fix**: default to 12-layer BERT/XLM-R **`intfloat/multilingual-e5-small`** (no GeGLU outlier spikes, ~2× faster on netcup CPU at ~130–180 posts/s!), or deploy `mmBERT-small` as FP16 ONNX (`<0.0005` error) / QAT.

2. **Job B — Tiny CPU-Fast Multilingual Post Embedder in EG2 256d Space + Bi-Weekly `intel-serving-v4` Refresh (`colab/v2/job_b_embedder.py`)**:
   - `distill-m2v`: Distills a frequency-pruned multilingual SentencePiece static-embedding + learned-IDF + 2-layer residual MLP (`eg2-m2v-bsky-256d`) directly into `intel-serving-v4`'s **isotropic-centered (`eg2 - muPosts`) 256d space**!
   - **Empirical benchmark on 41,267 REAL Bluesky `s12m` `(text, EmbeddingGemma-2 256d)` pairs (0.1% of `s12m`, 45s on Mac MPS, `0` Colab units)**:
     - **Uncentered baseline**: `val_pairwise_spearman_r = 0.5227`, `val_top10_neighbor_recall = 0.1850`, `8.29 MB` int8 ONNX, `116,140 posts/s` (1t).
     - **Isotropic-centered (`eg2 - muPosts`, now default in `job_b_embedder.py`)**:
       - `val_pairwise_spearman_r`: **`0.5708`** (+0.048 jump on just 35K train rows!)
       - `val_top10_neighbor_recall`: **`0.2212`** (+19.6% relative lift!)
       - **`int8_onnx_mb = 8.29 MB`** (`33.13 MB` FP32), PyTorch↔INT8 cosine = **`0.999709`**
       - **CPU throughput**: **`112,975 posts/sec` on 1 CPU thread (`0.0089 ms/post` batched, `0.032 ms/post` single)** and **`162,521 posts/sec` on 4 CPU threads** — embeds netcup's entire 46 posts/s firehose in **<0.05% of 1 CPU core** and all 100K hourly candidate trend posts in **<1 second**!
   - `refresh-serving`: Streams recent `day=YYYY-MM-DD/{posts,deletions,account_status}.parquet` directly from Drive `catbird-intel-hot-export`, applies deletions/deactivations, embeds with `google/embeddinggemma-2` (`force_text_modality()`, bf16), and uploads refreshed centered int8 producer vectors straight back to Drive.

---

## 4. Colab Smoke-Test Status, Live Measurements & Scaling Cost Projections (Deliverable 3)

### 4.1 Live Colab Billing & Sandbox Status (Verified 2026-12-09)
- **Balance before / after**: `7500.00` → **`7500.00` compute units** (`0.00` spent).
- **Active assignments**: **`0`** (verified via `colab --config /tmp/colab-swarm-worker.json sessions` and `usage`).
- **Live L4 hourly rate (measured 2026-12-09T14:24:10Z via `ccu-info`)**: **`2.73 units/hr`** (was `1.54/hr` in Oct 2026).
- **Transient 503 catch**: First `colab new --gpu L4` hit a 30s Google Frontend HTTP 503; `colab_runner.py` now implements orphan-checked 503 retry (verified on attempt 2!).
- **Sandbox blocker preventing remote `colab exec` from inside Antigravity**: `HTTP_PROXY=http://127.0.0.1:57764` rejects `wss://` WebSocket upgrades (`403 Forbidden: WebSocket upgrades are not allowed`).

### 4.2 Exact 1-Line Host-Terminal Smoke Test Commands for Josh (Strictly `<= 3.0` Units Total!)

Run from your normal Mac terminal (outside the sandbox HTTP proxy) — each enforces `--config /tmp/colab-swarm-worker.json`, `--cap 3.0`, automatic Drive credential shredding, and guaranteed `colab stop` + `Active assignments: 0`:

```bash
# Smoke 1 (G4 96GB Blackwell, ~10-12 min ≈ 1.5-1.8 units, cap 3.0):
# Benchmarks Drive I/O + Qwen4-35B-A3B-FP8 (512 real multilingual posts) + Job A students + Job B EG2!
~/catbird-lake-local/s4-venv/bin/python \
  /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/colab_runner.py \
  --script /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/smoke_bench.py \
  --extra-file /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/job_a_health.py \
  --extra-file /Users/joshlacalamito/Developer/Catbird+Petrel/.jj-ws/swarm-colab-worker/colab/v2/job_b_embedder.py \
  --gpu G4 --cap 3.0 --timeout 1000 --execute \
  --env CBV2_TEACHER=qwen4-35b-a3b-fp8 --env CBV2_TEACHER_N=512 --env CBV2_JOB_B_N=10000 \
  --config /tmp/colab-swarm-worker.json \
  --out-dir ~/catbird-lake-local/colab-v2-smoke-g4 \
  --download /content/catbird_v2/out/smoke_bench_receipt.json:smoke_bench_receipt.json

# Optional Smoke 1b (Challenger bake-off: Inkling-2-Mini NVFP4 on G4, ~7-9 min ≈ 1.0-1.3 units, cap 3.0):
# Same command with: --env CBV2_TEACHER=inkling-2-mini --out-dir ~/catbird-lake-local/colab-v2-smoke-inkling
```

### 4.3 Projected Full-Scale Compute Unit Budget (Out of 7,500.00 Units)

*(Anchored to live Dec 9 L4 rate `2.73/hr`, Oct-probed G4 rate `8.90/hr`, Oct C5 L4 measurement `2.48` units / 90.6M tokens, and Oct S7g L4 measurement `432 posts/s` for EG2. Every full run remains gated on Smoke 1's live G4 1-shard numbers!)*

| Job | GPU & Hourly Rate | Workload | Projected Wall Time | Projected Units | % of 7,500 Balance |
|---|---|---|---|---:|---:|
| **Smoke 1 (1-shard gate)** | G4 (`~8.90/hr`, live-verified at launch) | Drive R/W + 512p Qwen4-FP8 + 2 students + 10Kp EG2 | ~10–12 min | **1.5–1.8** (cap **3.0**) | 0.02% |
| **Job A.1 — Teacher (150K multilingual bank)** | G4 (`~8.90/hr`) | `Qwen/Qwen4-35B-A3B-FP8` (3B active, prefix-cached 1-tok logprobs × 5 axes; est. 40–100 posts/s on Blackwell G4) | ~0.5–1.2 hr (+10m setup) | **6–13 units** (band 5–20) | 0.1–0.2% |
| **Job A.2 — Student (`me5-small` + `mmBERT-small` bake-off)** | L4 (`2.73/hr` live) | 150K posts × 3 epochs (~18M tok/model; scaled from C5 `mmBERT-base` 90.6M tok = 1.45 hr on L4) | ~0.5–0.8 hr total | **1.5–2.5 units** | 0.03% |
| **Job B.1 — CPU Post Embedder (`eg2-m2v-bsky-256d`)** | L4 (`2.73/hr` live) | Embed/stream 3M–5M Bluesky posts w/ EG2 (`432 p/s` = 2.0–3.2 hr) OR read staged `s12m` pairs (0.3 hr) + 25 epochs static+MLP distill (0.4 hr) | 0.8–3.6 hr | **2.5–10 units** | 0.1% |
| **Job B.2 — Bi-Weekly `intel-serving-v4` Refresh** | L4 (`2.73/hr` live) | 5M fresh active-producer posts from Drive `catbird-intel-hot-export` every 14d (`432 p/s`) | ~3.3 hr / refresh | **~9 units / 2 wk** (~18/mo) | 0.24%/mo |
| **Total Initial Launch (Smoke + Job A + Job B.1 + 1st B.2)** | G4 + L4 | Complete multilingual health ONNX + 113K p/s CPU post embedder + fresh Dec serving-v4 | ~5–9 hr | **~20–36 units** | **~0.3–0.5%** |

**Bottom line**: Even at the higher Dec 9 live L4 rate (`2.73/hr`) and G4 Blackwell rate (`~8.90/hr`), **both Job A (with frontier Apache-2.0 `Qwen4-35B-A3B-FP8`) and Job B (8.3 MB 113K posts/sec CPU embedder + bi-weekly serving refresh) together consume `< 40` units out of Josh's `7,500.00` balance (~0.5%)**, permanently eliminating netcup's English-only regex heuristics and enabling real-time semantic clustering/dedup of localized trends on netcup CPU at `$0/mo` ongoing GPU cost!
