# Catbird Archive Migration, GCP Cleanup & Unified ClickHouse Lakehouse Packet

**Date:** 2026-12-09  
**GCP Project:** `catbird-436600`  
**Workspace:** `catbird-intel` (isolated `jj` workspace `.jj-ws/swarm-archive-migrator`)

## Cold-Reader Summary

Catbird currently pays roughly **$28.25/month** in Google Cloud (`catbird-436600`) to hold two October Compute Engine boot snapshots and ~1.9 TB of historical Bluesky archive files in Cloud Storage, even though Josh already pays for a **30 TB Google Drive** storage pool (~25+ TB free). This packet documents an exact, byte-reconciled audit of every bucket, snapshot, and Drive archive folder; delivers a tested, resumable compaction-and-upload pipeline that packs `all-extract-20261024`'s 119,640 tiny Parquet files into **857 ~1 GiB ZSTD Parquet shards** on a ~$1.00 Spot VM; proves a **$0/month** ClickHouse querying architecture spanning every historical tier (2023 raw backfill through today's live firehose); and provides an explicitly validated 4-step `gcloud` authorization packet that cuts recurring GCP storage spend down to **~$0.02/month** with **zero data loss** and **zero Coldline early-deletion penalties**. Nothing destructive or billable has been executed — every destructive `gcloud` command and paid VM launch awaits Josh's explicit approval.

**Jargon glossary (first use):**
- **`.jss` (Jetstream segment):** ~256 MiB Zstd-framed raw Bluesky firehose/backfill archive files (immutable ground truth in Google Drive).
- **`all-extract-20261024`:** The full 2023–2026-10-24 extracted Parquet dataset decoded from all 7,393 `.jss` segments (`23.09B` event rows + `2.97B` post rows) currently sitting in GCS Standard storage across 119,640 tiny ~4–11 MiB files.
- **`hot-export`:** Nightly sealed Parquet exports of netcup's live ClickHouse `catbird` database (14 tables/day, ~1.73 GiB/day), stored in Google Drive so netcup only needs a rolling 14-day TTL on `posts` and `engagements`.
- **Coldline 90-day early-deletion trap:** GCS charges for the full 90-day minimum storage duration if any `COLDLINE` object is deleted or rewritten early. All `sources/` objects were rewritten to `COLDLINE` on `2026-10-28T09:01–09:11Z`, so deleting them before **`2027-01-26T09:11Z`** incurs early-deletion fees.
- **Netcup:** Catbird's production Linux server running live Bluesky ingest, ClickHouse (`127.0.0.1:9000`), and `catbird-intel-api` (`8 vCPU`, `15 GiB RAM` with `0 swap` / `~7.4 GiB` available, `135 GiB` free disk).

---

## Deliverable 1: Verified GCP & Google Drive Inventory

### 1.1 GCP `catbird-436600` Exact State (Live Read-Only Audit, 2026-12-09)

#### Compute Engine Snapshots (`~$5.28/mo` at ~$0.05/GB-mo)
| Snapshot Name | Source Disk | Location | Storage Bytes | GiB / GB | Created | Status | Safe to Delete? |
|---|---|---|---:|---:|---|---|---|
| `catbird-extract-boot-20261024` | `catbird-extract-20261022` (100 GB) | `us` | `54,571,103,168` | 50.82 GiB / 54.57 GB | `2026-10-24T12:01Z` | `READY` | **YES** (one-off Oct extractor boot disk; output is in `all-extract-20261024`) |
| `jetstream-selfhost-test-final-20261028` | `jetstream-selfhost-test` (200 GB) | `us-west1` | `51,092,239,808` | 47.58 GiB / 51.09 GB | `2026-10-28T08:57Z` | `READY` | **YES** (post-drain VM snapshot; all 3,721 segments verified in Drive per `hold-release-manifest.json`) |

#### Cloud Storage Buckets (`us-west1`, all have 7-day soft delete enabled)
| Bucket / Prefix | Storage Class | Objects | Exact Bytes | GiB | Est. $/mo | Disposition & Data-Loss Proof |
|---|---|---:|---:|---:|---:|---|
| `gs://catbird-436600-plan-30d/` | STANDARD | `0` | `0` | `0.00` | `$0.00` | Empty (30d/7d lifecycle active) |
| `gs://catbird-436600-plan-60d/` | STANDARD | `78` | `67,418,617,657` | `62.79` | `$1.26` | Auto-deletes **~2026-12-27..29** via existing `age: 60` + `daysSinceCustomTime: 60` lifecycle rules (contains `cid-20261028a` image CIDs 59.8 GB, `didmap.parquet` 2.77 GB, `O8`/`O9`/`O13`). Leave to auto-expire unless Josh wants `cid-20261028a` archived to Drive before Dec 27. |
| `gs://catbird-436600-jetstream-buffer-20261020/derived/all-extract-20261024/` | STANDARD | `119,733` | `915,603,225,871` | `852.72` | `$17.05` | **KEEP until Deliverable 2 completes** (`migration-complete-receipt.json` verified on Drive), then delete in Cleanup Step 4. |
| ↳ `events-*.parquet` (segs `0000..7392`, 23,087,718,211 rows) | STANDARD | `59,820` | `673,992,458,535` | `627.70` | `$12.55` | Compact into **631** ~1 GiB shards |
| ↳ `posts-*.parquet` (segs `0000..7392`, 2,968,021,245 rows) | STANDARD | `59,820` | `241,589,607,657` | `225.00` | `$4.50` | Compact into **226** ~1 GiB shards |
| ↳ `v2-*/ledger.json` (92 workers) + `manifest.tsv` | STANDARD | `93` | `21,159,679` | `0.02` | `$0.00` | Zero-byte reconciliation (`673,992,458,535 + 241,589,607,657 + 4,936,311 + 16,223,368 == 915,603,225,871` exact!) |
| `gs://catbird-436600-jetstream-buffer-20261020/derived/graph-events-v1/` | STANDARD | `2,351` | `37,033,821,395` | `34.49` | `$0.69` | **SUPERSEDED — SAFE TO DELETE NOW** (Cleanup Step 2). Segments `3671..6413`, 17-col `events` schema only (no `posts`); 100% superseded by `all-extract-20261024` (0 missing segs in `3671..6413`) AND raw `.jss` in Drive. |
| `gs://catbird-436600-jetstream-buffer-20261020/derived/graph-extract-6414-7392/` | STANDARD | `684` | `10,593,992,227` | `9.87` | `$0.20` | **SUPERSEDED — SAFE TO DELETE NOW** (Cleanup Step 2). Segments `6414..7392`, 17-col `events` schema only; 100% superseded by `all-extract-20261024` (0 missing segs in `6414..7392`) AND raw `.jss` in Drive. |
| `gs://catbird-436600-jetstream-buffer-20261020/sources/.../segments/` | **COLDLINE** | `~11,163` | `1,012,397,867,173` | `942.87` | `$3.77` | **NEVER delete/rewrite before `2027-01-26T09:11Z`!** All objects have `Creation Time = Storage Class Update Time = 2026-10-28T09:01..09:10Z`. **100% verified in Drive**: `3,721` overflow-drained segments (`hold-release-manifest.json` `closed_runs=3721`, `total_media_bytes=1,012,126,724,316`, `unresolved_attempts=0`) + diagnostic-skip `seg_00000002u5.jss` verified in Drive (`1lSYNMCdG4RDQo4YgyE9PMG6g36_pioYk`, `268,980,444 B`). Auto-delete via `age: 92` lifecycle rule on **`2027-01-28`** ($0 early-deletion penalty). |
| `gs://catbird-436600-jetstream-buffer-20261020/sources/.../snapshots/` | **COLDLINE** | `6` | `5,714,971,046` | `5.32` | `$0.02` | **CRITICAL CATCH — NOT IN DRIVE!** Contains 3 Pebble repo-backfill status checkpoints (`repo_snapshots_20261022/23/24.jsonl.zst`, 46.0M DID rows). **Excluded** from the Step 3 lifecycle rule so zero unique data is lost! |
| `gs://catbird-436600-jetstream-buffer-20261020/sources/.../unsealed/` | **COLDLINE** | `2` | `208,037,112` | `0.19` | `<$0.01` | **NOT IN DRIVE** (`seg_00000005pd.jss`, `index=7393`, `status=unsealed_at_collector_stop` on `2026-10-24T10:37Z`; overlaps `hot-export/day=2026-10-24`). **Excluded** from Step 3 lifecycle rule for zero-loss safety. |
| `control/` + `indexes/` + `retained-authority-final-20261027T1617Z/` | STANDARD | `3,727` | `105,397,692` | `0.10` | `<$0.01` | Keep (`99.1 MB` SQLite/JSON audit trail + 3,721 drain index receipts). |
| **TOTAL RECURRING GCP STORAGE TODAY** | — | — | — | **~1,962 GiB** | **~$28.27/mo** | **Post-cleanup steady state (after Feb 2027): ~$0.02/mo (99.9% reduction!)** |

### 1.2 Google Drive Verification & Root Cause of the Nov 15 `hot-export` Split

1. **Zero gaps across all 51 calendar days (`2026-10-19` through `2026-12-08`):**
   - `CatbirdCommunity/catbird-lake/hot-export/` (`13tCh7MmqAnA7iUQN1Vd9mg2HMNrGRdRb`): **27 days** (`day=2026-10-19`..`day=2026-11-14`)
   - `My Drive/catbird-intel-hot-export/` (`128gwE1-dP-n6t2WNYihjHF2ma9_EJGxN`): **24 days** (`day=2026-11-15`..`day=2026-12-08`, updated nightly ~00:33Z by netcup `catbird-intel-export.timer`)
   - **Completeness audit across all 51 days:** `51/51` days present, **`0` missing days**, **`0` extra days**, **`0` anomalies** (every single day contains all `15` files: `14` non-empty `.parquet` tables + `manifest.json`, schema `catbird.hot-export.v1`).
   - **51-day totals:** `179,680,109` posts, `1,300,376,012` engagements, `120,603,957` follows, `1,776,324,153` total rows across all 14 tables, **`94,510,864,106` bytes (`88.02 GiB`)**, averaging **`1.73 GiB/day`**.
   - **Exact boundary continuity across the Nov 14 -> Nov 15 split:**
     - `day=2026-11-14` (`CatbirdCommunity/catbird-lake/hot-export`): `posts=3,431,627`, `seq=27156813939..27196051965`
     - `day=2026-11-15` (`My Drive/catbird-intel-hot-export`): `posts=3,357,306`, `seq=27196051990..27229365556`
     - **Delta across split: `+25` firehose seqs (~1 ms) — zero missed events!**
   - *(Note on 4 minor seq jumps elsewhere: `2026-11-29` had a `+237,219` seq reconnect jump, and `2026-12-01..02` showed a `-955M` relay-cluster switch between Bluesky US-East/US-West relays; `2026-10-19` contained an outlier `max_seq=27154608892` from a late-indexed record. None are missing days.)*
2. **Exact root cause of why `hot-export` split on Nov 15:**
   - On `2026-11-08` (commit `zuqsxzorlzpz`), `upload_export_to_drive.py` backfilled `2026-10-20..11-07` and ran nightly through `2026-11-14` (`2026-11-15T00:34Z`) using a full-Drive OAuth token targeting `CatbirdCommunity/catbird-lake/hot-export`. That OAuth token stopped working after 7 days (standard Google OAuth test-app refresh token expiry: Nov 8 -> Nov 15 = exactly 7 days).
   - On `2026-11-20` (committed in `tonyoxtqlwxn`: *"Narrow Drive export token to `drive.file` (#1)"*), Josh replaced netcup's token via `ops/mint_drive_token.py` with a least-privilege `drive.file` scope token so netcup can never read/modify unrelated Drive files. Because `drive.file` cannot see or write into pre-existing folders created by other apps (`CatbirdCommunity/catbird-lake/hot-export`), `upload_export_to_drive.py` created its own app-owned root `My Drive/catbird-intel-hot-export` (`2026-11-20T14:47:02Z`), immediately uploaded the 5 locally queued days (`day=2026-11-15`..`day=2026-11-19`, `14:47..14:49Z`), and has uploaded nightly there ever since.
   - **Recommendation:** Keep netcup's narrow `drive.file` security posture intact (do NOT widen netcup to full Drive!). Instead, unify both folders virtually in the read-only ClickHouse gateway (Deliverable 3), OR optionally drag `day=2026-10-19..2026-11-14` into `catbird-intel-hot-export` in Drive UI once (0 bytes transferred).
3. **Raw `.jss` Drive Archive (`CatbirdCommunity/archives/gce-selfhost-001/segments/`, `16Zd7n4pwTSDMDsnP9chX2Ci0r0ahEy45`):**
   - Verified `18` hex shard folders (`00000000..0000000e`), **`3,721` `catbird-overflow-<sha256>` folders** (1:1 match with `hold-release-manifest.json`'s `closed_runs: 3721` and GCS `indexes/drive-retained-overflow/v1/`), and `seg_00000002u5.jss` + receipt verified present.

---

## Deliverable 2: Tested Compaction + Drive Upload Pipeline (`all-extract-20261024`)

### 2.1 Implemented & Tested Artifacts
- [ops/gce/compact_and_upload_all_extract.py](compact_and_upload_all_extract.py) — Deterministic shard planner, streaming PyArrow ZSTD-6 compactor (`write_page_index=True`, `use_dictionary=True`), durable SQLite 24h rolling quota ledger (`730 GB / 24h` safety cap), 64 MiB chunked resumable Drive uploader with `size` + `md5Checksum` post-upload verification, per-shard JSON receipts, `compacted_manifest.parquet`, `SHA256SUMS.txt`, and final `migration-complete-receipt.json` gate.
- [ops/gce/spot_vm_bootstrap_compact.sh](spot_vm_bootstrap_compact.sh) — Idempotent Spot VM runner with GCS checkpoint sync on `EXIT`/`SIGTERM` (Spot preemption resilient) and optional `AUTO_POWEROFF=1`.
- [ops/gce/test_compact_and_upload_all_extract.py](test_compact_and_upload_all_extract.py) — Unit & integration test suite (`4/4` passing: end-to-end compaction + completeness receipt + idempotency, rolling 24h quota pause & Wave-2 resume, row-mismatch hard refusal before upload, existing Drive MD5 conflict refusal).

### 2.2 Real-Data Measurements & Dry-Run Plan (`manifest.tsv`, 119,640 Files)
Running `compact_and_upload_all_extract.py --plan-only` against the real `15.47 MiB` `manifest.tsv` downloaded from GCS (and benchmarking against 4 real GCS Parquet files):
- **Why PyArrow ZSTD-6 (not `clickhouse-local`) for compaction:** Real benchmarks on downloaded GCS files showed `clickhouse-local` bloated `events` by **+14.3% to +19.0%** (default writer skips Arrow dictionary tuning), whereas `pyarrow.parquet.ParquetWriter(compression="zstd", compression_level=6, use_dictionary=True, write_page_index=True, version="2.6")` with `1,000,000`-row row groups (`events`) / `250,000`-row row groups (`posts`) **shrank output by `-2.21%`** at **`33.7–35.6 MiB/s` per core** with **bit-exact `cityHash64(did, rkey, seq)` parity** verified in `clickhouse local`!
- **Exact planned shard layout (`--target-shard-bytes=1073741824`):**
  - `events/`: **631 shards** (`59,820` source files -> `627.70 GiB` input -> `~613.8 GiB` output, `23,087,718,211` rows)
  - `posts/`: **226 shards** (`59,820` source files -> `225.00 GiB` input -> `~220.1 GiB` output, `2,968,021,245` rows)
  - **Total:** **857 shards** (140× file-count reduction from 119,640!), **`~833.94 GiB` (`~895.4 GB`)** output, **`26,055,739,456` rows**.
  - **Manifest path bug handled:** Strips virtual `/all/` and `/posts/` mount prefixes recorded in `manifest.tsv` so all 119,640 objects resolve cleanly to `derived/all-extract-20261024/<worker>/events/<filename>`.
- **2-Wave 750 GB / 24h Schedule (`daily_cap = 730 GB ≈ 679.87 GiB`, leaving 20 GB/24h headroom for netcup's `~1.86 GB/day` nightly `hot-export`):**
  - **Wave 1 (Day 1):** Compact & upload ~695 shards (`<= 730 GB / 679.9 GiB`), ~3–5 hours on `n2d-standard-8` Spot -> script checkpoints SQLite journal to GCS, exits `0`, VM powers off (`$0` during 24h cooldown).
  - **Wave 2 (Day 2, >= 24h15m after Wave 1 start):** Launch identical Spot VM -> pulls checkpoint from GCS -> compacts & uploads remaining ~162 shards (`~165 GB / 154 GiB`, ~1–1.5 hours) -> verifies 100% of 857 shards, 119,640 source files, and 26,055,739,456 rows -> uploads `compacted_manifest.parquet`, `SHA256SUMS.txt`, and `migration-complete-receipt.json` to Drive + GCS -> VM deletes itself.

### 2.3 Exact One-Time Migration Cost Estimate (`us-west1-b`)
| Cost Component | Calculation | Est. Cost |
|---|---|---:|
| Compute: `n2d-standard-8` Spot (`us-west1-b`, 8 vCPU, 32 GiB RAM) | `~$0.08–$0.10/hr × ~6–8 active hrs` (Wave 1 + Wave 2) | `$0.50–$0.80` |
| Scratch boot disk: `100 GB` `pd-balanced` (`auto-delete=yes`) | `$0.10/GB-mo × 100 GB × (8/730)` | `$0.11` |
| GCS -> GCE reads (same-region `us-west1` STANDARD) | `852.7 GiB × $0.00/GiB` | `$0.00` |
| GCS Class B GET ops (`119,640` reads) + Class A checkpoint ops (`~200`) | `119,640 × $0.004/10,000 + 200 × $0.05/10,000` | `$0.05` |
| GCE -> Google Drive API upload egress | Google-owned network / Google APIs (`$0.00`, proven during 1.01 TB `gce-selfhost-001` drain) | `$0.00` |
| **Total One-Time Migration Cost** (with 2× Spot preemption buffer) | **Payback period vs `$17.05/mo` GCS savings: `< 5 days`!** | **`$0.66–$1.50` (cap `$3.00`)** |

### 2.4 Validated 4-Step Spot VM Launch Plan (Requires Josh Authorization)

- **Step 1: Syntax Validation via `gcloud help`** — Validated live on `gcloud compute instances create`, `gcloud compute scp`, `gcloud compute ssh`, and `gcloud compute instances delete`.
- **Step 2: Parameter Verification** — Confirmed:
  - Least-privilege service account `catbird-archive-buffer@catbird-436600.iam.gserviceaccount.com` ALREADY holds `roles/storage.bucketViewer` + `roles/storage.objectUser` on `gs://catbird-436600-jetstream-buffer-20261020` (zero IAM changes required).
  - `gcloud compute instances create` supports `--provisioning-model=SPOT`, `--instance-termination-action=DELETE`, `--max-run-duration=8h`, `--boot-disk-size=100GB`, `--boot-disk-type=pd-balanced`, `--zone=us-west1-b`, `--project=catbird-436600`, `--quiet`. It does **not** support `--dry-run` or `--validate-only`.
  - `gcloud compute scp` and `gcloud compute ssh` **do** support `--dry-run`.
  - `gcloud compute instances delete` supports `--zone=us-west1-b`, `--delete-disks=all`, `--project=catbird-436600`, `--quiet` (no `--dry-run`).
- **Step 3: Dry-Run Command Proposal** — Before creating the VM, verify local plan with `--plan-only` (already verified: 857 shards, 0 errors), and preview `scp`/`ssh` commands with `--dry-run`:
  ```bash
  gcloud compute scp --dry-run --project=catbird-436600 --zone=us-west1-b --quiet \
    ~/.config/catbird-intel/drive-oauth.json \
    ops/gce/compact_and_upload_all_extract.py \
    ops/gce/spot_vm_bootstrap_compact.sh \
    catbird-compact-w1:~/
  ```
  ```bash
  gcloud compute ssh --dry-run --project=catbird-436600 --zone=us-west1-b --quiet \
    catbird-compact-w1 \
    --command="chmod 600 ~/drive-oauth.json && DRIVE_OAUTH_JSON=~/drive-oauth.json AUTO_POWEROFF=1 bash ~/spot_vm_bootstrap_compact.sh"
  ```
- **Step 4: Command Proposal & Authorization** — Launching paid GCE instances and deleting instances require explicit user authorization. Run one single command at a time (Wave 1 = `catbird-compact-w1`; Wave 2 >= 24h15m later = `catbird-compact-w2`):
  ```bash
  gcloud compute instances create catbird-compact-w1 \
    --project=catbird-436600 \
    --zone=us-west1-b \
    --machine-type=n2d-standard-8 \
    --provisioning-model=SPOT \
    --instance-termination-action=DELETE \
    --max-run-duration=8h \
    --image-family=debian-12 \
    --image-project=debian-cloud \
    --boot-disk-size=100GB \
    --boot-disk-type=pd-balanced \
    --service-account=catbird-archive-buffer@catbird-436600.iam.gserviceaccount.com \
    --scopes=storage-rw \
    --quiet
  ```
  Fallback cleanup if the VM has not already auto-deleted:
  ```bash
  gcloud compute instances delete catbird-compact-w1 \
    --project=catbird-436600 \
    --zone=us-west1-b \
    --delete-disks=all \
    --quiet
  ```

---

## Deliverable 3: Unified ClickHouse Historical Queryability Architecture ($0/mo Extra Infra)

### 3.1 Architecture Comparison

| Option | Extra $/mo | Disk Impact (Mac 63 GiB free / Netcup 135 GiB free) | Netcup RAM Risk (15 GiB / 0 swap / 7.4 GiB free) | Evaluation |
|---|---:|---|---|---|
| **Option A (RECOMMENDED): Mac `clickhouse local` + Loopback S3/HTTP-Range Drive Gateway (`drive_parquet_gateway.py` or `rclone serve s3 --vfs-cache-mode off`) + Read-Only SSH Tunnel to Netcup (`remote()`)** | **$0/mo** | **0 GiB permanent** on Mac & Netcup! Pure HTTP `Range` streaming reads only Parquet footer + projected columns + non-pruned row groups. | **Zero** (heavy historical scans execute on Mac CPU/RAM; netcup serves only live 14d tail over `--readonly=1` SSH tunnel). | **PRIMARY WINNER** — unifies all 4 tiers in one SQL query, transparently bridges the Nov 15 Drive folder split, handles Oct 28 schema evolution, and never threatens Mac's 60 GiB `ctl` disk floor. |
| **Option B (Complementary): Netcup ClickHouse + Loopback `drive_parquet_gateway.py` for bounded server-side batch rollups** | **$0/mo** | **0 GiB** on Netcup (no disk sync). | **Safe ONLY** with `--readonly=1 --max_threads=2 --max_memory_usage=2000000000 --max_bytes_before_external_group_by=1000000000` over manifest-pruned day lists (1–14 days). NEVER wildcard-scan 857 shards on netcup! | **USE FOR** scheduled 30d/90d baseline jobs on netcup without extending live table TTLs past 14d. |
| **Option C (Rejected for bulk): Mac `clickhouse local` directly over macOS Google Drive File Provider (`~/Library/CloudStorage/...`) or FUSE** | **$0/mo** | **DANGEROUS on File Provider!** Apple File Provider downloads whole files on open -> globbing 88 GiB `hot-export` or 834 GiB `all-extract` **exhausts Mac's 63 GiB free SSD and breaks `ctl`'s 60 GiB build floor!** | Zero | **REJECTED for bulk/historical queries** (safe only for single small files like `manifest.json` or `feedgens.parquet`). |
| **Option D (Rejected): Load 922 GiB into Netcup ClickHouse / R2 / ClickHouse Cloud** | **$17–$150+/mo** | Exceeds Netcup's 135 GiB free disk by 7×. | High OOM risk on 15 GiB RAM. | **REJECTED** — unnecessary spend when 30 TB Drive is already paid. |

### 3.2 How All 4 Data Tiers Map Into One ClickHouse Query Surface
1. **Tier 0 — Raw `.jss` archive (`~4 TB` in Drive):** Immutable ground truth. Queried ONLY for rare forensic fields not in `all-extract` via on-demand streaming pipe:
   `node decode_segments.mjs seg_XXXX.jss | clickhouse local --input-format JSONEachRow --query "..."`
2. **Tier 1 — Compacted `all-extract-20261024` (`857` shards in Drive, `2023..2026-10-24T09:23Z`):** Served at `s3('http://127.0.0.1:8787/catbird/all-extract-20261024/{events,posts}/...')`. Filtered to `indexed_at < '2026-10-19 00:00:00'` in unified views to eliminate overlap with Tier 2; `compacted_manifest.parquet` prunes 99% of shards by `(min_seq, max_seq, min_time, max_time)` before touching Drive!
3. **Tier 2 — Nightly `hot-export` (`51` days `2026-10-19..2026-12-08`+, `88.02 GiB`, growing `+1.73 GiB/day`):** Served at `s3('http://127.0.0.1:8787/catbird/hot-export/day=YYYY-MM-DD/<table>.parquet')`. The gateway **transparently merges both Drive folders** (`CatbirdCommunity/catbird-lake/hot-export` + `My Drive/catbird-intel-hot-export`), and `SETTINGS input_format_parquet_allow_missing_columns = 1` seamlessly handles pre-Oct-28 files missing `image_cids`/`image_mimes`.
4. **Tier 3 — Live Netcup ClickHouse (`catbird.*`, rolling 14d TTL):** Queried via read-only SSH tunnel `remote('127.0.0.1:19000', 'catbird', 'posts')` filtered to `indexed_at >= '<last_exported_day + 1> 00:00:00'` (today's un-exported live tail!).

### 3.3 Working Prototype & Real Measured Verification Receipts
Implemented in:
- [ops/lakehouse/drive_parquet_gateway.py](../lakehouse/drive_parquet_gateway.py) (zero-dependency loopback S3 ListObjectsV2 + `HEAD` + HTTP `Range` proxy over Google Drive, strictly read-only, `3/3` unit tests passing in [ops/lakehouse/test_drive_parquet_gateway.py](../lakehouse/test_drive_parquet_gateway.py))
- [ops/lakehouse/unified_history_views.sql](../lakehouse/unified_history_views.sql) (canonical ClickHouse views with explicit schemas)
- [ops/lakehouse/rclone-lakehouse.conf.example](../lakehouse/rclone-lakehouse.conf.example) (drop-in `rclone serve s3` + `union` alternative)

**Live Prototype Benchmark (executed 2026-12-09 on Mac `clickhouse local 26.9.24.8` against REAL Drive + Netcup data):**
- **Critical optimization discovered:** Passing explicit Parquet column schemas to `s3(...)` eliminates ClickHouse's 4 MB schema-inference `GET_200` and forces **100% HTTP `Range` reads** (`0.29%` of file for `count()`, `0.38%` of file for 1-column `GROUP BY` on a 22.6 MB `events` shard!).
- **Live 3-tier unified query (`5.66s` wall clock, `7,430,519` posts total, `0` bytes saved to disk):**
  - `1_all_extract_sample`: `85,830` posts (`491` unique authors)
  - `2a_drive_hot_2026-10-19` (**LIVE 303 MB file from OLD Drive folder**, pre-Oct-28 schema without `image_cids`): `1,908,737` posts (`403,946` unique authors)
  - `2b_drive_hot_2026-12-08` (**LIVE 602 MB file from NEW Drive folder**): `3,574,877` posts (`581,283` unique authors)
  - `3_netcup_live_2026-12-09` (**LIVE Netcup ClickHouse** via read-only SSH tunnel): `1,861,075` posts (`394,214` unique authors)
  - **Gateway HTTP metrics:** `heads=4, lists=2, range_gets=28, full_gets=0`, **`69.03 MiB` transferred out of `870.6 MiB` (`7.93%`!)**.
- **Live Nov 14 + Nov 15 split-seam glob (`0.97s`):** `s3('http://127.0.0.1:8787/catbird/hot-export/day=2026-11-1{4,5}/feedgens.parquet', ...)` returned `2026-11-14: 469`, `2026-11-15: 398` seamlessly across both Drive folders!

---

## Deliverable 4: Validated 4-Step `gcloud` Cleanup Authorization Packet

All commands below target `--project=catbird-436600`, use `--quiet`, contain **zero** shell chaining/pipes/redirection, and have been leaf-validated via `gcloud help <leaf_command>`. Per `gcloud/SKILL.md` (`references/attribution.md`), terminal executions by an agent must prefix `CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:gcloud; plugin:google-cloud-developer)"`, while user/script commands omit it. **Every destructive command below is on the Prohibited Operations denylist — autonomous execution is FORBIDDEN; explicit authorization from Josh is required before running each step.**

### Cleanup Phase A: Delete Two Obsolete October Compute Engine Snapshots (Saves `~$5.28/mo` Immediately)
- **Step 1: Syntax Validation via `gcloud help compute snapshots delete`** — Completed live (`gcloud compute snapshots delete SNAPSHOT_NAME [SNAPSHOT_NAME ...] [GCLOUD_WIDE_FLAG ...]`).
- **Step 2: Parameter Verification** — Positional snapshot names (`catbird-extract-boot-20261024`, `jetstream-selfhost-test-final-20261028`), `--project=catbird-436600`, `--quiet`. Verified in help output: **neither `--dry-run` nor `--validate-only` is supported** by `gcloud compute snapshots delete`.
- **Step 3: Dry-Run Command Proposal** — Read-only verification preview of exact targets before deletion (since `--dry-run` is unsupported):
  ```bash
  gcloud compute snapshots list --project=catbird-436600 --quiet --filter="name=(catbird-extract-boot-20261024 jetstream-selfhost-test-final-20261028)" --format="json(name,storageBytes,storageLocations,creationTimestamp,status)"
  ```
- **Step 4: Command Proposal & Authorization** — **`gcloud compute snapshots delete` is on the Prohibited Operations denylist (`gcloud * delete`). Autonomous execution is FORBIDDEN; explicit user authorization is required before proceeding:**
  ```bash
  gcloud compute snapshots delete catbird-extract-boot-20261024 jetstream-selfhost-test-final-20261028 --project=catbird-436600 --quiet
  ```

### Cleanup Phase B: Delete Superseded `derived/graph-events-v1/` & `derived/graph-extract-6414-7392/` (Saves `~$0.89/mo` Immediately; `44.36 GiB` STANDARD, `$0` Early-Deletion Fee)
- **Step 1: Syntax Validation via `gcloud help storage rm`** — Completed live (`gcloud storage rm [URLS ...] [--recursive] [GCLOUD_WIDE_FLAG ...]`).
- **Step 2: Parameter Verification** — Uses `--recursive` on the two superseded `STANDARD`-class prefixes (`3,035` objects total, `47,627,813,622 B`), `--project=catbird-436600`, `--quiet`. Verified in help output: **neither `--dry-run` nor `--validate-only` is supported** by `gcloud storage rm`. Zero-data-loss proof: 100% of segments `3671..7392` exist in `derived/all-extract-20261024/` AND raw `.jss` exist in Drive. (7-day bucket soft delete provides a 7-day undo window.)
- **Step 3: Dry-Run Command Proposal** — Read-only verification preview of exact sizes before deletion (since `--dry-run` is unsupported):
  ```bash
  gcloud storage du --summarize --total --project=catbird-436600 --quiet gs://catbird-436600-jetstream-buffer-20261020/derived/graph-events-v1/ gs://catbird-436600-jetstream-buffer-20261020/derived/graph-extract-6414-7392/
  ```
- **Step 4: Command Proposal & Authorization** — **`gcloud storage rm` is destructive and requires explicit user authorization. Autonomous execution is FORBIDDEN:**
  ```bash
  gcloud storage rm --recursive --project=catbird-436600 --quiet gs://catbird-436600-jetstream-buffer-20261020/derived/graph-events-v1/
  ```
  ```bash
  gcloud storage rm --recursive --project=catbird-436600 --quiet gs://catbird-436600-jetstream-buffer-20261020/derived/graph-extract-6414-7392/
  ```

### Cleanup Phase C: Attach Post-Jan-26 Coldline Lifecycle Rule on Verified `sources/.../segments/` (Saves `~$3.77/mo` Starting `2027-01-28`, `$0.00` Early-Deletion Penalty)
- **Step 1: Syntax Validation via `gcloud help storage buckets update`** — Completed live (`gcloud storage buckets update [URL ...] [--lifecycle-file=LIFECYCLE_FILE] [GCLOUD_WIDE_FLAG ...]`).
- **Step 2: Parameter Verification** — Uses `--lifecycle-file=ops/gce/coldline-lifecycle-segments-post-jan26.json`, `--project=catbird-436600`, `--quiet`. Verified in help output: **neither `--dry-run` nor `--validate-only` is supported** by `gcloud storage buckets update`.
  - **Safety guardrails inside [ops/gce/coldline-lifecycle-segments-post-jan26.json](coldline-lifecycle-segments-post-jan26.json):**
    - `age: 92` (>= 90-day Coldline minimum + 48h clock safety margin; objects created `2026-10-28T09:01..09:10Z` will **NOT** be touched until **`2027-01-28`**, strictly after `2027-01-26T09:10:15Z`, guaranteeing **$0.00 early-deletion penalty** even if the rule is attached today!)
    - `matchesStorageClass: ["COLDLINE"]` (cannot touch any `STANDARD` object in `derived/`, `indexes/`, `control/`, or `retained-authority-final-*`!)
    - `matchesPrefix: ["sources/gce-selfhost-001/buffer-admission-20261020/segments/"]` (**explicitly excludes** `sources/.../snapshots/` [5.32 GiB] and `sources/.../unsealed/` [198 MiB], which are NOT in Drive and cost only `$0.02/mo` in Coldline!)
- **Step 3: Dry-Run Command Proposal** — Verify current bucket has no existing lifecycle rules that would be overwritten (already verified: `lifecycle_config` is currently unset):
  ```bash
  gcloud storage buckets describe gs://catbird-436600-jetstream-buffer-20261020 --project=catbird-436600 --quiet --format="json(name,lifecycle_config,soft_delete_policy)"
  ```
- **Step 4: Command Proposal & Authorization** — **Updating bucket lifecycle to schedule automated object deletion requires explicit user authorization. Autonomous execution is FORBIDDEN:**
  ```bash
  gcloud storage buckets update gs://catbird-436600-jetstream-buffer-20261020 --lifecycle-file=ops/gce/coldline-lifecycle-segments-post-jan26.json --project=catbird-436600 --quiet
  ```

### Cleanup Phase D (ONLY AFTER Deliverable 2 Completes!): Delete Migrated `derived/all-extract-20261024/` (Saves `~$17.05/mo`; `852.72 GiB` STANDARD)
- **MANDATORY PRE-GATE:** Do **NOT** execute until `migration-complete-receipt.json` exists in BOTH Drive and `gs://catbird-436600-jetstream-buffer-20261020/control/all-extract-compact-state/migration-complete-receipt.json` with:
  - `"safe_to_delete_gcs_prefix": true`
  - `"shards_verified": 857`
  - `"source_files_verified": 119640`
  - `"output_rows_verified": 26055739456`
- **Step 1: Syntax Validation via `gcloud help storage rm`** — Completed live (`gcloud storage rm --recursive ...`).
- **Step 2: Parameter Verification** — Targets `gs://catbird-436600-jetstream-buffer-20261020/derived/all-extract-20261024/` (`119,733` STANDARD objects, `915,603,225,871 B`), `--recursive`, `--project=catbird-436600`, `--quiet`. Verified in help output: **neither `--dry-run` nor `--validate-only` is supported** by `gcloud storage rm`.
- **Step 3: Dry-Run Command Proposal** — Read-only verification of the cryptographic completion receipt before deletion:
  ```bash
  gcloud storage cat --project=catbird-436600 --quiet gs://catbird-436600-jetstream-buffer-20261020/control/all-extract-compact-state/migration-complete-receipt.json
  ```
- **Step 4: Command Proposal & Authorization** — **`gcloud storage rm` is destructive and requires explicit user authorization AFTER verifying Step 3's receipt. Autonomous execution is FORBIDDEN:**
  ```bash
  gcloud storage rm --recursive --project=catbird-436600 --quiet gs://catbird-436600-jetstream-buffer-20261020/derived/all-extract-20261024/
  ```

---

## Monthly GCP Cost Trajectory Summary

| Milestone | Monthly GCP Storage Cost | Cumulative Savings |
|---|---:|---:|
| Today (2026-12-09 baseline) | **~$28.27/mo** | — |
| After Phase A (snapshots) + Phase B (superseded `derived/*`) | **~$22.10/mo** | `-$6.17/mo` immediately |
| After Deliverable 2 Spot VM (~$1.00 one-time) + Phase D (`all-extract` rm) | **~$5.05/mo** | `-$23.22/mo` (~5-day payback) |
| After ~2026-12-28 (`plan-60d` automatic 60-day expiry) | **~$3.79/mo** | `-$24.48/mo` |
| After 2027-01-28 (Phase C Coldline `age: 92` auto-delete on `segments/`) | **~$0.02/mo** | **`-$28.25/mo` (99.9% cut!)** |
