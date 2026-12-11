# catbird-intel

Catbird Intel ingests Bluesky events into ClickHouse and serves community discovery, onboarding, and graph lookups through an HTTP API. The service definitions and timers are in [deploy](deploy/).

Research runbooks also cite the surrounding Catbird workspace. In a full checkout, `catbird-intel/` and the workspace’s `docs/` directory sit next to each other.

## Run the local checks

Install the locked dependencies with Bun, then run the tests and type checker from the repository root:

```sh
bun install --frozen-lockfile
bun test
bun run typecheck
```

The API entry point is `src/api.ts`. To exercise the onboarding engine, you also need a compatible serving bundle and onboarding pool. The [onboarding checks](eval/onboarding/README.md) describe the files and local startup.

## October 20 model review

The October 20 review withdrew the Phase 1–6 completion claims. Earlier model benchmarks measured placeholder models or vectors, and the Phase 1 v0 evaluation included supplemental evaluation follows in construction. Use the archived artifacts only to reproduce that historical review. In the full Catbird workspace, the review and decisions are in `../docs/execution-plans/2026-10-19-catbird-community-intelligence-master-plan.md` and `../docs/DECISIONS.md`.

Retired implementations and reports live under `archive/invalidated_stubs_20261019/`. The following tools supported the replacement evaluation.

- Export real, unlabeled posts and the author-disjoint human-review holdout with `ops/export_training_banks_v1.py`. Keywords select holdout strata; they do not supply labels.
- `ops/sync_lakehouse_and_training_banks.py` uploads only the explicit v1 health bank and does not rediscover invalidated models or v0 training banks.
- `ops/quarantine_invalidated_drive_v1.py` inventories known invalidated Drive artifacts; `--apply` moves and verifies them, preserving checksums and recording recovery metadata.
- See `colab/` for the replacement real-teacher/Ettin pipeline. No quality threshold is locked before Josh reviews the holdout. A 32-row local smoke test validates mechanics only.

## Ingest Bluesky events

The service reads the Jetstream v2 live stream (official `@bsky/jetstream` SDK, unauthenticated, `app.bsky.feed.*`, `app.bsky.graph.*`, `app.bsky.actor.*`, plus identity/account events) and writes ClickHouse database `catbird`.

- Ingest delivers rows at least once. As events arrive, the process starts a flush at 15,000 buffered rows or after `FLUSH_MS` elapses. The default interval is 1.5 seconds and the systemd unit sets it to 2 seconds. Only a successful batch write advances the saved cursor.
- Record tables use the repository revision to resolve repeated writes and deletions. The key varies by table. Posts use `(did, rkey)`, engagements use `(did, kind, rkey)`, and profiles use `did`. See the [ingest schema](sql/001_catbird_schema.sql).
- **Deletes:** a delete becomes a row with `is_deleted = 1` under the same key, plus a row in `catbird.deletions` (30-day ledger). Read with `FINAL ... WHERE is_deleted = 0`, or use the `v_*` views.
- **Retention:** posts and engagements (likes/reposts) keep 14 days. The follow/block/list/starter-pack/feed/profile/visibility tables are permanent current state.
- **Health:** a row every 10 s in `catbird.ingest_health` (lag, events, rows, reconnects, flush time, RSS).
- **Resource caps:** systemd `CPUQuota=200%`, `MemoryMax=3G`, `Nice=10`.

The [deployment script](deploy/deploy.sh) synchronizes the checkout to the host, installs dependencies, applies every SQL file under `sql/`, installs systemd units, and reloads the unit definitions. Starting or restarting a service is a separate operation.

To inspect ingest lag and throughput, query the health table:

```sql
-- lag and throughput, last hour
SELECT ts, events, lag_ms, flush_ms, rss_mb FROM catbird.ingest_health WHERE ts > now() - INTERVAL 1 HOUR ORDER BY ts;
-- gaps: health intervals with no events or lag over 60 s
SELECT count() FROM catbird.ingest_health WHERE events = 0 OR lag_ms > 60000;
```
