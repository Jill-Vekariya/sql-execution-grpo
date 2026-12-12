# Saved gold-query failure analysis

All 720 failures from the saved 16,371-query TRAIN/VAL audit are accounted for exactly once.
The classification uses saved evidence. The replays use checksum-verified SQLite snapshots from official TRAIN.

| Observed mechanism | Queries |
|---|---:|
| compound select ordering | 2 |
| missing column | 208 |
| missing table | 142 |
| resource memory limit | 28 |
| resource result limit | 5 |
| resource row limit | 138 |
| resource timeout | 197 |

## Interpretation

- Missing table/column errors establish incompatibility between saved SQL and the frozen SQLite snapshot; they do not identify which source is at fault.
- Resource-limit failures do not establish annotation errors.
- No label, database, training eligibility, comparator or resource limit was changed.
- The near-100-percent gold-execution target remains unmet.
- Gold-error VAL questions remain in the evaluation denominator.

## Most frequent SQL errors

| Saved SQLite error | Count |
|---|---:|
| no such table: Order Details | 72 |
| no such column: T2.CompanyName | 49 |
| no such table: EmployeeTerritories | 35 |
| no such table: Territories | 19 |
| no such column: CompanyName | 15 |
| no such column: T1.CompanyName | 12 |
| no such column: Salary | 11 |
| no such table: PersonPhone | 10 |
| no such column: Title | 9 |
| no such column: T1.UnitPrice | 6 |

Full case IDs, split/database breakdowns, prior relaxed probes and source hashes: [gold_failure_analysis_20261119.json](../results/gold_failure_analysis_20261119.json).

## Checksum-verified replay on 29 November 2026

The replay matched each failing question ID and original gold SQL to the TRAIN
or VAL record. Each database had to match its official TRAIN SHA-256 before
execution. The original limits were used for all 380 replays. All 352 original SQLite
errors were replayed and returned the same error messages.
340 cases lacked a local database snapshot for a fresh replay.

The largest failure group was BIRD's `retail_world`, with
329 SQLite errors. Its table and column inventory matches the archived BIRD
TRAIN metadata.
The database contains `OrderDetails` and uses `CustomerName`,
`ShipperName`, and `SupplierName` where many saved queries expect
`Order Details` or `CompanyName`. These errors establish a mismatch between
the released SQL and database snapshot. Any replacement SQL would require
annotation review. The compound SELECT errors reflect SQLite's
[documented ORDER BY placement rule](https://www.sqlite.org/lang_select.html#orderby).

The earlier relaxed-limit checks sampled 58
resource-limited cases. 36 ran successfully with the relaxed
limits. This recovery count applies to the sample chosen by database and
error status. Case `bird:05217` changed from `row_limit` to `timeout` under the original limits.
The original audit result
remains 15,651/16,371
(95.60%). The validation denominator stays fixed.

See the [replay receipt](../results/gold_recheck_20261129.json) for per-case results and limits.
The [snapshot restoration receipt](../results/gold_recheck_sources_20261129.json) records
the download sources and verified hashes. Reproduce the replay from the project
root with an existing TRAIN/VAL checkout and available SQLite snapshots.

```sh
uv run --no-sync python scripts/recheck_gold_failures.py \
  --data-root /path/to/train-checkout --output /tmp/gold_recheck.json
```

## Desktop replay on 5 December 2026

The original limits were applied to 402 cases on checksum-matched snapshots.
SQLite returned the same error message for 348 of the 352 original
`sql_error` cases. The other four timed out in this run. The 29 November
replay reproduced all 352 error messages. The latest desktop checkout lacked
the 20 BIRD databases needed to replay the other 318 saved failures.
The frozen audit score and benchmark denominator were preserved.
[Desktop replay summary](../results/phase03_verification_20261205.json)

## Paired resource-limit replay on 9 December 2026

The desktop replay covered 402 failures and reproduced the original SQLite
error message for all 352 SQL errors. Under the original limits, all 50
available resource-failure queries still hit a limit. The diagnostic limits
allowed 27 of those 50 to execute. The other 23 still reached a limit.
The 318 cases outside this replay require 20 additional BIRD TRAIN snapshots.

An independent Spider replay used four verified snapshots and source
annotations matched to the frozen TRAIN and VAL manifests. It reproduced all
three Spider SQL errors. Its six row-limit cases executed under the diagnostic
limits. These nine cases overlap the desktop replay.

After restoring two more BIRD TRAIN snapshots, the independent replay covered
five additional cases absent from the desktop run. All five reached the
original row limit and executed under the diagnostic limits. Across the
two runtimes, 407 distinct failures were replayed and 313 resource-limit cases
remain outside the new replays.

Even if all 368 original resource failures recovered and the 352 SQL errors
persisted, the result would be 16,019 of 16,371, or 97.85%. The frozen gold
execution result is 15,651 of 16,371 (95.60%). Correcting released SQL or its
database snapshots would change the benchmark and require annotation review.

```sh
uv run --no-sync python scripts/recheck_gold_failures.py \
  --data-root /path/to/train-checkout --output /tmp/gold_recheck_paired.json \
  --probe-resource-limits
```

[Paired replay and test receipt](../results/phase1_gold_diagnostic_closeout_20261209.json)

## Targeted BIRD replay on 10 December 2026

Three additional local snapshots matched the recorded official TRAIN
SHA-256 digests. The replay covered 24 saved resource failures across
`sales`, `movielens`, and `public_review_platform`. One query executed
under the original limits. Sixteen executed under the diagnostic limits,
including the query that already succeeded under the original limits.
The other eight still hit resource limits. The benchmark retains the
original executable count of **15,651 of 16,371**.

```bash
PYTHONPATH=src uv run --no-sync python scripts/recheck_gold_failures.py \
  --data-root /path/to/train-checkout --output /tmp/gold_replay_20261210.json \
  --database bird:sales --database bird:movielens \
  --database bird:public_review_platform --probe-resource-limits
```

[Targeted replay with per-query outcomes](../results/phase1_targeted_gold_replay_20261210.json)

## Complete resource replay on 12 December, verified by split on 13 December 2026

The Kaggle diagnostic covered all 368 original resource failures. Each
private outcome matched exactly one frozen query by ID, split, database
and original failure type. The last two columns cover the same cases
and must not be added together.

| Split | Frozen successes / total | SQL errors | Resource failures | Replay successes at original limits | Replay successes at diagnostic limits |
| --- | ---: | ---: | ---: | ---: | ---: |
| TRAIN | 13,371 / 14,067 | 352 | 344 | 39 | 232 |
| VAL | 2,280 / 2,304 | 0 | 24 | 1 | 11 |
| Total | 15,651 / 16,371 | 352 | 368 | 40 | 243 |

Relaxed limits allowed 203 additional queries to execute in this replay.
The remaining 125 hit a timeout (68), row limit (47), memory limit (9)
or result-size limit (1). The archived benchmark remains **95.60%**.
All 352 SQL errors occurred in TRAIN. Changing resource limits alone
cannot resolve those errors. No gold labels or database snapshots changed.

The following command checks the private outcomes against the saved
checksums and writes only aggregate counts to a new file.

```bash
uv run --no-sync python scripts/verify_gold_replay.py \
  --outcomes "$PRIVATE_REPLAY/outcomes.jsonl" --output /tmp/sqlrl-replay-by-split.json
```

[Full diagnostic receipt](../results/phase1_full_resource_replay_20261212.json) ·
[Verified counts by split](../results/phase1_resource_replay_by_split_20261213.json)
