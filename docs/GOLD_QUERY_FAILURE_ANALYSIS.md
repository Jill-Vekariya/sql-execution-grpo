# Saved gold-query failure analysis

All 720 failures from the saved 16,371-query TRAIN/VAL audit are accounted for exactly once.
This report classifies saved evidence. It runs no queries and opens no final-test content.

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
