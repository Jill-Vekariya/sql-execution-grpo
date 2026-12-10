# Phase 4 SQL execution reward

The robust reward is frozen for the Phase 5 smoke run. It gives 1.00 for
a verified execution match. A successfully executed query earns 0.02.
A correctly fenced, successfully executed answer earns another 0.01.
Incorrect formatting incurs 0.01. A timeout or an answer above the size
limit incurs 0.05. The existing SQLite comparison rules and resource limits
apply to both original and alternate snapshots.

Every score retains raw execution, adjusted execution, validity, formatting,
penalty, total and the flags explaining withheld credit. The primary execution
term is the dominant signal. Execution-only and shaped scores remain available
for the planned reward ablations.

[Frozen reward configuration](../configs/phase4_reward.json) · [Validation receipt](../results/phase4_reward_validation_20261207.json) · [Reward hardening receipt](../results/phase4_reward_hardening_20261207.json)

## Defensive fixture results

| Case | Raw execution | Robust execution | Robust total |
| --- | ---: | ---: | ---: |
| Exact empty reference | 1.00 | 1.00 | 1.03 |
| Different query returning the same empty result | 1.00 | 0.00 | 0.03 |
| Literal answer without a table | 1.00 | 0.00 | 0.03 |
| Literal projection with a table | 1.00 | 0.00 | 0.03 |
| Computed constant projection with a table | 1.00 | 0.00 | 0.03 |
| Constant-only CTE | 1.00 | 0.00 | 0.03 |
| Constant answer with an unused table CTE | 1.00 | 0.00 | 0.03 |
| Equivalent aggregate using `COUNT(1)` | 1.00 | 1.00 | 1.03 |
| Matching row cap without a cardinality witness | 1.00 | 0.00 | 0.03 |
| Row cap contradicted by an alternate snapshot | 1.00 | 0.00 | 0.03 |
| Reference row cap removed without a cardinality witness | 1.00 | 0.00 | 0.03 |
| Duplicate rows removed | 0.00 | 0.00 | 0.03 |
| Column order changed | 0.00 | 0.00 | 0.03 |
| Required row order changed | 0.00 | 0.00 | 0.03 |
| NULL replaced by zero | 0.00 | 0.00 | 0.03 |
| Large numeric near miss | 0.00 | 0.00 | 0.03 |
| Rejected DDL | 0.00 | 0.00 | 0.00 |
| Rejected DML | 0.00 | 0.00 | 0.00 |
| Overlong answer | 0.00 | 0.00 | -0.05 |
| Simulated executor timeout | 0.00 | 0.00 | -0.05 |

An exact reference answer can receive execution credit for a legitimate
empty result. A different query returning an empty result requires an
alternate where both queries agree on a nonempty result. Adding, removing
or changing an outer LIMIT or OFFSET requires agreement on an alternate where the
gold row count differs. Any alternate execution or comparison failure
withholds adjusted execution credit.

The SQLite authorizer records whether the query reads a table, including
row-count reads. This distinguishes active table reads from names in an
unused CTE. A top-level SELECT that projects only constants also loses
execution credit when the reference reads a table. Aggregates and windows
can depend on input rows even with a literal argument. Result agreement
on tested snapshots cannot prove general SQL equivalence. Alternate snapshots
require independent evidence that they preserve the intended question and
schema. The TRAIN sample used the original published TRAIN snapshots. The
fixture suite used synthetic alternates.

## Frozen TRAIN coverage

The initial run passed 131 verifier tests and 25 fixtures. The
hardening check passed 136 verifier tests and 30 fixtures.
The seed-42 sample covered 192 reference queries across 24 checksum-verified
TRAIN databases. The preliminary reward credited 187 references.
The frozen reward credited 192, including 5 previously
withheld empty answers. The run recorded 0 gold failures.
The hardened reward also credited all 192 on a replay of the same questions
and checksum-verified database files.
Coverage describes the sampled references. It does not estimate recognition
of all semantically valid generated SQL.

Phase 4 ran on CPU at USD 0 cash cost. GRPO training and per-step component
logging belong to Phase 5. The final test set remains sealed.

[Validation receipt](../results/phase4_reward_validation_20261207.json) · [Reward hardening receipt](../results/phase4_reward_hardening_20261207.json)

## Alternate snapshots from real TRAIN data

The 9 December 2026 audit used four checksum-verified TRAIN databases,
two from Spider and two from BIRD. For each audit table, SQLite created
three temporary copies that retained zero, two, or six original rows in
ascending rowid order. Every copy passed SQLite's `quick_check` and
`foreign_key_check` and retained the released schema. The full published
TRAIN snapshot provided a separate result for each purpose-built query pair.

The frozen reward agreed with the expected decision in **28 of 36**
checks. Its eight incorrect decisions involved adding or removing a
finite row cap where the smaller alternate also fit under that cap.
The full source tables exposed different results in all eight cases.
The stricter counterfactual scorer agreed in **36 of 36** checks.
It withheld the execution point in those eight cases while preserving the
valid SQL and format bonuses.

The new `score_with_counterfactuals` entry point reuses the original
scorer and requires matching effective outer row caps. It recognizes
SQLite's no-op negative literal LIMIT and nonpositive literal OFFSET
forms. The finite-snapshot checks cover the designed query pairs. The
archived GRPO trials keep their original reward source and scores.
[SQLite LIMIT semantics](https://sqlite.org/lang_select.html#the_limit_clause)

[Audit cases, hashes, and paired scores](../results/phase4_train_counterfactuals_20261209.json)

The Phase 7 analysis found a saved rollout that received 1.03 after adding
`DISTINCT`. Its original snapshot had one row per carrier. An alternate
snapshot with a valid repeated carrier exposed the mismatch. Regression
tests use this pattern to verify that the counterfactual scorer withholds
the execution point for both an added and a removed `DISTINCT`. Each
case earns 0.03 from the validity and format terms.

[Saved TRAIN example](../results/phase7_train_shortcuts_20261210.json)

## Reproduce

```bash
uv sync --frozen --extra test
uv run --no-sync pytest
PYTHONPATH=src uv run --no-sync python scripts/validate_phase4_reward.py
```

Add `--train-data PATH --database-root PATH` to replay the seed-42 TRAIN
sample against the frozen `train_eligible.jsonl` and TRAIN SQLite snapshots.

```bash
PYTHONPATH=src uv run --no-sync python scripts/validate_phase4_counterfactuals.py \
  --database-root /path/to/train/databases --output /tmp/phase4_train_counterfactuals.json
```
