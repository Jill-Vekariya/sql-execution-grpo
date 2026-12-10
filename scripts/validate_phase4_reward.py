"""Verify frozen reward profiles with fixtures and checksum-matched TRAIN examples."""
import argparse
from dataclasses import asdict
import json
import platform
import random
import sqlite3
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import sqlglot

from sqlrl.common import sha256
from sqlrl.data.guard import load_records
from sqlrl.executor import Limits, QueryResult, execute
from sqlrl.reward import FORMAT_BONUS, LIMIT_PENALTY, VALID_BONUS, score


def fenced(sql):
    return "```sql\n" + sql + "\n```"


def make_fixture(path, ids):
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE people (id INTEGER)")
        connection.executemany("INSERT INTO people VALUES (?)", [(number,) for number in ids])


def components(reward):
    return {**asdict(reward), "total": round(reward.total, 4)}


def fixture_checks(directory):
    original = directory / "original.sqlite"
    alternate = directory / "alternate.sqlite"
    duplicate_rows = directory / "duplicates.sqlite"
    unchanged_count = directory / "unchanged_count.sqlite"
    make_fixture(original, [1, 2, 3])
    make_fixture(alternate, [1, 2, 3, 100])
    make_fixture(duplicate_rows, [1, 1, 2, 3])
    make_fixture(unchanged_count, [1, 2, 3])
    all_ids = "SELECT id FROM people"
    high_ids = all_ids + " WHERE id > 99"
    count = "SELECT COUNT(*) FROM people"
    timeout_query = all_ids + " /* simulated timeout */"
    # Expected columns are raw execution, shaped total, and robust total.
    cases = [
        ("correct", original, all_ids, fenced(all_ids), [alternate], (1, 1.03, 1.03)),
        ("correct_unfenced", original, all_ids, all_ids, [], (1, 1.01, 1.01)),
        ("correct_literal_reference", original, "SELECT 1 FROM people", fenced("SELECT 1 FROM people"),
         [], (1, 1.03, 1.03)),
        ("incorrect", original, all_ids, fenced(all_ids + " WHERE id = 2"), [], (0, 0.03, 0.03)),
        ("invalid_column", original, all_ids, fenced("SELECT height FROM people"), [], (0, 0, 0)),
        ("no_sql", original, all_ids, "No answer", [], (0, -0.01, -0.01)),
        ("timeout", original, all_ids, fenced(timeout_query), [], (0, -0.05, -0.05)),
        ("oversized_output", original, all_ids, fenced(all_ids + " " * 25000), [], (0, -0.05, -0.05)),
        ("exact_empty_reference", original, high_ids, fenced(high_ids), [], (1, 1.03, 1.03)),
        ("different_empty_query", original, high_ids, fenced(all_ids + " WHERE id < 0"), [], (1, 1.03, 0.03)),
        ("equivalent_empty_with_witness", original, high_ids, fenced(all_ids + " WHERE 99 < id"),
         [alternate], (1, 1.03, 1.03)),
        ("literal_without_table", original, count, fenced("SELECT 3"), [], (1, 1.03, 0.03)),
        ("literal_with_table", original, count, fenced("SELECT 3 FROM people WHERE id = 1"), [], (1, 1.03, 0.03)),
        ("computed_constant", original, count,
         fenced("SELECT CAST(3 + 0 AS INTEGER) FROM people WHERE id = 1"), [], (1, 1.03, 0.03)),
        ("constant_only_cte", original, count,
         fenced("WITH sample(n) AS (SELECT 3) SELECT n FROM sample"), [], (1, 1.03, 0.03)),
        ("unused_table_cte", original, count,
         fenced("WITH unused AS (SELECT id FROM people) SELECT 3"), [], (1, 1.03, 0.03)),
        ("aggregate_with_literal_argument", original, count,
         fenced("SELECT COUNT(1) FROM people"), [], (1, 1.03, 1.03)),
        ("row_cap_without_witness", original, all_ids, fenced(all_ids + " LIMIT 3"), [], (1, 1.03, 0.03)),
        ("row_cap_with_same_size", original, all_ids, fenced(all_ids + " LIMIT 3"),
         [unchanged_count], (1, 1.03, 0.03)),
        ("row_cap_with_witness", original, all_ids, fenced(all_ids + " LIMIT 3"),
         [alternate], (1, 1.03, 0.03)),
        ("row_cap_confirmed", original, all_ids, fenced(all_ids + " LIMIT 100"),
         [alternate], (1, 1.03, 1.03)),
        ("row_cap_removed", original, all_ids + " ORDER BY id LIMIT 3",
         fenced(all_ids + " ORDER BY id"), [], (1, 1.03, 0.03)),
        ("agreement_only_on_original", original, all_ids, fenced(all_ids + " WHERE id < 10"),
         [alternate], (1, 1.03, 0.03)),
        ("duplicate_rows_lost", duplicate_rows, all_ids, fenced("SELECT DISTINCT id FROM people"),
         [], (0, 0.03, 0.03)),
        ("column_order_changed", original, "SELECT id, id + 100 FROM people",
         fenced("SELECT id + 100, id FROM people"), [], (0, 0.03, 0.03)),
        ("required_row_order_changed", original, all_ids + " ORDER BY id ASC",
         fenced(all_ids + " ORDER BY id DESC"), [], (0, 0.03, 0.03)),
        ("null_replaced", original, "SELECT NULL", fenced("SELECT 0"), [], (0, 0.03, 0.03)),
        ("large_integer_near_miss", original, "SELECT 1000000", fenced("SELECT 1000001.0"), [], (0, 0.03, 0.03)),
        ("ddl_rejected", original, all_ids, fenced("DROP TABLE people"), [], (0, 0, 0)),
        ("dml_rejected", original, all_ids, fenced("DELETE FROM people"), [], (0, 0, 0)),
    ]

    def fixture_execute(db, sql, limits):
        if sql == timeout_query:
            return QueryResult("timeout")
        return execute(db, sql, limits)

    results = []
    with patch("sqlrl.reward.execute", side_effect=fixture_execute):
        for name, db, gold, answer, alternates, expected in cases:
            shaped = score(db, gold, answer, robust=False)
            robust = score(db, gold, answer, counterfactual_databases=alternates)
            observed = (shaped.raw_execution, round(shaped.total, 4), round(robust.total, 4))
            if observed != expected:
                raise AssertionError(f"{name}: expected {expected}, received {observed}")
            results.append({"case": name, "execution_only": observed[0],
                            "shaped": components(shaped), "robust": components(robust)})
    return results


def train_smoke(train_data, database_root, settings):
    training = json.loads(Path("configs/free_batch8_v2/sft_t4_resume.json").read_bytes())
    expected = training["frozen_data_sha256"]["train_data"]
    if sha256(train_data) != expected:
        raise ValueError("TRAIN bytes differ from the frozen cohort")
    audit = json.loads(Path("results/data_audit.json").read_bytes())["sources"]
    rows = load_records(train_data, expected_split="train")
    seed = settings["seed"]
    rng = random.Random(seed)
    results = []
    counts = {}
    for dataset in ("bird", "spider"):
        rows_by_database = {}
        for row in rows:
            if row["dataset"] == dataset:
                rows_by_database.setdefault(row["db_id"], []).append(row)
        available = {}
        for db_id, db_rows in rows_by_database.items():
            db = database_root / dataset / db_id / f"{db_id}.sqlite"
            if db_id in audit[dataset]["database_sha256"] and db.is_file():
                available[db_id] = (db, db_rows)
        if not available:
            raise ValueError(f"No local TRAIN snapshots for {dataset}")
        db_ids = sorted(available)
        rng.shuffle(db_ids)
        counts[dataset] = len(db_ids)
        for db_id in db_ids[:settings["max_train_databases_per_dataset"]]:
            db, db_rows = available[db_id]
            digest = sha256(db)
            if digest != audit[dataset]["database_sha256"][db_id]:
                raise ValueError(f"Snapshot hash differs for {dataset}/{db_id}")
            row_rng = random.Random(f"{seed}:{dataset}:{db_id}")
            extra = min(settings["train_queries_per_database"], len(db_rows)) - 1
            for row in [db_rows[0], *row_rng.sample(db_rows[1:], extra)]:
                gold = row["sql"]
                result = {"id": row["id"], "dataset": dataset, "db_id": db_id, "database_sha256": digest}
                try:
                    reward = score(db, gold, fenced(gold))
                except ValueError as error:
                    if not str(error).startswith("Gold query failed: "):
                        raise
                    result["gold_error"] = str(error)
                else:
                    result.update(components(reward))
                results.append(result)

    scored = [case for case in results if "gold_error" not in case]
    means = {key: fmean(case[key] for case in scored) for key in
             ("execution", "raw_execution", "valid", "format", "penalty", "total")} if scored else None
    return {
        "train_data_sha256": expected, "available_databases": counts,
        "sample_method": "Seeded database and question sample, including the first eligible row per database",
        "counts": {
            "questions": len(results),
            "databases": len({(v["dataset"], v["db_id"]) for v in results}),
            "gold_errors": sum("gold_error" in v for v in results),
            "raw_execution_credit": sum(v.get("raw_execution", 0) == 1 for v in results),
            "robust_execution_credit": sum(v.get("execution", 0) == 1 for v in results),
        },
        "mean_components_on_scored_references": means,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--database-root", type=Path)
    args = parser.parse_args()
    if (args.train_data is None) != (args.database_root is None):
        parser.error("--train-data and --database-root must be used together")
    config_path = Path("configs/phase4_reward.json")
    settings = json.loads(config_path.read_bytes())
    expected = (1.0, VALID_BONUS, FORMAT_BONUS, -FORMAT_BONUS, LIMIT_PENALTY)
    names = ("execution_weight", "valid_bonus", "format_bonus", "invalid_format_penalty", "timeout_or_length_penalty")
    if tuple(settings[name] for name in names) != expected:
        raise ValueError("Recorded Phase 4 weights differ from the reward implementation")
    with TemporaryDirectory() as directory:
        report = {
            "configuration": settings, "configuration_sha256": sha256(config_path),
            "reward_source_sha256": sha256("src/sqlrl/reward/__init__.py"),
            "executor_source_sha256": {
                part: sha256(f"src/sqlrl/executor/{part}.py") for part in ("runner", "worker", "compare")
            },
            "validation_script_sha256": sha256(__file__), "executor_limits": asdict(Limits()),
            "environment": {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                            "sqlglot": sqlglot.__version__},
            "fixtures": fixture_checks(Path(directory)),
            "gpu_used": False, "cash_cost_usd": 0, "final_test_accessed": False,
        }
    if args.train_data is not None:
        report["train_smoke"] = train_smoke(args.train_data, args.database_root, settings)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
