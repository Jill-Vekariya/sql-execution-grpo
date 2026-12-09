"""Audit alternate snapshots derived from checksum-matched TRAIN databases."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import platform
import sqlite3
from tempfile import TemporaryDirectory

import sqlglot

from sqlrl.common import sha256
from sqlrl.data.prepare import quote
from sqlrl.executor import Limits
from sqlrl.reward import score
from sqlrl.reward.counterfactual import score_with_counterfactuals
from validate_phase4_reward import components, fenced


def schema_digest(connection):
    objects = connection.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
    ).fetchall()
    return hashlib.sha256(json.dumps(objects).encode()).hexdigest()


def verify_source_table(connection, table, column, large_subset_rows):
    kind = connection.execute(
        "SELECT type, wr FROM pragma_table_list WHERE schema = 'main' AND name = ?", (table,)
    ).fetchone()
    columns = {name for name, in connection.execute("SELECT name FROM pragma_table_xinfo(?)", (table,))}
    if kind != ("table", 0) or column not in columns or "_rowid_" in {name.lower() for name in columns}:
        raise ValueError(f"{table}.{column} requires an ordinary table with a usable SQLite rowid")
    if connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'trigger' AND tbl_name = ? COLLATE NOCASE", (table,)
    ).fetchone():
        raise ValueError(f"{table} has triggers")
    for (other,) in connection.execute("SELECT name FROM sqlite_schema WHERE type = 'table'"):
        if connection.execute(
            'SELECT 1 FROM pragma_foreign_key_list(?) WHERE "table" = ? COLLATE NOCASE', (other, table)
        ).fetchone():
            raise ValueError(f"{table} is referenced by a foreign key")
    if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("Source database has foreign-key violations")
    count = connection.execute(f"SELECT COUNT(*) FROM {quote(table)}").fetchone()[0]
    if not large_subset_rows < count <= Limits().max_rows:
        raise ValueError(f"Expected {table} to have more than {large_subset_rows} rows within the row limit")
    return count


def make_subset(source, destination, table, keep, original_schema):
    with closing(sqlite3.connect(destination)) as clone:
        source.backup(clone)
        clone.execute("PRAGMA foreign_keys = ON")
        table = quote(table)
        clone.execute(
            f"DELETE FROM {table} WHERE _rowid_ NOT IN "
            f"(SELECT _rowid_ FROM {table} ORDER BY _rowid_ LIMIT ?)", (keep,)
        )
        clone.commit()
        row_count = clone.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if row_count != keep or schema_digest(clone) != original_schema:
            raise ValueError("Alternate snapshot differs in schema or retains the wrong number of rows")
        if clone.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Alternate snapshot failed SQLite quick_check")
        if clone.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("Alternate snapshot has foreign-key violations")
    return {"rows_in_target_table": row_count, "sha256": sha256(destination)}


def run_cases(paths, spec, large_count):
    table, column = quote(spec["table"]), quote(spec["column"])
    select_column = f"SELECT {column} FROM {table}"
    ordered = select_column + " ORDER BY _rowid_"
    finite = ordered + f" LIMIT {large_count}"
    count = f"SELECT COUNT(*) FROM {table}"
    # Each case collides on its starting snapshot. Check its expected answer on
    # the full TRAIN snapshot independently of the hardened reward decision.
    cases = [
        ("exact_reference", "large", ("small", "source"), ordered, ordered, 1),
        ("equivalent_aggregate", "large", ("empty", "source"), count, f"SELECT COUNT(1) FROM {table}", 1),
        ("equivalent_empty_with_witness", "empty", ("source",), select_column, select_column + " WHERE 1 = 1", 1),
        ("empty_agreement_only", "empty", ("source",), select_column, select_column + " WHERE 0", 0),
        ("finite_limit_with_larger_witness", "large", ("source",), ordered, finite, 0),
        ("finite_limit_with_smaller_witness", "large", ("small",), ordered, finite, 0),
        ("removed_limit_with_smaller_witness", "large", ("small",), finite, ordered, 0),
        ("unlimited_with_witness", "large", ("source",), ordered, ordered + " LIMIT -1", 1),
        ("same_limit_with_zero_offset", "small", ("source",), finite, finite + " OFFSET 0", 1),
    ]
    results = []
    for name, primary, alternates, reference, answer, expected in cases:
        completion = fenced(answer)
        alternate_paths = tuple(paths[key] for key in alternates)
        full = score(paths["source"], reference, completion, robust=False)
        frozen = score(paths[primary], reference, completion, counterfactual_databases=alternate_paths)
        checked = score_with_counterfactuals(
            paths[primary], reference, completion, counterfactual_databases=alternate_paths,
        )
        if full.raw_execution != expected or frozen.raw_execution != 1 or checked.raw_execution != 1:
            raise ValueError(f"Invalid test conditions for {spec['db_id']}/{name}")
        results.append({
            "case": name, "primary_snapshot": primary, "alternate_snapshots": list(alternates),
            "gold_sql": reference, "candidate_sql": answer,
            "source_execution_match": full.raw_execution, "expected_execution_credit": expected,
            "frozen": components(frozen), "checked": components(checked),
        })
    return results


def check_snapshot(spec, settings, database_root, source_hashes, train_databases, work):
    dataset, db_id, table, column = (spec[key] for key in ("dataset", "db_id", "table", "column"))
    key = f"{dataset}:{db_id}"
    if key not in train_databases:
        raise ValueError(f"{key} is outside the project TRAIN split")
    original = database_root / dataset / db_id / (db_id + ".sqlite")
    expected_sha = source_hashes[dataset]["database_sha256"][db_id]
    if sha256(original) != expected_sha or original.with_suffix(".sqlite-wal").exists():
        raise ValueError(f"{key} differs from the checkpointed TRAIN snapshot")
    work.mkdir(parents=True)
    paths = {"source": original}
    large_count, small_count = settings["large_subset_rows"], settings["small_subset_rows"]
    with closing(sqlite3.connect(original.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        original_schema = schema_digest(source)
        snapshots = {"source": {
            "rows_in_target_table": verify_source_table(source, table, column, large_count),
            "sha256": expected_sha,
        }}
        for label, keep in (("empty", 0), ("small", small_count), ("large", large_count)):
            paths[label] = work / (label + ".sqlite")
            snapshots[label] = make_subset(source, paths[label], table, keep, original_schema)
    results = run_cases(paths, spec, large_count)
    if sha256(original) != expected_sha:
        raise ValueError(f"{key} changed during the audit")
    return {**spec, "sqlite_schema_sha256": original_schema, "snapshots": snapshots, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase4_counterfactual_checks.json"))
    parser.add_argument("--database-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to preserve earlier evidence")
    settings = json.loads(args.config.read_bytes())
    if not 0 < settings["small_subset_rows"] < settings["large_subset_rows"]:
        parser.error("Expected two positive subset sizes in ascending order")
    membership = json.loads(Path("data/manifests/checksums.json").read_bytes())["train"]
    train_path = Path(membership["path"])
    if sha256(train_path) != membership["sha256"]:
        raise ValueError("TRAIN manifest checksum differs")
    train_databases = {f"{row['dataset']}:{row['db_id']}" for row in
                       (json.loads(line) for line in train_path.read_bytes().splitlines())}
    audit_path = Path("results/data_audit.json")
    source_hashes = json.loads(audit_path.read_bytes())["sources"]
    with TemporaryDirectory(prefix="sqlrl-train-counterfactuals-") as directory:
        snapshots = [
            check_snapshot(spec, settings, args.database_root, source_hashes, train_databases,
                           Path(directory) / spec["dataset"] / spec["db_id"])
            for spec in settings["snapshots"]
        ]
    cases = [case for snapshot in snapshots for case in snapshot["cases"]]
    mismatches = {
        version: dict(Counter(case["case"] for case in cases
                              if case[version]["execution"] != case["expected_execution_credit"]))
        for version in ("frozen", "checked")
    }
    report = {
        "phase": 4, "scope": "paired reward audit on TRAIN-derived alternate SQLite snapshots",
        "config": settings, "config_sha256": sha256(args.config),
        "train_manifest_sha256": membership["sha256"], "data_audit_sha256": sha256(audit_path),
        "script_sha256": sha256(__file__), "frozen_reward_sha256": sha256("src/sqlrl/reward/__init__.py"),
        "checked_reward_sha256": sha256("src/sqlrl/reward/counterfactual.py"),
        "environment": {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                        "sqlglot": sqlglot.__version__},
        "databases": len(snapshots), "alternate_databases": 3 * len(snapshots),
        "checks": len(cases), "expected_execution_credit": sum(case["expected_execution_credit"] for case in cases),
        "decision_mismatches": mismatches, "checks_passed": not mismatches["checked"],
        "snapshots": snapshots, "cash_cost_usd": 0, "gpu_used": False, "final_test_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("databases", "alternate_databases", "checks", "decision_mismatches", "checks_passed")}))
    if not report["checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
