"""Replay saved gold failures only against checksum-verified TRAIN databases."""
import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from sqlrl.common import sha256, write_json
from sqlrl.data.guard import load_records
from sqlrl.executor import Limits, execute
from summarize_gold_failures import classify, summarize


RESOURCE_FAILURES = {"memory_limit", "result_limit", "row_limit", "timeout"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot_columns(db_path):
    """Inspect table and column names on a previously verified snapshot."""
    uri = db_path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table' AND substr(name, 1, 7) != 'sqlite_'"
        )
        return {
            table: [column for (column,) in connection.execute(
                "SELECT name FROM pragma_table_info(?) ORDER BY cid", (table,)
            )]
            for (table,) in tables
        }


def replay_case(original, db_path, limits, diagnostic_limits=None):
    result = execute(db_path, original["gold_sql"], limits)
    record = {
        "id": original["id"],
        "database": f"{original['dataset']}:{original['db_id']}",
        "split": original["split"],
        "original_mechanism": classify(original),
        "original_status": original["status"],
        "status": result.status,
        "error": result.error,
        "same_error": result.error == original.get("error"),
        "rows": len(result.rows),
    }
    if diagnostic_limits is not None and original["status"] in RESOURCE_FAILURES:
        probe = execute(db_path, original["gold_sql"], diagnostic_limits)
        record["resource_probe"] = {"status": probe.status, "error": probe.error, "rows": len(probe.rows)}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Checkout with original TRAIN data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--database", action="append", metavar="DATASET:DB_ID",
                        help="Replay failures for one database. Repeat to select several.")
    parser.add_argument("--probe-resource-limits", action="store_true",
                        help="Replay original resource failures again using the saved diagnostic limits")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Use Linux or WSL to enforce subprocess limits")
    if args.output.exists():
        parser.error("Choose a new output file to preserve earlier evidence")

    paths = {
        "audit": Path("results/gold_audit/summary.json"),
        "queries": Path("results/gold_audit/queries.jsonl"),
        "diagnostics": Path("results/gold_investigation.json"),
        "data_audit": Path("results/data_audit.json"),
        "bird_source": Path("results/sources/bird.json"),
    }
    audit = read_json(paths["audit"])
    queries = [json.loads(line) for line in paths["queries"].read_text(encoding="utf-8").splitlines()]
    diagnostics = read_json(paths["diagnostics"])
    accounting = summarize(audit, queries, diagnostics)
    selected = set(args.database or ())
    available = {f"{case['dataset']}:{case['db_id']}" for case in diagnostics["cases"]}
    if selected - available:
        parser.error("Database has no saved failures: " + ", ".join(sorted(selected - available)))
    training_manifests = read_json(Path("data/manifests/checksums.json"))
    source_hashes = read_json(paths["data_audit"])["sources"]
    rows = {}
    for split in ("train", "val"):
        cohort = load_records(args.data_root / "data/processed" / f"{split}.jsonl", expected_split=split)
        if len(cohort) != training_manifests[split]["questions"]:
            raise ValueError(f"{split} cohort size differs from its manifest")
        for row in cohort:
            if row["id"] in rows:
                raise ValueError("Duplicate ID across TRAIN and VAL")
            rows[row["id"]] = row

    checks = {}
    ready = []
    skipped = Counter()
    for original in diagnostics["cases"]:
        key = f"{original['dataset']}:{original['db_id']}"
        if selected and key not in selected:
            continue
        row = rows[original["id"]]
        for field in ("dataset", "db_id", "split"):
            if row[field] != original[field]:
                raise ValueError(f"{field} differs for {row['id']}")
        if row["sql"] != original["gold_sql"]:
            raise ValueError(f"Gold SQL differs for {row['id']}")

        dataset, db_id = row["dataset"], row["db_id"]
        expected_path = Path("data/databases") / dataset / db_id / f"{db_id}.sqlite"
        if Path(row["db_path"]) != expected_path:
            raise ValueError(f"Unexpected database path for {row['id']}")
        db_path = args.data_root / expected_path
        if key not in checks:
            expected = source_hashes[dataset]["database_sha256"][db_id]
            observed = sha256(db_path) if db_path.is_file() else None
            status = "missing" if observed is None else "match" if observed == expected else "checksum_mismatch"
            checks[key] = {"expected_sha256": expected, "observed_sha256": observed, "status": status}
        state = checks[key]["status"]
        if state == "match":
            ready.append((original, db_path))
        else:
            skipped[state] += 1

    limits = Limits()
    diagnostic_limits = Limits(**diagnostics["diagnostic_limits"]) if args.probe_resource_limits else None

    def replay(item):
        original, db_path = item
        return replay_case(original, db_path, limits, diagnostic_limits)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        replayed = list(pool.map(replay, ready))
    by_dataset = Counter(row["database"].split(":")[0] for row in replayed)
    original_to_replayed = Counter(f"{row['original_status']} -> {row['status']}" for row in replayed)

    prior_probes = Counter(
        f"{row['status']} -> {row['relaxed_diagnostic']['status']}"
        for row in diagnostics["cases"] if "relaxed_diagnostic" in row
    )
    metadata_path = args.data_root / "data/raw/bird/tables.json"
    expected_metadata = next(
        entry["sha256"] for entry in read_json(paths["bird_source"])["opened_members"]
        if entry.get("train_metadata_only")
    )
    if sha256(metadata_path) != expected_metadata:
        raise ValueError("Official BIRD TRAIN metadata does not match the saved receipt")
    retail_schema = next(row for row in read_json(metadata_path) if row["db_id"] == "retail_world")
    retail_columns = {
        table: [column for table_index, column in retail_schema["column_names_original"] if table_index == index]
        for index, table in enumerate(retail_schema["table_names_original"])
    }
    retail_cases = [row for row in diagnostics["cases"] if row["dataset"] == "bird" and row["db_id"] == "retail_world"]
    catalog_columns = None
    if checks.get("bird:retail_world", {}).get("status") == "match":
        catalog_columns = snapshot_columns(args.data_root / "data/databases/bird/retail_world/retail_world.sqlite")
    report = {
        "scope": "Diagnostic replay of saved failures on available TRAIN SQLite snapshots",
        "python_version": sys.version.split()[0],
        "sqlite_version": sqlite3.sqlite_version,
        "workers": args.workers,
        "execution_limits": asdict(limits),
        "primary_audit": {key: accounting[key] for key in ("queries", "gold_executable", "gold_execution_rate", "failures")},
        "previous_diagnostic_limits": diagnostics["diagnostic_limits"],
        "previous_probe_transitions": dict(sorted(prior_probes.items())),
        "original_failures_by_split": {key: sum(value.values()) for key, value in accounting["by_split"].items()},
        "replayed": len(replayed),
        "replayed_by_dataset": dict(by_dataset),
        "skipped": dict(skipped),
        "replay_status_transitions": dict(sorted(original_to_replayed.items())),
        "replay_cases": replayed,
        "database_hash_checks": checks,
        "retail_world": {
            "case_count": len(retail_cases),
            "errors": dict(Counter(row["error"] for row in retail_cases)),
            "verified_train_metadata_sha256": expected_metadata,
            "metadata_columns": retail_columns,
            "snapshot_columns": catalog_columns,
            "metadata_matches_snapshot": retail_columns == catalog_columns if catalog_columns is not None else None,
        },
        "sources": {key: {"path": str(path), "sha256": sha256(path)} for key, path in paths.items()},
        "final_test_accessed": False,
    }
    if selected:
        report["selected_databases"] = sorted(selected)
    if diagnostic_limits is not None:
        probes = [row for row in replayed if "resource_probe" in row]
        report["resource_probes"] = {
            "limits": asdict(diagnostic_limits),
            "original_resource_failures": sum(row["status"] in RESOURCE_FAILURES for row in diagnostics["cases"]),
            "replayed": len(probes),
            "paired_status_transitions": dict(sorted(Counter(
                f"{row['status']} -> {row['resource_probe']['status']}" for row in probes
            ).items())),
        }
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("primary_audit", "replayed_by_dataset", "skipped", "replay_status_transitions")}))


if __name__ == "__main__":
    main()
