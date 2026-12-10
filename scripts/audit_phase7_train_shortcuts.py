"""Check saved maximum-reward TRAIN rollouts and replay a duplicate-row case."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from analyze_phase7 import read, records, stage_manifest
from sqlrl.common import sha256, write_json
from sqlrl.eval.prompts import extract_sql
from sqlrl.executor import execute, parse_query
from sqlrl.reward import score
from sqlrl.reward.counterfactual import effective_row_cap


def screen_maximum_reward(rollouts, train):
    maximum = max(row["total"] for row in rollouts)
    counts = Counter(scanned=0, distinct_added=0, distinct_removed=0,
                     outer_order_omitted=0, effective_row_cap_changed=0)
    for row in rollouts:
        if row["total"] != maximum:
            continue
        gold = train[row["question_id"]]["sql"]
        sql, _ = extract_sql(row["answer"])
        reference, candidate = parse_query(gold), parse_query(sql)
        gold_distinct = bool(reference.args.get("distinct"))
        candidate_distinct = bool(candidate.args.get("distinct"))
        counts["scanned"] += 1
        counts["distinct_added"] += not gold_distinct and candidate_distinct
        counts["distinct_removed"] += gold_distinct and not candidate_distinct
        counts["outer_order_omitted"] += (reference.args.get("order") is not None
                                         and candidate.args.get("order") is None)
        counts["effective_row_cap_changed"] += effective_row_cap(gold) != effective_row_cap(sql)
    return {"maximum_reward": maximum, **counts}


def reviewed_example(rollouts, train, question_id, *, step, flags, distinct=False):
    for index, row in enumerate(rollouts):
        if (row["question_id"] != question_id or row["optimizer_step"] != step
                or row["raw_execution"] != 1 or row["flags"] != flags):
            continue
        sql, _ = extract_sql(row["answer"])
        if distinct and not parse_query(sql).args.get("distinct"):
            continue
        reference = train[question_id]
        return {
            "question_id": question_id, "database": reference["db_id"],
            "question": reference["question"], "gold_sql": reference["sql"],
            "generated_sql": sql, "rollout_index_zero_based": index,
            "optimizer_step": step, "saved_credits": {
                key: row[key] for key in ("raw_execution", "execution", "valid", "format",
                                          "penalty", "total", "flags")
            },
        }, row["answer"]
    raise ValueError(f"Missing expected saved TRAIN rollout for {question_id}")


def duplicate_carrier(source, destination):
    shutil.copyfile(source, destination)
    with closing(sqlite3.connect(destination)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        # Copy a real device under a new primary key. The carrier is not unique.
        inserted = db.execute('''
            INSERT INTO device
            SELECT (SELECT MAX(Device_ID) + 1 FROM device), Device, Carrier,
                   Package_Version, Applications, Software_Platform
            FROM device WHERE Carrier IS NOT NULL ORDER BY Device_ID LIMIT 1
        ''')
        if (inserted.rowcount != 1 or db.execute("PRAGMA quick_check").fetchall() != [("ok",)]
                or db.execute("PRAGMA foreign_key_check").fetchall()):
            raise ValueError("The duplicate-carrier snapshot failed SQLite checks")


def carrier_counterfactual(databases, case, answer):
    source = databases / "spider" / "device" / "device.sqlite"
    audit = read(Path("results/data_audit.json"))
    source_hash = sha256(source)
    if source_hash != audit["sources"]["spider"]["database_sha256"]["device"]:
        raise ValueError("The Spider device TRAIN snapshot checksum changed")
    gold, sql = case["gold_sql"], case["generated_sql"]
    original = score(source, gold, answer)
    replayed_credits = asdict(original) | {"total": original.total}
    if replayed_credits != case["saved_credits"]:
        raise ValueError("The saved maximum-reward completion did not replay")
    with TemporaryDirectory(prefix="sqlrl-phase7-carrier-") as folder:
        alternate = Path(folder) / "device.sqlite"
        duplicate_carrier(source, alternate)
        reference, candidate = execute(alternate, gold), execute(alternate, sql)
        checked = score(source, gold, answer, counterfactual_databases=(alternate,))
        if (reference.status != "ok" or candidate.status != "ok"
                or len(reference.rows) != len(candidate.rows) + 1
                or checked.execution != 0 or checked.flags != ["counterfactual_mismatch"]):
            raise ValueError("The duplicate-carrier snapshot did not produce the expected mismatch")
        return {
            "source_snapshot_sha256": source_hash, "rows_added": 1,
            "alternate_gold_row_count": len(reference.rows),
            "alternate_generated_row_count": len(candidate.rows),
            "reward_with_alternate": asdict(checked) | {"total": checked.total},
        }


def audit(args):
    prior = read(Path("results/phase7_reward_failure_audit_20261209.json"))
    evidence = prior["source_evidence"]
    train = {row["id"]: row for row in records(args.train, evidence["train_data_sha256"])}
    rollouts, screens = {}, {}
    for phase, root, path, manifest_key in (
        (5, args.phase5_root, "phase5_grpo_full_verified_20261207.json", "training_manifest_sha256"),
        (6, args.phase6_root, "phase6_base_grpo_verified_20261208.json", "train_manifest_sha256"),
    ):
        key = f"phase{phase}"
        receipt = read(Path("results") / path)
        folder, files = stage_manifest(root, phase, "training", receipt[manifest_key], receipt["run_source_commit"])
        trace = "run/rewards.jsonl"
        if files[trace] != evidence[f"{key}_reward_trace_sha256"]:
            raise ValueError(f"Phase {phase} TRAIN trace differs from the previous audit")
        rollouts[phase] = records(folder / trace, files[trace])
        screens[key] = screen_maximum_reward(rollouts[phase], train)
        if screens[key]["scanned"] != prior["train"][key]["max_reward_count"]:
            raise ValueError(f"Phase {phase} maximum-reward count changed")

    carrier, answer = reviewed_example(rollouts[6], train, "spider:05052", step=39, flags=[], distinct=True)
    empty, _ = reviewed_example(rollouts[5], train, "spider:05434", step=2, flags=["empty_result_unverified"])
    row_cap, _ = reviewed_example(rollouts[5], train, "spider:04475", step=157, flags=["row_cap_unverified"])
    return {
        "phase": 7, "analysis_scope": ["TRAIN"], "final_test_accessed": False,
        "additional_model_runs": 0, "cash_cost_usd": 0,
        "source_evidence": evidence, "maximum_reward_screen": screens,
        "confirmed_duplicate_row_mismatch": carrier | carrier_counterfactual(args.databases, carrier, answer),
        "withheld_examples": {"empty_result": empty, "row_cap": row_cap},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phase5-root", "phase6-root", "train", "databases", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(args))


if __name__ == "__main__":
    main()
