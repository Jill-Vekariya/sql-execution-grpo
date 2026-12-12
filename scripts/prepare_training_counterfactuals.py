"""Build the audited duplicate-carrier alternate for the matched TRAIN trial."""

from contextlib import closing
import hashlib
import json
import sqlite3
from pathlib import Path

from audit_phase7_train_shortcuts import duplicate_carrier
from validate_phase4_counterfactuals import schema_digest
from validate_phase4_reward import fenced
from sqlrl.common import sha256, write_json
from sqlrl.reward.counterfactual import score_with_counterfactuals


EVIDENCE = Path("results/phase7_train_shortcuts_20261210.json")


def prepare(database_root, output):
    case = json.loads(EVIDENCE.read_bytes())["confirmed_duplicate_row_mismatch"]
    database = database_root / "spider/device/device.sqlite"
    if sha256(database) != case["source_snapshot_sha256"]:
        raise ValueError("The original duplicate-carrier snapshot changed")
    output.mkdir(parents=True, exist_ok=False)
    alternate = output / "device_duplicate_carrier.sqlite"
    duplicate_carrier(database, alternate)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        with closing(sqlite3.connect(alternate.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as target:
            if schema_digest(source) != schema_digest(target):
                raise ValueError("The alternate schema differs from the TRAIN snapshot")
    gold = case["gold_sql"]
    result = score_with_counterfactuals(
        database, gold, fenced(case["generated_sql"]), counterfactual_databases=(alternate,),
    )
    if (result.raw_execution, result.execution, result.flags) != (1.0, 0.0, ["counterfactual_mismatch"]):
        raise ValueError("The alternate no longer rejects the documented shortcut")
    manifest = output / "counterfactual_manifest.json"
    write_json(manifest, {
        "final_test_accessed": False, "source_evidence_sha256": sha256(EVIDENCE),
        "questions": {
            case["question_id"]: {
                "sql_sha256": hashlib.sha256(gold.encode("utf-8")).hexdigest(),
                "source_snapshot_sha256": sha256(database),
                "alternate": alternate.name, "alternate_sha256": sha256(alternate),
            },
        },
    })
    return manifest
