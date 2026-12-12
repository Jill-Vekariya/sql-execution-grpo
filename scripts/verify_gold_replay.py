"""Reconcile the private Kaggle resource replay with the frozen TRAIN/VAL audit.

Use only recorded statuses. No SQL is run, and the output contains no question IDs.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from sqlrl.common import sha256, write_json


REPLAY = Path("results/phase1_full_resource_replay_20261212.json")
AUDIT = Path("results/gold_audit/queries.jsonl")
RESOURCE = {"timeout", "memory_limit", "row_limit", "result_limit"}


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def summarize(audit, outcomes):
    # Each replayed row must correspond to exactly one original resource failure.
    original = {r["id"]: r for r in audit}
    if len(original) != len(audit) or any(
        r["split"] not in {"train", "val"} or r["status"] not in RESOURCE | {"ok", "sql_error"}
        for r in audit
    ):
        raise ValueError("Unexpected TRAIN/VAL audit")
    expected = {key for key, row in original.items() if row["status"] in RESOURCE}
    if len(outcomes) != len(expected) or {r["id"] for r in outcomes} != expected:
        raise ValueError("Expected one outcome per resource failure")

    transitions = Counter()
    for row in outcomes:
        source = original[row["id"]]
        if (row["split"] != source["split"] or row["original_status"] != source["status"]
                or row["database"] != source["dataset"] + ":" + source["db_id"]):
            raise ValueError("Replay differs from the original case")
        transitions[row["status"] + " -> " + row["diagnostic_status"]] += 1

    splits = {}
    for split in ("train", "val"):
        frozen = Counter(r["status"] for r in audit if r["split"] == split)
        subset = [r for r in outcomes if r["split"] == split]
        splits[split] = {
            "questions": sum(frozen.values()), "frozen_ok": frozen["ok"],
            "frozen_sql_errors": frozen["sql_error"], "resource_cases": len(subset),
            "original_limits_ok": sum(r["status"] == "ok" for r in subset),
            "diagnostic_limits_ok": sum(r["diagnostic_status"] == "ok" for r in subset),
            "remaining": dict(sorted(Counter(r["diagnostic_status"] for r in subset
                                              if r["diagnostic_status"] != "ok").items())),
        }
    return splits, transitions


def verify(outcomes):
    receipt = json.loads(REPLAY.read_bytes())
    saved = json.loads(Path("results/phase1_gold_diagnostic_closeout_20261209.json").read_bytes())
    if sha256(AUDIT) != saved["desktop_replay"]["sources"]["queries"]["sha256"]:
        raise ValueError("Changed gold audit")
    if (receipt["status"] != "complete" or receipt["final_test_accessed"] is not False
            or receipt["official_labels_modified"] is not False
            or sha256(outcomes) != receipt["outcomes_sha256"]):
        raise ValueError("Unexpected private resource replay")
    for name in ("train", "val"):
        if sha256(f"data/manifests/{name}.jsonl") != receipt["cohort_sha256"][name]:
            raise ValueError(f"Changed {name} manifest")
    audit = rows(AUDIT)
    splits, transitions = summarize(audit, rows(outcomes))
    frozen = receipt["frozen_audit"]
    if (len(audit) != frozen["total"] or sum(s["frozen_ok"] for s in splits.values()) != frozen["executed"]
            or sum(s["frozen_sql_errors"] for s in splits.values()) != frozen["original_sql_errors"]
            or transitions != receipt["status_transitions"] or sum(transitions.values()) != receipt["replayed"]
            or any(sum(s[k] for s in splits.values()) != receipt[k]
                   for k in ("original_limits_ok", "diagnostic_limits_ok"))):
        raise ValueError("Replay totals differ from the published receipt")
    return {
        "status": "verified_by_split", "kaggle_version": receipt["kaggle_version"],
        "by_split": splits, "private_outcomes_sha256": receipt["outcomes_sha256"],
        "source_sha256": {p.as_posix(): sha256(p) for p in (AUDIT, REPLAY)},
        "sql_executed": False, "final_test_accessed": False, "benchmark_score_changed": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh path to preserve the previous receipt")
    write_json(args.output, verify(args.outcomes))
