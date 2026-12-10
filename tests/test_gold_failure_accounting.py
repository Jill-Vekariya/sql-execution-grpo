"""The diagnostic report must not hide, duplicate or relabel failed gold cases."""
import copy
import json
from pathlib import Path
import runpy

import pytest
from sqlrl.executor import Limits

ROOT = Path(__file__).resolve().parents[1]
summarize = runpy.run_path(str(ROOT / "scripts/summarize_gold_failures.py"))["summarize"]


@pytest.fixture
def saved_evidence():
    audit = json.loads((ROOT / "results/gold_audit/summary.json").read_text())
    queries = [json.loads(line) for line in (ROOT / "results/gold_audit/queries.jsonl").read_text().splitlines()]
    diagnostics = json.loads((ROOT / "results/gold_investigation.json").read_text())
    return audit, queries, diagnostics


def test_original_evidence_has_exhaustive_failure_accounting(saved_evidence):
    report = summarize(*saved_evidence)
    assert report["failures"] == 720
    assert sum(row["count"] for row in report["taxonomy"].values()) == 720
    assert report["all_failures_accounted_for"] is True
    assert report["sql_executed"] is False
    assert report["final_test_accessed"] is False


def test_missing_failure_is_rejected(saved_evidence):
    audit, queries, diagnostics = saved_evidence
    changed = copy.deepcopy(diagnostics)
    changed["cases"].pop()
    with pytest.raises(ValueError, match="every failure exactly once"):
        summarize(audit, queries, changed)


def test_relabelled_failure_is_rejected(saved_evidence):
    audit, queries, diagnostics = saved_evidence
    changed = copy.deepcopy(diagnostics)
    changed["cases"][0]["status"] = "ok"
    with pytest.raises(ValueError, match="differs from primary"):
        summarize(audit, queries, changed)


def test_resource_replay_retains_primary_status(db, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from recheck_gold_failures import replay_case

    case = {
        "id": "synthetic:0", "dataset": "synthetic", "db_id": "people", "split": "train",
        "status": "row_limit", "gold_sql": "SELECT name FROM people",
    }
    result = replay_case(case, db, Limits(max_rows=1), Limits(max_rows=10))
    assert result["status"] == "row_limit"
    assert result["resource_probe"] == {"status": "ok", "error": None, "rows": 3}


def test_resource_replay_skips_sql_errors(db, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from recheck_gold_failures import replay_case

    case = {
        "id": "synthetic:1", "dataset": "synthetic", "db_id": "people", "split": "train",
        "status": "sql_error", "gold_sql": "SELECT missing_column FROM people",
    }
    result = replay_case(case, db, Limits(), Limits(max_rows=100_000))
    assert result["status"] == "sql_error"
    assert "resource_probe" not in result
