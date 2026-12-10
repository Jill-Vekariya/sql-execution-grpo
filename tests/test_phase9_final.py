"""Exercise the one-time intake and report without opening official dev."""
import io
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

import pytest

from sqlrl.common import sha256
from sqlrl.data import question_digest
from sqlrl.data.guard import load_records

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    from run_phase9_final import comparison_report, final_intake, read_jsonl, verify_adapters, verify_predictions
    from verify_saved_final import verify_saved
finally:
    sys.path.remove(str(SCRIPTS))


@pytest.fixture
def intake(tmp_path):
    database = tmp_path / "toy.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE cities (name TEXT)")
        connection.execute("INSERT INTO cities VALUES ('Surat')")
    archives = tmp_path / "archives"
    archives.mkdir()
    for dataset, db in (("spider", "s"), ("bird", "b")):
        attachment, folder, sql_key = (
            ("spider", "database", "query") if dataset == "spider" else ("dev_20240627", "dev_databases", "SQL")
        )
        annotations = [
            {"db_id": db, "question": f"{dataset} city name?", sql_key: "SELECT name FROM cities"},
            {"db_id": db, "question": "  OLD    question ", sql_key: "SELECT name FROM cities"},
        ]
        with zipfile.ZipFile(archives / f"{dataset}.zip", "w") as archive:
            archive.writestr(f"{attachment}/dev.json", json.dumps(annotations))
            if dataset == "bird":
                inner = io.BytesIO()
                with zipfile.ZipFile(inner, "w") as databases:
                    databases.write(database, f"{folder}/{db}/{db}.sqlite")
                archive.writestr(f"{attachment}/dev_databases.zip", inner.getvalue())
            else:
                archive.write(database, f"{attachment}/{folder}/{db}/{db}.sqlite")
    config = {"sources": {name: {"url": "fixture", "questions": 2, "databases": 1}
                          for name in ("spider", "bird")}}
    work = tmp_path / "work"
    work.mkdir()
    return config, work, tmp_path / "evidence", archives, database


def test_final_intake_removes_overlaps_and_preserves_upstream_ids(intake):
    config, work, output, archives, _ = intake
    rows = final_intake(config, work, output, archives, (set(), set(), {question_digest("old question")}))
    assert [row["id"] for row in rows] == ["spider:dev:00000", "bird:dev:00000"]
    assert all("CREATE TABLE cities" in row["schema"] for row in rows)
    assert all("question" not in row and "sql" not in row for row in read_jsonl(output / "final_manifest.jsonl"))
    receipt = json.loads((output / "intake.json").read_bytes())
    assert receipt["manifest_sha256"] == sha256(output / "final_manifest.jsonl")
    assert receipt["duplicates_removed"] == {"spider": 1, "bird": 1}
    with pytest.raises(PermissionError):
        load_records(output / "final_manifest.jsonl")


@pytest.mark.parametrize("overlap", ["database ID", "database hash"])
def test_final_intake_rejects_train_database_overlap(intake, overlap):
    config, work, output, archives, database = intake
    names = {("spider", "s")} if overlap == "database ID" else set()
    hashes = {sha256(database)} if overlap == "database hash" else set()
    with pytest.raises(ValueError, match="[Oo]verlap"):
        final_intake(config, work, output, archives, (names, hashes, set()))
    assert not (output / "final_manifest.jsonl").exists()


def test_adapter_preflight_checks_both_state_and_configuration(tmp_path):
    root = tmp_path / "sft"
    root.mkdir()
    weights, settings = root / "adapter_model.safetensors", root / "adapter_config.json"
    weights.write_bytes(b"fixture weights")
    settings.write_text("{}")
    files = {path.relative_to(tmp_path).as_posix(): sha256(path) for path in (weights, settings)}
    manifest = tmp_path / "phase3_output_manifest.json"
    manifest.write_text(json.dumps({"files": files}))
    spec = {"manifest": manifest.name, "manifest_sha256": sha256(manifest), "directory": "sft",
            "weights_sha256": sha256(weights), "config_sha256": sha256(settings)}
    config = {"systems": {"base": None, "sft": spec}}
    assert verify_adapters(config, tmp_path) == {"sft": root}
    settings.write_text('{"r": 4}')
    with pytest.raises(ValueError, match="adapter_config.json"):
        verify_adapters(config, tmp_path)


def test_verification_keeps_gold_failures_in_denominator(intake):
    config, work, output, archives, _ = intake
    rows = final_intake(config, work, output, archives, (set(), set(), {question_digest("old question")}))
    rows[1]["sql"] = "SELECT absent FROM cities"
    config.update(bootstrap={"seed": 42, "samples": 100}, executor={})
    systems = {
        "base": [{"id": r["id"], "answer": "SELECT 'Walsall'", "latency_s": 1} for r in rows],
        "grpo": [{"id": r["id"], "answer": "SELECT name FROM cities", "latency_s": 1} for r in rows],
    }
    for name in systems:
        folder = output / name
        folder.mkdir()
        (folder / "predictions.jsonl").write_text("\n".join(map(json.dumps, systems[name])))
    metrics, pairs = verify_predictions(config, rows, systems, output, {"base": 0.1, "grpo": 0.1})
    assert metrics["base"]["all"]["execution_accuracy"] == 0
    assert metrics["grpo"]["all"]["execution_accuracy"] == 0.5
    assert metrics["grpo"]["all"]["gold_errors"] == 1
    assert pairs["grpo_minus_base"]["all"]["ties"] == 1
    assert pairs["grpo_minus_base"]["gold_success_only"]["wins"] == 1
    assert pairs["grpo_minus_base"]["gold_success_only"]["distinguishable_at_95pct"]
    assert len(read_jsonl(output / "gold_status.jsonl")) == 2


def test_paired_results_reject_changed_question_order():
    with pytest.raises(ValueError, match="do not align"):
        comparison_report({"base": [{"id": "a"}], "sft": [{"id": "b"}]}, {})


def test_saved_final_replays_scores_and_rejects_altered_predictions(intake):
    config, work, output, archives, _ = intake
    rows = final_intake(config, work, output, archives, (set(), set(), {question_digest("old question")}))
    systems = {"base": "SELECT 'Walsall'", "sft": "SELECT name FROM cities", "grpo": "SELECT name FROM cities"}
    config.update(bootstrap={"seed": 42, "samples": 100}, executor={}, systems=systems)
    predictions = {name: [{"id": r["id"], "answer": sql, "latency_s": 1} for r in rows]
                   for name, sql in systems.items()}
    for name, guesses in predictions.items():
        folder = output / name
        folder.mkdir()
        (folder / "predictions.jsonl").write_text("\n".join(map(json.dumps, guesses)))
    metrics, comparisons = verify_predictions(config, rows, predictions, output, dict.fromkeys(systems, 0.1))
    (output / "summary.json").write_text(json.dumps({
        "phase": 9, "git_commit": "freeze", "manifest_sha256": sha256(output / "final_manifest.jsonl"),
        "metrics": metrics, "comparisons": comparisons,
    }))
    (output / "config.json").write_text(json.dumps({**config, "git_commit": "freeze"}))
    (output / "status.json").write_text(json.dumps({
        "status": "complete", "stage": "results_saved", "completed_systems": list(systems), "final_test_accessed": True,
    }))
    receipt = verify_saved(output, config, "freeze")
    assert receipt["comparisons"]["grpo_minus_base"]["all"]["wins"] == 2
    assert receipt["metrics"]["sft"]["correct"] == 2
    with (output / "base" / "predictions.jsonl").open("a") as prediction_file:
        prediction_file.write("\n")
    with pytest.raises(ValueError, match="score checksum differs for base"):
        verify_saved(output, config, "freeze")
