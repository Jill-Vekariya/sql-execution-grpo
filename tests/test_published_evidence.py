"""Check public aggregates on CPU without fetching data or calling a model."""
import hashlib
import json
from pathlib import Path
import runpy

import pytest

from sqlrl.common import sha256
from sqlrl.eval import free_gemini


ROOT = Path(__file__).resolve().parents[1]
report = runpy.run_path(str(ROOT / "scripts/build_report.py"))
replay = runpy.run_path(str(ROOT / "scripts/verify_gold_replay.py"))


def read(path):
    return json.loads((ROOT / path).read_bytes())


def test_readme_reproduces_from_saved_results(monkeypatch):
    monkeypatch.chdir(ROOT)
    assert report["render"]() == Path("README.md").read_text(encoding="utf-8")


def test_partial_gemini_requests_match_frozen_prompts(monkeypatch):
    prefix = read(report["FRONTIER_PROGRESS"])
    sources = read("results/phase2_gemini_val_recheck_20261209.json")["prompt_preflight"]
    assert sha256(ROOT / sources["val_manifest_file"]) == prefix["val_manifest_sha256"]
    assert sha256(ROOT / sources["archived_prompt_file"]) == prefix["source_prompt_rows_sha256"]
    assert sha256(ROOT / sources["frozen_gemini_config"]) == sources["frozen_gemini_config_sha256"]
    config = read(sources["frozen_gemini_config"])
    manifest = replay["rows"](ROOT / sources["val_manifest_file"])
    prompts = replay["rows"](ROOT / sources["archived_prompt_file"])
    assert [r["id"] for r in prompts] == [r["id"] for r in manifest]
    # Reuse the original messages and rebuild only the request envelope.
    monkeypatch.setattr(free_gemini, "messages", lambda row: row["messages"])
    for i, saved in enumerate(prefix["verified_ordered_request_hashes"]):
        body = free_gemini.request_body(prompts[i], config)
        payload = json.dumps(body, separators=(",", ":")).encode()
        assert saved == {"id": manifest[i]["id"], "request_sha256": hashlib.sha256(payload).hexdigest()}
    assert prefix["completed_predictions"] == len(prefix["verified_ordered_request_hashes"])
    assert prefix["execution_accuracy"] is None and prefix["full_val_inference_cost_per_1000"] is None


@pytest.mark.parametrize("change", ["selection", "pairs", "manifest"])
def test_ablation_rejects_inconsistent_receipts(change):
    result = read(report["ABLATION"])
    if change == "selection":
        result["selected_checkpoint"] = 150
    elif change == "pairs":
        result["paired_selected_vs_reference"]["wins"] += 1
    else:
        result["reference_manifest_sha256"] = "different reference"
    with pytest.raises(ValueError, match="reward ablation"):
        report["ablation_note"](result, read(report["GRPO"]))


def test_ablation_checks_both_checkpoint_results():
    result = read(report["ABLATION"])
    reference = read(report["GRPO"])["validation"]["checkpoint_results"]
    n = result["questions"]
    for step, row in result["checkpoints"].items():
        pair = row["paired_vs_reference_same_step"]
        assert row["correct"] / n == row["execution_accuracy"]
        assert pair["wins"] + pair["losses"] + pair["ties"] == n
        assert pair["wins"] - pair["losses"] == row["correct"] - reference[step]["correct"]
        assert pair["delta"] == (pair["wins"] - pair["losses"]) / n
        assert row["generation_cost_usd"] == 0
    hours = sum(row["generation_gpu_hours"] for row in result["checkpoints"].values())
    assert hours == pytest.approx(result["all_validation_generation_gpu_hours"])


def test_gold_replay_public_totals_reconcile():
    saved = read("results/phase1_resource_replay_by_split_20261213.json")
    for path, digest in saved["source_sha256"].items():
        assert sha256(ROOT / path) == digest
    gold = read(report["GOLD"])
    assert saved["private_outcomes_sha256"] == gold["outcomes_sha256"]
    splits = saved["by_split"].values()
    assert sum(s["resource_cases"] for s in splits) == gold["replayed"]
    assert sum(s["frozen_ok"] for s in splits) == gold["frozen_audit"]["executed"]
    for key in ("original_limits_ok", "diagnostic_limits_ok"):
        assert sum(s[key] for s in splits) == gold[key]
    for split in splits:
        assert split["questions"] == split["frozen_ok"] + split["frozen_sql_errors"] + split["resource_cases"]
        assert split["resource_cases"] == split["diagnostic_limits_ok"] + sum(split["remaining"].values())


def test_replay_never_promotes_recovered_cases_to_frozen_successes():
    audit = [{"id": "a", "split": "val", "status": "timeout", "dataset": "demo", "db_id": "one"}]
    row = {"id": "a", "split": "val", "original_status": "timeout", "database": "demo:one",
           "status": "timeout", "diagnostic_status": "ok"}
    splits, _ = replay["summarize"](audit, [row])
    assert splits["val"]["frozen_ok"] == 0 and splits["val"]["diagnostic_limits_ok"] == 1
    for invalid in ([], [row, row], [dict(row, split="train")], [dict(row, original_status="row_limit")]):
        with pytest.raises(ValueError):
            replay["summarize"](audit, invalid)
