import gzip
import importlib
from pathlib import Path

import pytest

from sqlrl.common import sha256, write_json, write_jsonl


@pytest.fixture
def cost_export(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    verifier = importlib.import_module("verify_few_shot_val_cost")
    config = verifier.read(verifier.BASE_CONFIG)
    frozen = verifier.read(verifier.PHASE5_CONFIG)
    historical = verifier.read(verifier.HISTORICAL)
    rows = verifier.read_rows(verifier.VAL)
    run = tmp_path / "run"
    generated = run / "generation"
    config.update(output=str(generated), generate_without_databases=True)
    config_path = run / "generation_config.json"
    write_json(config_path, config)
    write_json(generated / "config.json", config | {
        "data_sha256": frozen["val_sha256"], "train_data_sha256": frozen["train_manifest_sha256"],
        "generation_script_sha256": sha256(verifier.ROOT / "scripts/run_batched_generation.py"),
    })
    write_json(generated / "few_shot_ids.json", historical["few_shot_ids"])
    write_json(generated / "status.json", {
        "status": "completed", "generation_failures": 0, "queries": len(rows), "api_budget_debited_usd": 0,
        "generation_batch_size": 8, "profile_id": config["profile_id"],
    })
    predictions = generated / "predictions.jsonl"
    samples = [
        {"id": row["id"], "messages": [{"role": "user", "content": "private prompt fixture"}],
         "input_tokens": 100, "output_tokens": 10, "cost_usd": None,
         "batch_index": index // 8, "requested_batch_size": 8, "actual_batch_size": 8,
         "latency_s": 16, "amortized_batch_seconds": 2}
        for index, row in enumerate(rows)
    ]
    write_jsonl(predictions, samples)
    archive = tmp_path / "historical.jsonl.gz"
    archive.write_bytes(gzip.compress(predictions.read_bytes(), mtime=0))
    historical_path = tmp_path / "historical_audit.json"
    write_json(historical_path, historical | {"historical_archive_sha256": sha256(archive)})
    monkeypatch.setattr(verifier, "HISTORICAL", historical_path)
    write_json(run / "few_shot_val_cost_receipt.json", {
        "status": "complete", "stage": "verification", "final_test_accessed": False, "cash_cost_usd": 0,
        "generation_gpu_hours": 1.5, "gpu": "Tesla T4", "git_commit": "test-fixture", "seed": 42,
        "original_config_sha256": sha256(verifier.BASE_CONFIG), "config_sha256": sha256(config_path),
        "validation_sha256": frozen["val_sha256"], "predictions_sha256": sha256(predictions),
        "inference_cash_usd_per_1000_queries": 0, "queries": len(rows),
    })
    return verifier, run, archive, samples


def test_verifies_all_prompts_and_counts_shared_batches_once(cost_export):
    verifier, run, archive, _ = cost_export
    result = verifier.verify(run, archive)
    assert result["queries"] == result["historical_prompts_matched"] == 2304
    assert result["inference_cash_usd_per_1000_queries"] == 0
    assert result["telemetry"]["batches"] == 288
    assert result["telemetry"]["batch_wall_seconds_sum"] == 4608
    assert "private prompt fixture" not in repr(result)


def test_rejects_changed_prompt_even_with_matching_prediction_checksum(cost_export):
    verifier, run, archive, samples = cost_export
    samples[-1]["messages"][0]["content"] = "changed prompt"
    path = run / "generation/predictions.jsonl"
    write_jsonl(path, samples)
    receipt_path = run / "few_shot_val_cost_receipt.json"
    write_json(receipt_path, verifier.read(receipt_path) | {"predictions_sha256": sha256(path)})
    with pytest.raises(ValueError, match="Historical prompt mismatch at VAL position 2304"):
        verifier.verify(run, archive)


def test_rejects_gpu_time_shorter_than_saved_batches(cost_export):
    verifier, run, archive, _ = cost_export
    receipt_path = run / "few_shot_val_cost_receipt.json"
    write_json(receipt_path, verifier.read(receipt_path) | {"generation_gpu_hours": 1})
    with pytest.raises(ValueError, match="Saved cost or timing"):
        verifier.verify(run, archive)
