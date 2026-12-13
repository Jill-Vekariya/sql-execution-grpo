"""Verify the saved few-shot VAL cost measurement on CPU."""

import argparse
import gzip
import json
from math import isfinite
from pathlib import Path

from report_phase8_cost_efficiency import batch_metrics, read
from sqlrl.common import sha256
from verify_saved_run import read_rows


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "results/phase8_few_shot_archive_audit_20261213.json"
BASE_CONFIG = ROOT / "configs/free_batch8_v2/base_few.json"
PHASE5_CONFIG = ROOT / "configs/phase5_grpo_full.json"
VAL = ROOT / "data/manifests/val.jsonl"
PATH_KEYS = {"data", "train_data", "output"}


def verify(run, historical_predictions):
    historical = read(HISTORICAL)
    receipt_path = run / "few_shot_val_cost_receipt.json"
    receipt = read(receipt_path)
    hours = receipt.get("generation_gpu_hours")
    if (receipt["status"] != "complete" or receipt["stage"] != "verification"
            or receipt["final_test_accessed"] is not False or receipt["cash_cost_usd"] != 0
            or "T4" not in receipt.get("gpu", "") or not isinstance(hours, (int, float))
            or not isfinite(hours) or hours <= 0):
        raise ValueError("Expected a complete zero-cash T4 generation receipt")

    original = read(BASE_CONFIG)
    frozen = read(PHASE5_CONFIG)
    config_path = run / "generation_config.json"
    config = read(config_path)
    if (sha256(BASE_CONFIG) != receipt["original_config_sha256"]
            or sha256(BASE_CONFIG) != historical["frozen_config_sha256"]
            or sha256(config_path) != receipt["config_sha256"]
            or receipt["seed"] != original["seed"] or receipt["validation_sha256"] != frozen["val_sha256"]
            or {k: v for k, v in config.items() if k not in PATH_KEYS} !=
            ({k: v for k, v in original.items() if k not in PATH_KEYS} | {"generate_without_databases": True})):
        raise ValueError("Generation settings differ from the frozen few-shot profile")

    generated = run / "generation"
    status_path = generated / "status.json"
    status = read(status_path)
    runtime_config = read(generated / "config.json")
    if (runtime_config.get("data_sha256") != frozen["val_sha256"]
            or runtime_config.get("train_data_sha256") != frozen["train_manifest_sha256"]
            or runtime_config.get("generation_script_sha256") != sha256(ROOT / "scripts/run_batched_generation.py")
            or any(runtime_config.get(k) != v for k, v in config.items())):
        raise ValueError("Generation runtime used different inputs or settings")

    checksum_record = read(ROOT / "data/manifests/checksums.json")["val"]
    if sha256(VAL) != checksum_record["sha256"]:
        raise ValueError("The tracked VAL manifest checksum changed")
    ids = [row["id"] for row in read_rows(VAL)]
    batch_size = original["generation_batch_size"]
    if (len(set(ids)) != len(ids) or len(ids) != 2304 or len(ids) != historical["val_questions"]
            or receipt["queries"] != len(ids) or status["queries"] != len(ids)
            or status["status"] != "completed" or status["generation_failures"] != 0
            or status["api_budget_debited_usd"] != 0 or status["generation_batch_size"] != batch_size
            or status["profile_id"] != original["profile_id"]
            or read(generated / "few_shot_ids.json") != historical["few_shot_ids"]):
        raise ValueError("Expected the complete VAL cohort and all three original few-shot examples")

    if sha256(historical_predictions) != historical["historical_archive_sha256"]:
        raise ValueError("Historical prediction archive checksum differs from the saved audit")
    old_rows = [json.loads(line) for line in gzip.decompress(historical_predictions.read_bytes()).splitlines()]
    predictions = generated / "predictions.jsonl"
    metrics = batch_metrics(predictions, receipt["predictions_sha256"], ids)
    new_rows = [json.loads(line) for line in predictions.read_bytes().splitlines()]
    for index, (old, new) in enumerate(zip(old_rows, new_rows, strict=True)):
        if old["id"] != new["id"] or old["messages"] != new["messages"]:
            raise ValueError(f"Historical prompt mismatch at VAL position {index + 1}")
        if ("error" in new or new["batch_index"] != index // batch_size
                or new["requested_batch_size"] != batch_size or new["cost_usd"] not in (None, 0)
                or not 0 < new["input_tokens"] <= original["max_prompt_tokens"]
                or not 0 <= new["output_tokens"] <= original["max_new_tokens"]):
            raise ValueError(f"Invalid generation telemetry at VAL position {index + 1}")

    cash = receipt["cash_cost_usd"]
    cost_per_thousand = 1000 * cash / len(ids)
    if (not 0 < metrics["batch_wall_seconds_sum"] <= hours * 3600
            or receipt["inference_cash_usd_per_1000_queries"] != cost_per_thousand):
        raise ValueError("Saved cost or timing disagrees with the generation receipt")

    return {
        "phase": 8, "status": "verified_few_shot_val_generation_cost",
        "source_commit": receipt["git_commit"], "gpu": receipt["gpu"], "seed": receipt["seed"],
        "queries": len(ids), "historical_prompts_matched": len(ids),
        "cash_cost_usd": cash, "inference_cash_usd_per_1000_queries": cost_per_thousand,
        "generation_gpu_hours": hours, "telemetry": metrics,
        "run_receipt_sha256": sha256(receipt_path), "generation_config_sha256": sha256(config_path),
        "generation_status_sha256": sha256(status_path), "validation_sha256": frozen["val_sha256"],
        "historical_archive_sha256": historical["historical_archive_sha256"], "final_test_accessed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--historical-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run, args.historical_predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
