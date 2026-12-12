"""Measure a fresh few-shot generation pass on the frozen project VAL split."""

import argparse
import json
from pathlib import Path
import subprocess
import time

from run_kaggle_grpo_full import CONFIG, kaggle_environment, read_json
from run_kaggle_grpo_smoke import starting_inputs
from sqlrl.common import sha256, write_json
from sqlrl.data.guard import load_records


FEW_SHOT_CONFIG = Path("configs/free_batch8_v2/base_few.json")
ARCHIVED_EXAMPLES = Path(
    "results/colab_import_20261120_running/results/free_runs_batch8_v2/base_few/few_shot_ids.json"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--free-runtime-confirmed", action="store_true")
    args = parser.parse_args()
    if not args.free_runtime_confirmed:
        parser.error("Confirm the free T4 allocation and quota before running")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=False)
    receipt = {
        "status": "failed",
        "stage": "input_verification",
        "scope": "new Qwen few-shot VAL generation cost measurement",
        "final_test_accessed": False,
        "cash_cost_usd": 0,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    try:
        frozen = read_json(CONFIG)
        inputs = starting_inputs(frozen, args.inputs)
        validation = inputs / "processed/val.jsonl"
        if sha256(validation) != frozen["val_sha256"]:
            raise ValueError("Frozen VAL bytes changed")
        expected_ids = [row["id"] for row in load_records(validation, expected_split="val")]
        if len(expected_ids) != 2304 or len(set(expected_ids)) != len(expected_ids):
            raise ValueError("Expected the full project VAL cohort")

        config = read_json(FEW_SHOT_CONFIG)
        generated = output / "generation"
        config.update(
            data=str(validation),
            train_data=str(inputs / "processed/train_eligible.jsonl"),
            output=str(generated),
            generate_without_databases=True,
        )
        config_path = output / "generation_config.json"
        write_json(config_path, config)
        receipt.update(
            stage="setup", seed=config["seed"], validation_sha256=frozen["val_sha256"],
            config_sha256=sha256(config_path), original_config_sha256=sha256(FEW_SHOT_CONFIG),
        )
        run, python, receipt["gpu"] = kaggle_environment(work_dir)
        receipt["stage"] = "generation"
        started = time.monotonic()
        run(python, "scripts/run_batched_generation.py", "--config", str(config_path))
        receipt["generation_gpu_hours"] = (time.monotonic() - started) / 3600
        receipt["stage"] = "verification"
        status = read_json(generated / "status.json")
        predictions = generated / "predictions.jsonl"
        with predictions.open(encoding="utf-8") as stream:
            observed_ids = [json.loads(line)["id"] for line in stream]
        if (status["status"] != "completed" or status["generation_failures"] != 0
                or observed_ids != expected_ids
                or read_json(generated / "few_shot_ids.json") != read_json(ARCHIVED_EXAMPLES)):
            raise ValueError("Generation did not reproduce the historical cohort and examples")
        receipt.update(
            status="complete", queries=len(observed_ids), predictions_sha256=sha256(predictions),
            inference_cash_usd_per_1000_queries=receipt["cash_cost_usd"] * 1000 / len(observed_ids),
        )
    except Exception as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(output / "few_shot_val_cost_receipt.json", receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
