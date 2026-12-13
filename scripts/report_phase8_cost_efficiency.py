"""Build the Phase 8 report from verified VAL receipts and batch telemetry."""

import argparse
import gzip
import json
from itertools import groupby
from math import fsum, isclose
from pathlib import Path
from statistics import mean

from sqlrl.common import sha256, write_json


P2 = "results/phase2_val_aggregates_20261129.json"
P03 = "results/phase03_verification_20261205.json"
ZERO = "results/base_zero_replay_20261120.json"
SFT = "results/phase3_kaggle_val_verified.json"
P5 = "results/phase5_grpo_full_verified_20261207.json"
P6 = "results/phase6_base_grpo_verified_20261208.json"


def read(path):
    return json.loads(Path(path).read_bytes())


def verify_scope(receipts):
    if any(receipt["final_test_accessed"] is not False for receipt in receipts):
        raise ValueError("Cost report inputs must be from TRAIN and VAL only")


def batch_metrics(path, digest, ids, summary=None):
    """Use each saved batch once when estimating amortized processing time."""
    if sha256(path) != digest:
        raise ValueError(f"Prediction digest differs for {path.name}")
    payload = path.read_bytes()
    if path.suffix == ".gz":
        payload = gzip.decompress(payload)
    rows = [json.loads(line) for line in payload.splitlines()]
    if [row["id"] for row in rows] != ids:
        raise ValueError("Prediction IDs or order differ from frozen VAL")
    seconds = []
    for _, batch in groupby(rows, key=lambda row: row["batch_index"]):
        group = list(batch)
        elapsed = group[0]["latency_s"]
        if elapsed < 0 or any(
            row["actual_batch_size"] != len(group) or row["latency_s"] != elapsed
            or not isclose(row["amortized_batch_seconds"], elapsed / len(group), abs_tol=1e-10)
            for row in group
        ):
            raise ValueError("Saved batch telemetry is inconsistent")
        seconds.append(elapsed)
    mean_batch = mean(row["latency_s"] for row in rows)
    if summary is not None and not isclose(mean_batch, summary["average_generation_latency_s"], abs_tol=1e-10):
        raise ValueError("Saved batch telemetry differs from the evaluation receipt")
    return {
        "source": "checksum_verified_prediction_telemetry",
        "predictions_sha256": digest,
        "batches": len(seconds),
        "mean_batch_wall_seconds": mean_batch,
        "batch_wall_seconds_sum": fsum(seconds),
        "amortized_seconds_per_question": fsum(seconds) / len(rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
    }


def score(summary, correct, n):
    if summary["n"] != n or not isclose(summary["execution_accuracy"], correct / n, abs_tol=1e-12):
        raise ValueError("Score differs from the published evaluation")
    return {"correct": correct, "questions": n, "accuracy": summary["execution_accuracy"],
            "accuracy_ci95": summary["execution_accuracy_ci95"],
            "mean_output_tokens": summary["average_output_tokens"]}


def system(label, summary, correct, n, train_hours, train_cash, pipeline_hours, pipeline_cash,
           generation_hours, generation_cash, telemetry):
    accuracy = score(summary, correct, n)
    total_cash = None if generation_cash is None or pipeline_cash is None else pipeline_cash + generation_cash
    return {
        "system": label, "status": "verified", **accuracy,
        "training_gpu_hours": train_hours, "training_cash_usd": train_cash,
        "pipeline_training_gpu_hours": pipeline_hours, "pipeline_training_cash_usd": pipeline_cash,
        "val_generation_gpu_hours": generation_hours, "val_generation_cash_usd": generation_cash,
        "inference_cash_usd_per_1000_queries": None if generation_cash is None else generation_cash * 1000 / n,
        "pipeline_train_and_one_val_cash_usd": total_cash,
        "cash_usd_per_accuracy_point": None if total_cash is None or accuracy["accuracy"] == 0 else total_cash / (100 * accuracy["accuracy"]),
        "telemetry": telemetry,
    }


def grpo(root, phase, receipt, ids, sft_hours, sft_cash):
    directory = root / "validation-artifacts-v1"
    manifest, = directory.rglob(f"phase{phase}_full_validation_manifest.json")
    if sha256(manifest) != receipt["val_manifest_sha256"]:
        raise ValueError(f"Phase {phase} VAL manifest digest changed")
    verify_scope([read(manifest)])
    trained = receipt["training"]
    pipeline_hours, pipeline_cash = trained["gpu_hours"], trained["cost_usd"]
    initializer = "from base"
    if phase == 5:
        pipeline_hours += sft_hours
        pipeline_cash += sft_cash
        initializer = "from SFT"
    rows = []
    val_hours, val_cash = 0, 0
    for step, checkpoint in sorted(receipt["validation"]["checkpoint_results"].items()):
        path = manifest.parent / f"checkpoint-{step}/generation/predictions.jsonl"
        summary = checkpoint["summary"]
        timing = batch_metrics(path, checkpoint["predictions_sha256"], ids, summary)
        row = system(f"Phase {phase} GRPO {initializer}, step {step}", summary, checkpoint["correct"],
                     len(ids), trained["gpu_hours"], trained["cost_usd"], pipeline_hours, pipeline_cash,
                     checkpoint["generation_gpu_hours"], checkpoint["generation_cost_usd"], timing)
        row["checkpoint_step"] = int(step)
        row["selected_checkpoint"] = int(step) == receipt["selected_checkpoint"]
        rows.append(row)
        val_hours += checkpoint["generation_gpu_hours"]
        val_cash += checkpoint["generation_cost_usd"]
    if not isclose(val_cash + trained["cost_usd"], receipt["cash_cost_usd"], abs_tol=1e-12):
        raise ValueError(f"Phase {phase} measured cash does not reconcile")
    return rows, {
        "training_gpu_hours": trained["gpu_hours"], "val_generation_gpu_hours": val_hours,
        "total_recorded_gpu_hours": trained["gpu_hours"] + val_hours,
        "recorded_cash_usd": trained["cost_usd"] + val_cash, "val_checkpoints": len(rows),
    }


def report(args):
    aggregate, earlier, zero, sft, p5, p6 = map(read, (P2, P03, ZERO, SFT, P5, P6))
    verify_scope((aggregate, earlier, zero, sft, p5, p6))
    if not (zero["passed"] and sft["phase3_complete"] and p5["phase5_complete"] and p6["status"] == "verified"):
        raise ValueError("A benchmark receipt is incomplete")
    ids = [json.loads(line)["id"] for line in Path("data/manifests/val.jsonl").read_bytes().splitlines()]
    n = len(ids)
    if n != 2304 or len(set(ids)) != n or aggregate["validation_questions"] != n:
        raise ValueError("Unexpected frozen VAL denominator")
    few = earlier["phase_2"]["few_shot_saved_run_replay"]
    if not few["passed"] or not few["summary_and_bootstrap_reproduced"]:
        raise ValueError("Few-shot score is unverified")
    few_hash, = [row["sha256"] for row in few["desktop_archive_members"]
                 if row["file"] == "base_few/predictions.jsonl.gz"]
    zero_summary, few_summary = aggregate["qwen_zero_shot"], aggregate["qwen_few_shot"]
    zero_digest = zero["source_hashes"]["results/free_runs_batch8_v2/base_zero/predictions.jsonl"]
    sft_h, sft_cash = sft["recorded_training_gpu_hours"], sft["training_cost_usd"]
    systems = [
        system("Qwen zero-shot", zero_summary, zero["correct"], n, 0, 0, 0, 0, None,
               zero_summary["total_cost_usd"], batch_metrics(args.zero_predictions, zero_digest, ids, zero_summary)),
        system("Qwen few-shot", few_summary, few["correct"], n, 0, 0, 0, 0, None,
               few_summary["total_cost_usd"], batch_metrics(args.few_predictions, few_hash, ids, few_summary)),
        system("LoRA SFT", sft["summary"], sft["correct"], n, sft_h, sft_cash, sft_h, sft_cash,
               sft["recorded_generation_gpu_hours"], sft["generation_cost_usd"],
               batch_metrics(args.sft_predictions, sft["predictions_sha256"], ids, sft["summary"])),
    ]
    phase5, resources5 = grpo(args.phase5_root, 5, p5, ids, sft_h, sft_cash)
    phase6, resources6 = grpo(args.phase6_root, 6, p6, ids, sft_h, sft_cash)
    systems.extend(phase5 + phase6)

    reference = systems[0]
    for row in systems:
        delta = (row["correct"] - reference["correct"]) * 100 / n
        row["accuracy_gain_pp_vs_zero_shot"] = delta
        base_cash, cash = reference["pipeline_train_and_one_val_cash_usd"], row["pipeline_train_and_one_val_cash_usd"]
        additional_cash = None if base_cash is None or cash is None else cash - base_cash
        row["additional_cash_usd_vs_zero_shot"] = additional_cash
        row["accuracy_gain_pp_per_additional_cash_usd_vs_zero_shot"] = (
            delta / additional_cash if additional_cash is not None and additional_cash > 0 else None)
        hours = row["pipeline_training_gpu_hours"]
        row["pipeline_gpu_hours_per_gained_pp_vs_zero_shot"] = hours / delta if hours > 0 and delta > 0 else None

    frontier = earlier["phase_2"]["hosted"]
    if frontier["validation_predictions"] != 0 or frontier["measured_cost_usd"] is not None:
        raise ValueError("Review the changed frontier receipt before summarizing")
    return {
        "phase": 8, "scope": "frozen_val_cost_and_efficiency", "final_test_accessed": False,
        "validation_questions_per_system": n, "cash_cost_usd_for_phase8_analysis": 0,
        "new_model_runs": 0, "systems": systems,
        "frontier": {"model": frontier["model"], "status": "pending",
                     "completed_val_predictions": frontier["validation_predictions"], "accuracy": None,
                     "inference_cash_usd_per_1000_queries": None, "mean_batch_wall_seconds": None,
                     "evidence": P03, "latest_check": frontier["latest_check"]},
        "run_resources": {
            "sft": {"training_gpu_hours": sft_h, "val_generation_gpu_hours": sft["recorded_generation_gpu_hours"],
                    "total_recorded_gpu_hours": sft_h + sft["recorded_generation_gpu_hours"],
                    "recorded_cash_usd": sft_cash + sft["generation_cost_usd"], "val_checkpoints": 1,
                    "discarded_attempt_elapsed_hours_lower_bound": sft["historical_discarded_training_elapsed_lower_bound_s"] / 3600},
            "phase5": resources5, "phase6": resources6,
        },
        "source_evidence": {name: sha256(name) for name in (P2, P03, ZERO, SFT, P5, P6)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("zero-predictions", "few-predictions", "sft-predictions", "phase5-root", "phase6-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, report(args))


if __name__ == "__main__":
    main()
