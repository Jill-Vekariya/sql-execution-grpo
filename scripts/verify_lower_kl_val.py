"""Verify saved lower-KL validation results on CPU and emit only aggregates."""

import argparse
from datetime import datetime
from hashlib import sha256 as new_digest
import json
from math import isfinite
from pathlib import Path

from sqlrl.common import sha256
from sqlrl.eval.statistics import paired_comparison, summarize

from verify_gold_replay import rows as records


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PHASE5 = RESULTS / "phase5_grpo_full_verified_20261207.json"
TRAIN = RESULTS / "phase6_lower_kl_train_verified_20261213.json"
VAL = ROOT / "data/manifests/val.jsonl"
VAL_SHA256 = "7a9bd16649b60245d1dd1d2bdeeccee298889dbefc24b40bbad6ff1aa3fc389c"
STEPS = ("150", "300")
SEED = 42
SAMPLES = 2000
RULE = "VAL correct count, ties to earlier checkpoint"
PATH_SETTINGS = {"data", "train_data", "output", "adapter"}


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cohort(path):
    require(sha256(path) == VAL_SHA256, "Expected the pinned project VAL manifest")
    rows = records(path)
    identities = [(row["id"], row["dataset"], row["db_id"]) for row in rows]
    require(len({qid for qid, _, _ in identities}) == len(identities) == 2304
            and len({(dataset, db) for _, dataset, db in identities}) == 31,
            "Expected all 2,304 VAL questions and 31 databases")
    return identities


def verified_file(manifest_path, manifest, relative, expected=None, *, label="VAL"):
    root = manifest_path.parent.resolve()
    child = (root / relative).resolve()
    require(child.is_relative_to(root), f"File path leaves the {label} export: {relative}")
    published = manifest["files"][relative]
    require((expected is None or published == expected) and sha256(child) == published,
            f"{label} artifact checksum mismatch: {relative}")
    return child


def checkpoint(path, manifest, step, expected_cohort, expected_adapter, *, seed=SEED):
    row = manifest["result"]["checkpoint_results"][step]
    require(row["adapter_sha256"] == expected_adapter, f"Unexpected step {step} adapter")
    expected_cost = row["generation_cost_usd"]
    hours = row["generation_gpu_hours"]
    require(expected_cost == 0 and isfinite(hours) and hours > 0, "Unexpected VAL spend or timing")
    prefix = f"checkpoint-{step}/"
    predictions = records(verified_file(path, manifest, prefix + "generation/predictions.jsonl",
                                        row["predictions_sha256"]))
    outcomes = records(verified_file(path, manifest, prefix + "evaluation/per_question.jsonl",
                                     row["per_question_sha256"]))
    require([p["id"] for p in predictions] == [qid for qid, _, _ in expected_cohort]
            and [(r["id"], r["dataset"], r["db_id"]) for r in outcomes] == expected_cohort,
            f"Step {step} rows differ from the frozen VAL order or databases")
    # Local generation rows omit individual cash charges. The run records cash.
    require(all(type(r["correct"]) is bool and r.get("cost_usd") in (None, 0)
                and (r["status"] != "gold_error" or not r["correct"]) for r in outcomes),
            f"Step {step} contains invalid execution verdicts or cost")
    summary = summarize(outcomes, seed=seed, samples=SAMPLES)
    correct = sum(r["correct"] for r in outcomes)
    saved_summary = read(verified_file(path, manifest, prefix + "evaluation/summary.json"))
    require(summary == row["summary"] == saved_summary and correct == row["correct"],
            f"Step {step} accuracy or intervals did not reproduce")
    settings = read(verified_file(path, manifest, prefix + "generation_config.json"))
    require(Path(settings["adapter"]).name == f"checkpoint-{step}",
            f"Step {step} generation used a different checkpoint path")
    prompts = new_digest()
    for prediction in predictions:
        record = [prediction["id"], prediction["messages"]]
        prompts.update(json.dumps(record, separators=(",", ":"), sort_keys=True).encode() + b"\n")
    controls = {
        "generation_settings": {key: value for key, value in settings.items() if key not in PATH_SETTINGS},
        "ordered_prompt_sha256": prompts.hexdigest(),
    }
    return outcomes, controls, {
        "correct": correct,
        "execution_accuracy": summary["execution_accuracy"],
        "execution_accuracy_ci95": summary["execution_accuracy_ci95"],
        "gold_errors": summary["gold_errors"],
        "generation_gpu_hours": hours,
        "generation_cost_usd": expected_cost,
        **{key: row[key] for key in ("adapter_sha256", "predictions_sha256", "per_question_sha256")},
    }


def verify_common(manifest, training_hash, commit, config_hash):
    require(manifest["kind"] == "validation" and manifest["status"] == "complete"
            and manifest["stage"] == "verification" and manifest["final_test_accessed"] is False
            and manifest["cash_budget_usd"] == 0 and manifest["run_source_commit"] == commit
            and manifest["config_sha256"] == config_hash, "Unexpected VAL run provenance")
    val = manifest["result"]
    require(val["training_manifest_sha256"] == training_hash and val["selection_rule"] == RULE
            and val["validation_questions"] == 2304 and val["validation_databases"] == 31
            and set(val["checkpoint_results"]) == set(STEPS), "Unexpected training link or VAL scope")
    chosen = min(STEPS, key=lambda step: (-val["checkpoint_results"][step]["correct"], int(step)))
    require(int(chosen) == val["selected_step"], "Incorrect VAL checkpoint selection")
    return chosen


def verify_reference(path, expected_cohort, phase5):
    require(sha256(path) == phase5["val_manifest_sha256"], "Phase 5 VAL manifest checksum mismatch")
    manifest = read(path)
    chosen = verify_common(manifest, phase5["training_manifest_sha256"], phase5["run_source_commit"],
                           sha256(ROOT / "configs/phase5_grpo_full.json"))
    require(manifest["phase"] == 5 and int(chosen) == phase5["selected_checkpoint"]
            and manifest["result"] == phase5["validation"], "Unexpected Phase 5 reference results")
    checkpoints = {step: checkpoint(
        path, manifest, step, expected_cohort,
        phase5["validation"]["checkpoint_results"][step]["adapter_sha256"],
    ) for step in STEPS}
    return manifest, chosen, checkpoints


def verify_followup(validation_path, reference_path, train, *, phase, seed):
    expected_cohort = cohort(VAL)
    phase5 = read(PHASE5)
    ref, chosen5, reference = verify_reference(reference_path, expected_cohort, phase5)
    manifest = read(validation_path)
    chosen = verify_common(manifest, train["manifest_sha256"], train["run_source_commit"],
                           train["experiment_config_sha256"])
    require(manifest["trial"] == train["trial"] and manifest["provider"] == train["provider"]
            and manifest["phase5_config_sha256"] == ref["config_sha256"],
            "Manifest does not describe the pinned follow-up trial")
    verified_file(validation_path, manifest, "experiment_config.json", train["experiment_config_sha256"])
    digests_file = "validation_database_hashes.json"
    require(read(verified_file(validation_path, manifest, digests_file)) ==
            read(verified_file(reference_path, ref, digests_file)), "VAL database snapshot hashes differ")
    groups = [f"{dataset}:{db}" for _, dataset, db in expected_cohort]
    checkpoints, outcomes = {}, {}
    for step in STEPS:
        rows, controls, metrics = checkpoint(
            validation_path, manifest, step, expected_cohort,
            train["checkpoint_adapter_sha256_from_manifest"][step], seed=seed,
        )
        require(controls == reference[step][1], f"Step {step} generation settings or prompts differ from Phase 5")
        metrics["ordered_prompt_sha256"] = controls["ordered_prompt_sha256"]
        outcomes[step] = [int(row["correct"]) for row in rows]
        metrics["paired_vs_reference_same_step"] = paired_comparison(
            [int(row["correct"]) for row in reference[step][0]], outcomes[step], groups,
            seed=seed, samples=SAMPLES,
        )
        checkpoints[step] = metrics
    elapsed = (datetime.fromisoformat(manifest["completed_utc"])
               - datetime.fromisoformat(manifest["started_utc"])).total_seconds()
    gpu_hours = sum(row["generation_gpu_hours"] for row in checkpoints.values())
    require(elapsed >= gpu_hours * 3600, "VAL generation exceeds recorded run duration")
    return {
        "phase": phase, "status": "verified_saved_val", "trial": train["trial"],
        "provider": train["provider"], "seed": seed, "questions": len(expected_cohort),
        "databases": len(set(groups)),
        "bootstrap": {"method": "database_cluster_percentile_bootstrap", "seed": seed, "samples": SAMPLES},
        "source_commit": train["run_source_commit"], "config_sha256": train["experiment_config_sha256"],
        "validation_manifest_sha256": sha256(validation_path),
        "training_manifest_sha256": train["manifest_sha256"],
        "reference_manifest_sha256": phase5["val_manifest_sha256"],
        "selected_checkpoint": int(chosen), "reference_selected_checkpoint": int(chosen5),
        "selection_rule": RULE, "training_gpu_hours": train["training_gpu_hours"],
        "all_validation_generation_gpu_hours": gpu_hours,
        "validation_run_wall_time_seconds": elapsed, "cash_cost_usd": 0,
        "checkpoints": checkpoints,
        "paired_selected_vs_reference": paired_comparison(
            [int(row["correct"]) for row in reference[chosen5][0]], outcomes[chosen], groups,
            seed=seed, samples=SAMPLES,
        ),
        "generated_new_predictions_during_verification": False, "final_test_accessed": False,
    }


def verify(validation_path, reference_path):
    return verify_followup(validation_path, reference_path, read(TRAIN), phase=6, seed=SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new path for the verification receipt")
    receipt = verify(args.validation_manifest, args.reference_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
