"""Check saved Phase 9 artifacts and regenerate aggregate results on CPU."""
import argparse
import json
from pathlib import Path

from run_phase9_final import comparison_report, read_jsonl
from sqlrl.common import sha256
from sqlrl.eval import summarize


FREEZE = Path("configs/phase9_final.json")
PREFLIGHT = Path("results/phase9_kaggle_cpu_preflight_20261210.json")


def read(path):
    return json.loads(path.read_bytes())


def verify_saved(run, freeze, expected_commit):
    config, status = (read(run / name) for name in ("config.json", "status.json"))
    systems = list(freeze["systems"])
    if (status["status"] != "complete" or status["stage"] != "results_saved"
            or status["completed_systems"] != systems or not status["final_test_accessed"]):
        raise ValueError("A complete one-time final run is required")
    if config["git_commit"] != expected_commit or any(config.get(key) != val for key, val in freeze.items()):
        raise ValueError("Saved run differs from the approved Phase 9 freeze")

    summary = read(run / "summary.json")
    intake = read(run / "intake.json")
    manifest_path = run / "final_manifest.jsonl"
    manifest_sha256 = sha256(manifest_path)
    if (summary["phase"] != 9 or summary["git_commit"] != expected_commit
            or manifest_sha256 != summary["manifest_sha256"] or manifest_sha256 != intake["manifest_sha256"]):
        raise ValueError("Final summary or manifest provenance differs")
    if sha256(run / "cross_split_duplicates.jsonl") != intake["cross_split_duplicates_sha256"]:
        raise ValueError("Cross-split duplicate receipt differs")
    if set(summary["metrics"]) != set(systems):
        raise ValueError("Final summary is missing an approved system")

    manifest = read_jsonl(manifest_path)
    ids = [row["id"] for row in manifest]
    groups = ("id", "dataset", "db_id")
    indexed = [tuple(row[key] for key in groups) for row in manifest]
    gold = read_jsonl(run / "gold_status.jsonl")
    if len(ids) != len(set(ids)) or ids != [row["id"] for row in gold]:
        raise ValueError("Final question IDs do not align")
    bootstrap = freeze["bootstrap"]
    metrics, outcomes = {}, {}
    for name in systems:
        saved = summary["metrics"][name]
        path = run / name
        predictions, per_question = path / "predictions.jsonl", path / "per_question.jsonl"
        if (sha256(predictions) != saved["predictions_sha256"]
                or sha256(per_question) != saved["per_question_sha256"]):
            raise ValueError(f"Prediction or score checksum differs for {name}")
        if [row["id"] for row in read_jsonl(predictions)] != ids:
            raise ValueError(f"Prediction order differs for {name}")
        rows = read_jsonl(per_question)
        if [tuple(row[key] for key in groups) for row in rows] != indexed:
            raise ValueError(f"Score cohort differs for {name}")
        for outcome, gold_row in zip(rows, gold):
            if ((outcome["status"] == "gold_error") != (gold_row["status"] != "ok")
                    or (outcome["status"] == "gold_error" and outcome["correct"])):
                raise ValueError(f"Gold failure accounting differs for {name}")
        datasets = sorted(intake["questions"])
        subsets = {dataset: [row for row in rows if row["dataset"] == dataset] for dataset in datasets}
        if {dataset: len(subset) for dataset, subset in subsets.items()} != intake["questions"]:
            raise ValueError("Final question totals differ from intake")
        computed = summarize(rows, **bootstrap)
        by_dataset = {dataset: summarize(subset, **bootstrap) for dataset, subset in subsets.items()}
        if computed != saved["all"] or by_dataset != saved["by_dataset"]:
            raise ValueError(f"Saved accuracy, intervals or telemetry differ for {name}")
        outcomes[name] = rows
        metrics[name] = {
            "correct": sum(row["correct"] for row in rows),
            "all": computed,
            "by_dataset": by_dataset,
            "generation_gpu_hours": saved["generation_gpu_hours"],
            "generation_cash_cost_usd": saved["generation_cash_cost_usd"],
        }

    comparisons = comparison_report(outcomes, bootstrap)
    if comparisons != summary["comparisons"]:
        raise ValueError("Saved paired comparisons do not reproduce")
    return {
        "status": "verified_saved_run",
        "phase": 9,
        "freeze_commit": expected_commit,
        "manifest_sha256": manifest_sha256,
        "summary_sha256": sha256(run / "summary.json"),
        "questions": intake["questions"],
        "duplicates_removed": intake["duplicates_removed"],
        "metrics": metrics,
        "comparisons": comparisons,
        "official_data_reopened": False,
        "queries_reexecuted": False,
        "model_called": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = verify_saved(args.run, read(FREEZE), read(PREFLIGHT)["freeze_commit"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Verified {sum(receipt['questions'].values())} saved questions across all approved systems.")


if __name__ == "__main__":
    main()
