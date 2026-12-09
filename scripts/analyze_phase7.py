"""Audit saved TRAIN rewards and matched VAL outcomes without running SQL."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from sqlrl.common import sha256, write_json
from sqlrl.eval.statistics import paired_comparison


VAL_EXAMPLES = {
    "unnecessary_join": "spider:03764",
    "schema_correction": "spider:04878",
    "country_filter_regression": "spider:01660",
    "column_order_regression": "spider:02010",
    "shorter_correct_query": "spider:00804",
}
TRAIN_EXAMPLES = {5: 116, 6: 972}


def read(path):
    return json.loads(path.read_bytes())


def records(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError(f"Evidence checksum mismatch: {path.name}")
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def stage_manifest(root, phase, stage, digest, source):
    folder = {"training": "training-artifacts-v1", "validation": "validation-artifacts-v1"}[stage]
    manifest, = (root / folder).rglob(f"phase{phase}_full_{stage}_manifest.json")
    if sha256(manifest) != digest:
        raise ValueError(f"Phase {phase} {stage} manifest checksum changed")
    data = read(manifest)
    if (data["run_source_commit"] != source or data["status"] != "complete"
            or data["final_test_accessed"] is not False):
        raise ValueError(f"Unexpected Phase {phase} {stage} scope")
    return manifest.parent, data["files"]


def load_phase(root, phase, receipt):
    training_key = "training_manifest_sha256" if phase == 5 else "train_manifest_sha256"
    source = receipt["run_source_commit"]
    step = receipt["selected_checkpoint"]
    train_root, train_files = stage_manifest(root, phase, "training", receipt[training_key], source)
    val_root, val_files = stage_manifest(root, phase, "validation", receipt["val_manifest_sha256"], source)
    rollout = "run/rewards.jsonl"
    evaluated = f"checkpoint-{step}/evaluation/per_question.jsonl"
    predictions = f"checkpoint-{step}/generation/predictions.jsonl"
    checkpoint = receipt["validation"]["checkpoint_results"][str(step)]
    per_question = records(val_root / evaluated, checkpoint["per_question_sha256"])
    raw_predictions = records(val_root / predictions, checkpoint["predictions_sha256"])
    if val_files[evaluated] != checkpoint["per_question_sha256"] or val_files[predictions] != checkpoint["predictions_sha256"]:
        raise ValueError(f"Inconsistent Phase {phase} VAL checksums")
    if [row["id"] for row in raw_predictions] != [row["id"] for row in per_question]:
        raise ValueError(f"Phase {phase} prediction and evaluation order differ")
    if sum(row["correct"] for row in per_question) != checkpoint["correct"]:
        raise ValueError(f"Phase {phase} VAL count differs from the verified receipt")
    return records(train_root / rollout, train_files[rollout]), per_question, train_files[rollout]


def paired_totals(pairs):
    wins = sum(not a["correct"] and b["correct"] for a, b in pairs)
    losses = sum(a["correct"] and not b["correct"] for a, b in pairs)
    return {"n": len(pairs), "wins": wins, "losses": losses, "ties": len(pairs) - wins - losses,
            "net_correct": wins - losses}


def compare(reference, candidate, *, seed):
    pairs = list(zip(reference, candidate, strict=True))
    shared = [(a, b) for a, b in pairs if "gold_error" not in (a["status"], b["status"])]
    labels = [f'{b["dataset"]}:{b["db_id"]}' for _, b in pairs]
    paired = paired_comparison([int(a["correct"]) for a, _ in pairs],
                               [int(b["correct"]) for _, b in pairs], labels, seed=seed)
    transitions = Counter(f'{a["status"]} -> {b["status"]} ({int(a["correct"])} -> {int(b["correct"])})'
                          for a, b in pairs if a["correct"] != b["correct"])
    by_db, by_dataset = defaultdict(list), defaultdict(list)
    for (a, b), db in zip(pairs, labels, strict=True):
        by_db[db].append((a, b))
        by_dataset[b["dataset"]].append((a, b))
    format_pairs = [(a, b) for a, b in pairs if a["generated_sql"]
                    and a["generated_sql"] == b["generated_sql"]
                    and a["formatted"] != b["formatted"]]
    return {
        "all_val": paired,
        "shared_gold_success": paired_totals(shared),
        "outcome_transitions": dict(sorted(transitions.items())),
        "by_dataset": {name: paired_totals(items) for name, items in sorted(by_dataset.items())},
        "by_database": {name: paired_totals(items) for name, items in sorted(by_db.items())},
        "same_extracted_sql_different_format": len(format_pairs),
        "changed_correctness_in_format_group": sum(a["correct"] != b["correct"] for a, b in format_pairs),
    }


def taxonomy(rows):
    counts = Counter()
    sql_errors_with_detail = 0
    for row in rows:
        status = row["status"]
        if status == "ok":
            counts["correct" if row["correct"] else "result_mismatch"] += 1
        else:
            counts[status] += 1
        if status == "sql_error" and row["error"]:
            sql_errors_with_detail += 1
    return {"outcomes": dict(sorted(counts.items())), "sql_errors_with_detail": sql_errors_with_detail,
            "median_output_tokens": median(row["output_tokens"] for row in rows
                                           if row["output_tokens"] is not None)}


def reward_summary(rows, phase):
    maximum = max(row["total"] for row in rows)
    top = [row for row in rows if row["total"] == maximum]
    withheld = [row for row in rows if row["raw_execution"] > row["execution"]]
    flags = Counter(flag for row in rows for flag in row["flags"])
    example_index = TRAIN_EXAMPLES[phase]
    example = rows[example_index]
    if example["total"] != maximum:
        raise ValueError("The selected TRAIN example no longer matches the maximum reward")
    return {
        "rollouts": len(rows),
        "questions": len({row["question_id"] for row in rows}),
        "raw_execution_matches": sum(row["raw_execution"] == 1 for row in rows),
        "credited_execution_matches": sum(row["execution"] == 1 for row in rows),
        "raw_matches_withheld": len(withheld),
        "flags": dict(sorted(flags.items())),
        "withheld_by_flag_combination": dict(sorted(Counter(
            " + ".join(sorted(row["flags"])) for row in withheld).items())),
        "withheld_reward_totals": dict(sorted(Counter(str(row["total"]) for row in withheld).items())),
        "max_reward": maximum,
        "max_reward_count": len(top),
        "flagged_at_max_reward": sum(bool(row["flags"]) for row in top),
        "reviewed_example": {key: example[key] for key in (
            "question_id", "optimizer_step", "raw_execution", "execution", "valid",
            "format", "penalty", "total", "flags")} | {"rollout_index_zero_based": example_index},
    }


def audit(args):
    cfg = read(Path("configs/phase5_grpo_full.json"))
    sft = read(Path("results/phase3_kaggle_val_verified.json"))
    p5 = read(Path("results/phase5_grpo_full_verified_20261207.json"))
    p6 = read(Path("results/phase6_base_grpo_verified_20261208.json"))
    if not p5["phase5_complete"] or p6["status"] != "verified":
        raise ValueError("A matched run is missing its verification receipt")
    if any(receipt["final_test_accessed"] is not False for receipt in (sft, p5, p6)):
        raise ValueError("The supplied receipts extend beyond TRAIN and VAL")

    train_data = records(args.processed / "train_eligible.jsonl", cfg["train_manifest_sha256"])
    val_data = records(args.processed / "val.jsonl", cfg["val_sha256"])
    sft_eval = records(args.sft_eval, sft["per_question_sha256"])
    train5, val5, reward_hash5 = load_phase(args.phase5_root, 5, p5)
    train6, val6, reward_hash6 = load_phase(args.phase6_root, 6, p6)
    ids = [row["id"] for row in val_data]
    train_ids = {row["id"] for row in train_data}
    if (len(ids) != 2304 or len(set(ids)) != len(ids) or train_ids.intersection(ids)
            or len(train_ids) != len(train_data)):
        raise ValueError("The frozen TRAIN and VAL IDs are invalid")
    if any([row["id"] for row in items] != ids for items in (sft_eval, val5, val6)):
        raise ValueError("The VAL systems use different question IDs or order")
    if any((r["dataset"], r["db_id"]) != (item["dataset"], item["db_id"])
           for items in (sft_eval, val5, val6) for r, item in zip(items, val_data, strict=True)):
        raise ValueError("Validation dataset or database identity changed")
    if sum(row["correct"] for row in sft_eval) != sft["correct"]:
        raise ValueError("SFT score differs from the verified receipt")
    trace5 = [(row["optimizer_step"], row["question_id"]) for row in train5]
    trace6 = [(row["optimizer_step"], row["question_id"]) for row in train6]
    if trace5 != trace6 or len(trace5) != 1200 or any(qid not in train_ids for _, qid in trace5):
        raise ValueError("Unexpected TRAIN rollouts or optimizer-step question schedule")

    val_pairs = {b["id"]: (a, b) for a, b in zip(sft_eval, val5, strict=True)}
    examples = {}
    for label, qid in VAL_EXAMPLES.items():
        a, b = val_pairs[qid]
        examples[label] = {
            "id": qid, "dataset": b["dataset"], "database": b["db_id"],
            "sft": {key: a[key] for key in ("correct", "status", "formatted", "output_tokens")},
            "phase5": {key: b[key] for key in ("correct", "status", "formatted", "output_tokens")},
        }

    ablation_index = ids.index("spider:03561")
    reference, candidate = val5[ablation_index], val6[ablation_index]
    if not reference["correct"] or candidate["correct"] or candidate["status"] != "ok":
        raise ValueError("The reviewed initialization-ablation example changed")
    examples["phase6_column_order_regression"] = {
        "id": candidate["id"], "dataset": candidate["dataset"], "database": candidate["db_id"],
        "phase5": {key: reference[key] for key in ("correct", "status", "formatted", "output_tokens")},
        "phase6": {key: candidate[key] for key in ("correct", "status", "formatted", "output_tokens")},
    }

    paired5 = compare(sft_eval, val5, seed=cfg["seed"])
    paired6 = compare(val5, val6, seed=cfg["seed"])
    if paired5["all_val"] != p5["paired_comparisons"]["sft"]["all_val"]:
        raise ValueError("Phase 5 paired statistics changed")
    if paired6["all_val"] != p6["selected_checkpoint_comparison"]["all_val"]:
        raise ValueError("Phase 6 paired statistics changed")

    return {
        "phase": 7, "analysis_scope": ["TRAIN", "VAL"], "final_test_accessed": False,
        "additional_model_runs": 0, "cash_cost_usd": 0,
        "source_evidence": {
            "phase5_source_commit": p5["run_source_commit"], "phase6_source_commit": p6["run_source_commit"],
            "train_data_sha256": cfg["train_manifest_sha256"], "val_data_sha256": cfg["val_sha256"],
            "sft_per_question_sha256": sft["per_question_sha256"],
            "phase5_reward_trace_sha256": reward_hash5, "phase6_reward_trace_sha256": reward_hash6,
            "phase5_selected_step": p5["selected_checkpoint"], "phase6_selected_step": p6["selected_checkpoint"],
        },
        "train": {f"phase{phase}": reward_summary(data, phase) for phase, data in ((5, train5), (6, train6))},
        "val_taxonomy": {name: taxonomy(data) for name, data in (("sft", sft_eval), ("phase5", val5), ("phase6", val6))},
        "paired_comparisons": {
            "phase5_minus_sft": paired5,
            "phase6_minus_phase5": paired6,
        },
        "reviewed_val_examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phase5-root", "phase6-root", "processed", "sft-eval", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(args))


if __name__ == "__main__":
    main()
