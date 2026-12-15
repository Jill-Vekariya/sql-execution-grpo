"""Reproduce the lower-KL TRAIN comparison from the two saved step logs."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import fmean

from sqlrl.common import sha256


RESULTS = Path("results")
REFERENCE = RESULTS / "phase5_grpo_full_verified_20261207.json"
LOWER = RESULTS / "phase6_lower_kl_train_verified_20261213.json"
REFERENCE_STEPS = RESULTS / "phase5_grpo_full_steps_20261207.jsonl"
RECEIPT = RESULTS / "phase6_lower_kl_train_comparison_20261213.json"
METRICS = {
    "mean_reward": "reward",
    "mean_logged_kl": "kl",
    "mean_entropy": "entropy",
    "mean_output_tokens": "completions/mean_length",
    "invalid_fraction": "sql/invalid_fraction",
    "mean_execution_credit": "sql/execution",
}


def read(path):
    return json.loads(path.read_bytes())


def load_steps(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError(f"Step log checksum mismatch for {path.name}")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if [row["step"] for row in rows] != list(range(1, 301)):
        raise ValueError("Expected one rollout group per step for 300 consecutive steps")
    for row in rows:
        if (row["sql/gold_unavailable_fraction"] not in (0, 1)
                or row["sql/execution"] not in (0, 0.25, 0.5, 0.75, 1)
                or not all(isfinite(row[key]) for key in METRICS.values())):
            raise ValueError(f"Invalid TRAIN metrics at step {row['step']}")
    return rows


def summarize(rows):
    return {
        "groups": len(rows),
        "execution_points": int(sum(4 * row["sql/execution"] for row in rows)),
        "mixed_execution_groups": sum(0 < row["sql/execution"] < 1 for row in rows),
        "groups_with_reward_variation": sum(row["reward_std"] > 0 for row in rows),
        **{name: round(fmean(row[key] for row in rows), 12) for name, key in METRICS.items()},
    }


def compare(reference, lower):
    """Keep only steps with a gold result in both matched logs."""
    pairs = zip(reference, lower, strict=True)
    matched = [(a, b) for a, b in pairs if not (a["sql/gold_unavailable_fraction"]
                                              or b["sql/gold_unavailable_fraction"])]
    credits = Counter((b["sql/execution"] > a["sql/execution"])
                      - (b["sql/execution"] < a["sql/execution"]) for a, b in matched)
    windows = {
        "all_matched": matched,
        "steps_1_to_150": [pair for pair in matched if pair[0]["step"] <= 150],
        "steps_151_to_300": [pair for pair in matched if pair[0]["step"] > 150],
    }
    return {
        "groups_excluded_from_both": len(reference) - len(matched),
        "paired_question_groups": {"lower_kl_higher": credits[1], "reference_higher": credits[-1],
                                   "tied": credits[0]},
        "all_steps": {"reference": summarize(reference), "lower_kl": summarize(lower)},
        "matched_steps": {name: {
            "reference": summarize([a for a, _ in rows]),
            "lower_kl": summarize([b for _, b in rows]),
        } for name, rows in windows.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lower_steps", type=Path, help="Private lower-KL run/steps.jsonl")
    args = parser.parse_args()
    reference, lower, receipt = read(REFERENCE), read(LOWER), read(RECEIPT)
    schedule = read(RESULTS / "phase6_base_grpo_verified_20261208.json")
    if (schedule["phase5_training_manifest_sha256"] != reference["training_manifest_sha256"]
            or schedule["matched_optimizer_question_schedule_sha256"]
            != lower["train_question_schedule_sha256"]):
        raise ValueError("The TRAIN schedules do not match")
    summary = compare(load_steps(REFERENCE_STEPS, reference["steps_sha256"]),
                      load_steps(args.lower_steps, lower["steps_sha256"]))
    if summary != receipt["comparison"]:
        raise ValueError("The replay did not reproduce the saved TRAIN comparison")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
