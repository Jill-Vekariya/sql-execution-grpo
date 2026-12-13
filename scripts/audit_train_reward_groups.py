"""Reproduce the TRAIN reward-group counts using saved optimizer logs."""

import json
from collections import Counter
from pathlib import Path

from sqlrl.common import sha256


RUNS = {
    "sft_initialized": ("phase5_grpo_full", "20261207"),
    "base_initialized": ("phase6_base_grpo", "20261208"),
}


def load_groups(results, stem, date):
    verified = json.loads((results / f"{stem}_verified_{date}.json").read_bytes())
    steps = results / f"{stem}_steps_{date}.jsonl"
    if sha256(steps) != verified["steps_sha256"]:
        raise ValueError(f"Changed TRAIN log: {steps.name}")
    rows = [json.loads(line) for line in steps.read_bytes().splitlines()]
    if [row["step"] for row in rows] != list(range(1, 301)):
        raise ValueError("Expected 300 consecutive optimizer steps")
    return rows, verified


def classify(row):
    # Each optimizer step has four completions from one TRAIN question.
    if row["sql/gold_unavailable_fraction"] == 1:
        return "gold_unavailable"
    if row["reward_std"] == 0:
        return "tied_all_credited" if row["sql/execution"] == 1 else "tied_none_credited"
    if 0 < row["sql/execution"] < 1:
        return "mixed_execution"
    return "shaping_only"


def summarize(results):
    breakdown = {}
    for label, (stem, date) in RUNS.items():
        rows, verified = load_groups(results, stem, date)
        counts = Counter(classify(row) for row in rows)
        varied = counts["mixed_execution"] + counts["shaping_only"]
        if varied != verified["training"]["optimizer_steps_with_reward_variation"]:
            raise ValueError("Unexpected number of groups with different rewards")
        breakdown[label] = {
            "groups": len(rows),
            "groups_with_different_rewards": varied,
            "mixed_execution": counts["mixed_execution"],
            "shaping_only": counts["shaping_only"],
            "tied_all_credited": counts["tied_all_credited"],
            "tied_none_credited": counts["tied_none_credited"],
            "gold_unavailable": counts["gold_unavailable"],
            "steps_sha256": verified["steps_sha256"],
        }
    return breakdown


if __name__ == "__main__":
    print(json.dumps(summarize(Path("results")), indent=2))
