"""Deterministic sampling for the full GRPO run."""
import random

from sqlrl.common import sha256
from sqlrl.data.guard import load_records


def full_run_candidates(config, train_data):
    if sha256(train_data) != config["train_manifest_sha256"]:
        raise ValueError("Frozen eligible TRAIN digest differs")
    rows = sorted(load_records(train_data, expected_split="train"), key=lambda row: row["id"])
    return random.Random(config["seed"]).sample(rows, config["candidate_pool_size"])
