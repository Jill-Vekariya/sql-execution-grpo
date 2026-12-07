import json
import random

import pytest

from sqlrl.common import sha256
from sqlrl.train_grpo import full_run_candidates


def test_full_grpo_candidates_use_frozen_train_and_local_seed(tmp_path):
    path = tmp_path / "train_eligible.jsonl"
    rows = [
        {"id": key, "dataset": dataset, "split": "train", "source_split": "train"}
        for key, dataset in (("spider:1", "spider"), ("bird:2", "bird"), ("bird:1", "bird"))
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = {"train_manifest_sha256": sha256(path), "seed": 42, "candidate_pool_size": 2}
    expected = random.Random(42).sample(sorted(rows, key=lambda row: row["id"]), 2)
    assert full_run_candidates(config, path) == expected
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="digest"):
        full_run_candidates(config, path)


def test_full_grpo_rejects_official_dev_even_with_matching_digest(tmp_path):
    path = tmp_path / "train_eligible.jsonl"
    path.write_text('{"id":"q","split":"train","source_split":"dev"}\n')
    config = {"train_manifest_sha256": sha256(path), "seed": 42, "candidate_pool_size": 1}
    with pytest.raises(PermissionError, match="Official dev"):
        full_run_candidates(config, path)
