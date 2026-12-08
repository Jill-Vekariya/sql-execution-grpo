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



def test_phase6_frozen_cohort_retains_phase5_gold_exclusions(tmp_path, monkeypatch):
    from sqlrl.train_grpo import run

    monkeypatch.chdir(tmp_path)
    db = tmp_path / "db/spider/sample/sample.sqlite"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"database")
    audit = {"sources": {"spider": {"database_sha256": {"sample": sha256(db)}}}}
    audit_path = tmp_path / "results/data_audit.json"
    audit_path.parent.mkdir()
    audit_path.write_text(json.dumps(audit))
    samples = [{"dataset": "spider", "db_id": "sample", "id": key, "sql": "SELECT 1"}
               for key in ("spider:a", "spider:b", "spider:c")]
    monkeypatch.setattr(run, "full_run_candidates", lambda *_: samples)
    monkeypatch.setattr(run, "messages", lambda _: [])
    monkeypatch.setattr(run, "count_chat_tokens", lambda *_, **__: 1)

    def unexpected_gold_query(*_):
        pytest.fail("Frozen cohort selection should reuse the recorded exclusions")

    monkeypatch.setattr(run, "execute", unexpected_gold_query)
    reference = {"database_sha256": {"spider/sample": sha256(db)},
                 "excluded": [{"question_id": "spider:b", "reason": "gold_timeout"}],
                 "ordered_training_ids": ["spider:a", "spider:c"]}
    config = {"max_steps": 2, "max_prompt_tokens": 10}
    selected, cohort = run.full_run_rows(config, None, tmp_path / "db", None, frozen_cohort=reference)
    assert [row["question_id"] for row in selected] == reference["ordered_training_ids"]
    assert cohort == reference
    reference["ordered_training_ids"].reverse()
    with pytest.raises(ValueError, match="verified Phase 5 cohort"):
        run.full_run_rows(config, None, tmp_path / "db", None, frozen_cohort=reference)


def test_phase6_rollout_schedule_matches_each_phase5_group(tmp_path):
    from types import SimpleNamespace

    from sqlrl.train_grpo.run import make_reward, phase5_schedule

    trace = tmp_path / "rewards.jsonl"
    rows = [{"optimizer_step": step, "question_id": key}
            for step, key in ((1, "spider:a"), (2, "bird:b")) for _ in range(4)]
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    schedule = phase5_schedule(trace, 2, 4)
    assert schedule == ["spider:a", "bird:b"]
    reward = make_reward(tmp_path, schedule)
    with pytest.raises(ValueError, match="at step 2"):
        reward(None, ["spider:a"] * 4, None, None, None,
               SimpleNamespace(global_step=1), None)
    rows[-1]["question_id"] = "spider:a"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="multiple questions"):
        phase5_schedule(trace, 2, 4)
