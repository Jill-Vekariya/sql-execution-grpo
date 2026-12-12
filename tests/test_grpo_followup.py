import hashlib
import json
from types import SimpleNamespace
import zipfile

import pytest

from sqlrl.common import sha256
from sqlrl.reward import Reward
from sqlrl.train_grpo import run
from sqlrl.train_grpo.recovery import (
    CHECKPOINT, ORIGINAL_RUNNER_SHA256, RECOVERY_FILES, RECOVERY_MANIFEST,
    RUNNER_SOURCE, restore_resume_archive,
)


def test_grpo_ablation_retains_timeout_penalty_and_validity_metric(monkeypatch, tmp_path):
    results = iter([
        Reward(execution=1, valid=0.02, format=0.01),
        Reward(penalty=-0.05, flags=["output_length_limit"]),
        Reward(penalty=-0.05, flags=["timeout"]),
    ])
    monkeypatch.setattr(run, "score", lambda *_: next(results))
    metrics = {}
    reward = run.make_reward(tmp_path, ["q"], profile="without_valid_and_length")
    totals = reward(
        ["correct", "too long", "timeout"], ["q"] * 3, ["gold"] * 3, ["db"] * 3, [[1]] * 3,
        SimpleNamespace(global_step=0), metrics.__setitem__,
    )
    assert totals == [1.01, 0, -0.05]
    assert metrics["sql/invalid_fraction"] == 2 / 3
    assert metrics["sql/valid"] == 0


def test_counterfactual_reward_applies_only_the_matched_questions_alternate(monkeypatch, tmp_path):
    received = []

    def scorer(database, gold, answer, *, counterfactual_databases):
        received.append(counterfactual_databases)
        return Reward(execution=float(not counterfactual_databases))

    monkeypatch.setattr(run, "score_with_counterfactuals", scorer)
    alternate = tmp_path / "alternate.sqlite"
    reward = run.make_reward(tmp_path, profile="counterfactual", counterfactuals={"witness": (alternate,)})
    metrics = {}
    assert reward(
        ["same", "same"], ["witness", "other"], ["gold"] * 2, ["db"] * 2, [[1]] * 2,
        SimpleNamespace(global_step=0), metrics.__setitem__,
    ) == [0.0, 1.0]
    assert received == [(alternate,), ()]
    assert metrics["sql/execution"] == 0.5


@pytest.mark.parametrize("logged_steps", [150, 149])
def test_grpo_recovery_requires_the_complete_checkpoint_log_prefix(tmp_path, logged_steps):
    config_path = tmp_path / "experiment_config.json"
    config = {"seed": 43, "max_steps": 300, "num_generations": 4}
    config_path.write_text(json.dumps(config))
    encoded = {name: b"checkpoint data" for name in RECOVERY_FILES}
    encoded.update({
        "experiment_config.json": config_path.read_bytes(),
        "run/config.json": json.dumps({**config, "runner_source_sha256": ORIGINAL_RUNNER_SHA256}).encode(),
        "run/environment.json": json.dumps({
            "git_commit": "training-source", "source_sha256": {RUNNER_SOURCE: ORIGINAL_RUNNER_SHA256},
        }).encode(),
        f"{CHECKPOINT}/trainer_state.json": b'{"global_step": 150, "max_steps": 300}',
        "run/steps.jsonl": b"".join(f'{{"step": {step}}}\n'.encode() for step in range(1, logged_steps + 1)),
        "run/rewards.jsonl": b"".join(f'{{"optimizer_step": {step}}}\n'.encode()
                                     for step in range(1, 151) for _ in range(4)),
    })
    archive_path = tmp_path / "checkpoint.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name, data in encoded.items():
            archive.writestr(name, data)
        archive.writestr(RECOVERY_MANIFEST, json.dumps({
            "trial": "seed-43", "optimizer_step": 150, "final_test_accessed": False,
            "run_source_commit": "training-source", "trainer_seconds_through_checkpoint_lower_bound": 3200,
            "files": {name: hashlib.sha256(data).hexdigest() for name, data in encoded.items()},
        }))

    output = tmp_path / "run"
    current_config = {**config, "runner_source_sha256": "recovery-runner"}
    arguments = (archive_path, sha256(archive_path), output, config_path, current_config)
    if logged_steps == 149:
        with pytest.raises(ValueError, match="log prefixes disagree"):
            restore_resume_archive(*arguments, repo=tmp_path)
        assert not output.exists()
        return

    checkpoint, seconds = restore_resume_archive(*arguments, repo=tmp_path)
    assert seconds == 3200
    assert (checkpoint / "optimizer.pt").read_bytes() == b"checkpoint data"
    assert (output / "steps.jsonl").read_bytes() == encoded["run/steps.jsonl"]
    assert json.loads((output / "config.json").read_bytes()) == current_config
    assert (output / "initial_config.json").read_bytes() == encoded["run/config.json"]
