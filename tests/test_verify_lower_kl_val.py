import importlib
import json
from pathlib import Path
import sys

import pytest

from sqlrl.common import sha256, write_json, write_jsonl
from sqlrl.eval.statistics import summarize


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("verify_lower_kl_val")


@pytest.fixture
def saved_val(tmp_path, monkeypatch, verifier):
    cohort = verifier.cohort(verifier.VAL)
    config_hash = sha256(ROOT / "configs/phase5_grpo_full.json")
    trial_root = tmp_path / "lower-kl"
    reference_root = tmp_path / "phase5"
    trial_root.mkdir()
    reference_root.mkdir()
    write_json(trial_root / "experiment_config.json", {"beta": 0.02})
    train = verifier.read(verifier.TRAIN)
    train["experiment_config_sha256"] = sha256(trial_root / "experiment_config.json")
    phase5 = verifier.read(verifier.PHASE5)

    def export(root, scores, training_hash, source, configuration, adapter_hashes):
        checkpoints = {}
        write_json(root / "validation_database_hashes.json", {"bird": {"fixture": "digest"}})
        for step, count in zip(verifier.STEPS, scores, strict=True):
            folder = root / f"checkpoint-{step}"
            outcomes = [
                {"id": qid, "dataset": dataset, "db_id": db, "correct": i < count,
                 "status": "ok", "valid": True, "latency_s": 0.1, "cost_usd": None}
                for i, (qid, dataset, db) in enumerate(cohort)
            ]
            predictions = folder / "generation/predictions.jsonl"
            per_question = folder / "evaluation/per_question.jsonl"
            write_jsonl(predictions, [{"id": row["id"], "answer": "private-output-fixture",
                                      "messages": [{"role": "user", "content": row["id"]}]} for row in outcomes])
            write_jsonl(per_question, outcomes)
            summary = summarize(outcomes)
            write_json(folder / "evaluation/summary.json", summary)
            write_json(folder / "generation_config.json",
                       {"seed": 42, "data": str(root / "val.jsonl"), "adapter": f"/inputs/checkpoint-{step}"})
            checkpoints[step] = {
                "correct": count, "summary": summary, "adapter_sha256": adapter_hashes[step],
                "predictions_sha256": sha256(predictions), "per_question_sha256": sha256(per_question),
                "generation_gpu_hours": 1.0, "generation_cost_usd": 0,
            }
        chosen = min(verifier.STEPS, key=lambda s: (-checkpoints[s]["correct"], int(s)))
        return {
            "kind": "validation", "status": "complete", "stage": "verification", "final_test_accessed": False,
            "cash_budget_usd": 0, "run_source_commit": source, "config_sha256": configuration,
            "result": {
                "selected_step": int(chosen), "selection_rule": verifier.RULE,
                "validation_questions": 2304, "validation_databases": 31,
                "training_manifest_sha256": training_hash, "checkpoint_results": checkpoints,
            },
            "files": {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob("*") if p.is_file()},
        }

    reference = export(
        reference_root, [1547, 1549], phase5["training_manifest_sha256"],
        phase5["run_source_commit"], config_hash,
        {s: phase5["validation"]["checkpoint_results"][s]["adapter_sha256"] for s in verifier.STEPS},
    )
    reference_path = reference_root / "phase5_full_validation_manifest.json"
    write_json(reference_path, reference | {"phase": 5})
    phase5["val_manifest_sha256"] = sha256(reference_path)
    phase5["validation"] = reference["result"]
    trial = export(
        trial_root, [1548, 1548], train["manifest_sha256"], train["run_source_commit"],
        train["experiment_config_sha256"], train["checkpoint_adapter_sha256_from_manifest"],
    )
    trial_path = trial_root / "colab_grpo_manifest.json"
    write_json(trial_path, trial | {
        "trial": "lower-kl", "provider": train["provider"], "phase5_config_sha256": config_hash,
        "started_utc": "2026-01-01T00:00:00+00:00", "completed_utc": "2026-01-01T02:10:00+00:00",
    })
    for name, content in (("PHASE5", phase5), ("TRAIN", train)):
        path = tmp_path / f"{name}.json"
        write_json(path, content)
        monkeypatch.setattr(verifier, name, path)
    return trial_path, reference_path


def test_full_saved_val_replay_selects_earlier_step_on_tie(verifier, saved_val):
    result = verifier.verify(*saved_val)
    assert result["selected_checkpoint"] == 150
    assert result["reference_selected_checkpoint"] == 300
    assert result["checkpoints"]["150"]["correct"] == result["checkpoints"]["300"]["correct"] == 1548
    paired = result["paired_selected_vs_reference"]
    assert (paired["wins"], paired["losses"], paired["ties"]) == (0, 1, 2303)
    assert paired["delta"] == -1 / 2304
    assert not result["generated_new_predictions_during_verification"]
    assert "private-output-fixture" not in json.dumps(result)


def test_rejects_changed_prediction_bytes(verifier, saved_val):
    trial, reference = saved_val
    prediction_file = trial.parent / "checkpoint-300/generation/predictions.jsonl"
    prediction_file.write_bytes(prediction_file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="VAL artifact checksum mismatch"):
        verifier.verify(trial, reference)


def test_rejects_invalid_tie_break_and_wrong_train_manifest(verifier, saved_val):
    trial, _ = saved_val
    manifest = verifier.read(trial)
    train = verifier.read(verifier.TRAIN)
    manifest["result"]["selected_step"] = 300
    with pytest.raises(ValueError, match="checkpoint selection"):
        verifier.verify_common(manifest, train["manifest_sha256"], train["run_source_commit"],
                               train["experiment_config_sha256"])
    manifest["result"]["selected_step"] = 150
    manifest["result"]["training_manifest_sha256"] = "different-training-run"
    with pytest.raises(ValueError, match="training link"):
        verifier.verify_common(manifest, train["manifest_sha256"], train["run_source_commit"],
                               train["experiment_config_sha256"])


def test_rejects_rehashed_export_with_changed_prompt(verifier, saved_val):
    trial, reference = saved_val
    manifest = verifier.read(trial)
    relative = "checkpoint-150/generation/predictions.jsonl"
    path = trial.parent / relative
    rows = verifier.records(path)
    rows[0]["messages"][0]["content"] = "different prompt"
    write_jsonl(path, rows)
    manifest["files"][relative] = sha256(path)
    manifest["result"]["checkpoint_results"]["150"]["predictions_sha256"] = sha256(path)
    write_json(trial, manifest)
    with pytest.raises(ValueError, match="settings or prompts differ"):
        verifier.verify(trial, reference)


def test_cli_preserves_an_existing_receipt(verifier, tmp_path, monkeypatch):
    output = tmp_path / "receipt.json"
    output.write_text("existing receipt", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["verify_lower_kl_val", "--validation-manifest", "unneeded",
                                     "--reference-manifest", "unneeded", "--output", str(output)])
    with pytest.raises(ValueError, match="new path"):
        verifier.main()
    assert output.read_text(encoding="utf-8") == "existing receipt"


@pytest.mark.parametrize("seed", (43, 44))
def test_fresh_seed_verifies_its_training_and_reproduces_val(verifier, saved_val, seed):
    seed_verifier = importlib.import_module("verify_grpo_seed_val")
    validation_path, reference_path = saved_val
    root = validation_path.parent.parent / f"train-{seed}"
    training_path = root / "colab_grpo_manifest.json"
    config = seed_verifier.read(seed_verifier.CONFIG) | {
        "seed": seed, "profile": f"kaggle_free_t4_grpo_seed-{seed}",
    }
    config_path = root / "experiment_config.json"
    write_json(config_path, config)
    adapters = {}
    for step in verifier.STEPS:
        folder = root / f"run/checkpoints/checkpoint-{step}"
        write_json(folder / "adapter_config.json", {"fixture": True})
        adapter = folder / "adapter_model.safetensors"
        adapter.write_bytes(f"fixture weight {seed} {step}".encode())
        adapters[step] = sha256(adapter)
    status = {
        "status": "training_verified", "initialization": "sft", "cost_usd": 0, "gpu_hours": 2.0,
        "starting_adapter_sha256": config["initial_adapter_sha256"], "checkpoint_step": 300,
        "optimizer_steps": 300, "generated_completions": 1200,
        "checkpoint_adapter_sha256": adapters["300"], "checkpoint_adapter_sha256_by_step": adapters,
    }
    write_json(root / "run/status.json", status)
    training = {
        "kind": "training", "trial": f"seed-{seed}", "status": "complete", "stage": "verification",
        "provider": seed_verifier.PROVIDER, "gpu": "Tesla T4", "cash_budget_usd": 0,
        "final_test_accessed": False, "run_source_commit": seed_verifier.SOURCE_COMMIT,
        "phase5_config_sha256": sha256(seed_verifier.CONFIG), "config_sha256": sha256(config_path),
        "result": status,
        "files": {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob("*") if p.is_file()},
    }
    write_json(training_path, training)
    val = verifier.read(validation_path)
    val.update(trial=training["trial"], config_sha256=training["config_sha256"])
    config_copy = validation_path.parent / "experiment_config.json"
    config_copy.write_bytes(config_path.read_bytes())
    val["files"][config_copy.name] = sha256(config_copy)
    val["result"]["training_manifest_sha256"] = sha256(training_path)
    for step in verifier.STEPS:
        folder = validation_path.parent / f"checkpoint-{step}/evaluation"
        summary = summarize(verifier.records(folder / "per_question.jsonl"), seed=seed)
        summary_path = folder / "summary.json"
        write_json(summary_path, summary)
        val["files"][summary_path.relative_to(validation_path.parent).as_posix()] = sha256(summary_path)
        val["result"]["checkpoint_results"][step].update(summary=summary, adapter_sha256=adapters[step])
    write_json(validation_path, val)

    receipt = seed_verifier.verify(training_path, validation_path, reference_path, seed=seed)
    assert receipt["seed"] == receipt["bootstrap"]["seed"] == seed
    assert receipt["selected_checkpoint"] == 150
    assert receipt["paired_selected_vs_reference"]["losses"] == 1
    assert receipt["training_manifest_sha256"] == sha256(training_path)

    adapter.write_bytes(b"changed")
    with pytest.raises(ValueError, match="TRAIN artifact checksum mismatch"):
        seed_verifier.verify(training_path, validation_path, reference_path, seed=seed)
