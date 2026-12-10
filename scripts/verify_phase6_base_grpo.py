"""Verify a matched Phase 6 GRPO ablation from private provider artifacts."""
import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
from statistics import fmean

from sqlrl.common import sha256, write_json
from sqlrl.eval.statistics import paired_comparison, summarize
from sqlrl.train_grpo.run import phase5_schedule


def read(path):
    return json.loads(path.read_bytes())


def lora_checkpoint_settings(path):
    config = read(path)
    config.pop("base_model_name_or_path", None)
    # PEFT treats a list of target modules as a set.
    if isinstance(config.get("target_modules"), list):
        config["target_modules"] = sorted(config["target_modules"])
    return config


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def require(test, message):
    if not test:
        raise ValueError(message)


def verified_manifest(directory, phase, stage, commit, config_digest):
    paths = list(directory.rglob(f"phase{phase}_full_{stage}_manifest.json"))
    require(len(paths) == 1, f"Expected one Phase {phase} {stage} manifest")
    path, = paths
    manifest = read(path)
    root = path.parent
    require(manifest["phase"] == phase and manifest["kind"] == stage and manifest["status"] == "complete"
            and manifest["stage"] == "verification" and manifest["run_source_commit"] == commit
            and manifest["cash_budget_usd"] == 0 and manifest["final_test_accessed"] is False
            and manifest["config_sha256"] == config_digest, f"Unexpected Phase {phase} {stage} provenance")
    for name, expected in manifest["files"].items():
        local = root / name
        require(local.resolve().is_relative_to(root.resolve()), "Manifest path escapes output root")
        if local.name == "optimizer.pt" and not local.exists():
            continue
        require(sha256(local) == expected, f"Changed Phase {phase} {stage} artifact: {name}")
    return manifest, path


def tensor_hashes(path):
    # Safetensors may differ in header metadata even when parameter bytes match.
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), byteorder="little")
        require(0 < size <= 100_000_000, "Invalid safetensors header size")
        header = json.loads(stream.read(size))
        result, zero_b = {}, []
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            stream.seek(8 + size + start)
            data = stream.read(end - start)
            require(len(data) == end - start, f"Truncated tensor: {name}")
            result[name] = (entry["dtype"], entry["shape"], digest(data).hexdigest())
            if name.endswith(".lora_B.weight"):
                zero_b.append(not any(data))
    return result, bool(zero_b) and all(zero_b)


def comparison(reference, candidate, seed):
    groups = [row["dataset"] + ":" + row["db_id"] for row in candidate]
    first = [int(row["correct"]) for row in reference]
    second = [int(row["correct"]) for row in candidate]
    shared = [i for i, (a, b) in enumerate(zip(reference, candidate, strict=True))
              if a["status"] != "gold_error" and b["status"] != "gold_error"]
    return {
        "reference_correct": sum(first),
        "candidate_correct": sum(second),
        "all_val": paired_comparison(first, second, groups, seed=seed),
        "shared_gold_success_n": len(shared),
        "shared_gold_success": paired_comparison(
            [first[i] for i in shared], [second[i] for i in shared], [groups[i] for i in shared], seed=seed),
    }


def verify(args):
    config_path = Path("configs/phase5_grpo_full.json")
    config, config_digest = read(config_path), sha256(config_path)
    phase5 = read(Path("results/phase5_grpo_full_verified_20261207.json"))
    require(phase5["phase5_complete"] and phase5["cash_cost_usd"] == 0
            and not phase5["final_test_accessed"], "Phase 5 evidence is incomplete")
    train, train_path = verified_manifest(args.training, 6, "training", args.source, config_digest)
    val, val_path = verified_manifest(args.validation, 6, "validation", args.source, config_digest)
    train5, train5_path = verified_manifest(args.phase5_training, 5, "training",
                                            phase5["run_source_commit"], config_digest)
    val5, val5_path = verified_manifest(args.phase5_validation, 5, "validation",
                                        phase5["run_source_commit"], config_digest)
    require(sha256(train_path) == val["result"]["training_manifest_sha256"],
            "VAL did not use the verified base-initialized checkpoints")
    require(sha256(train5_path) == phase5["training_manifest_sha256"] == train["phase5_training_manifest_sha256"]
            and sha256(val5_path) == phase5["val_manifest_sha256"], "Unexpected Phase 5 artifacts")
    run, run5 = train_path.parent / "run", train5_path.parent / "run"
    training = train["result"]
    steps, group_size = config["max_steps"], config["num_generations"]
    require(training["initialization"] == "base" and training["status"] == "training_verified"
            and training["cost_usd"] == 0 and training["optimizer_steps"] == steps
            and training["model_adapter_updated"] and training["reference_adapter_unchanged"]
            and not training["validation_accessed"] and not training["final_test_accessed"],
            "Unexpected Phase 6 TRAIN result")
    for path in ("cohort.json",):
        require(read(run / path) == read(run5 / path), f"Phase 6 differs from Phase 5 in {path}")
    settings, settings5 = read(run / "config.json"), read(run5 / "config.json")
    require({k: v for k, v in settings.items() if k != "runner_source_sha256"}
            == {k: v for k, v in settings5.items() if k != "runner_source_sha256"}, "GRPO config drift")
    require(settings["phase4_reward_source_sha256"] == sha256("src/sqlrl/reward/__init__.py"),
            "Reward code differs from the recorded training source")
    trainer, trainer5 = read(run / "trainer_config.json"), read(run5 / "trainer_config.json")
    require({k: v for k, v in trainer.items() if k not in {"output_dir", "logging_dir", "run_name"}}
            == {k: v for k, v in trainer5.items() if k not in {"output_dir", "logging_dir", "run_name"}},
            "TRL trainer settings differ")
    for name, current, prev in (("training", train_path, train5_path), ("validation", val_path, val5_path)):
        file = f"{name}_database_hashes.json"
        require(read(current.parent / file) == read(prev.parent / file), f"{name} database hashes differ")
    trace, trace5 = run / "rewards.jsonl", run5 / "rewards.jsonl"
    schedule = phase5_schedule(trace, steps, group_size)
    require(schedule == phase5_schedule(trace5, steps, group_size), "Optimizer step question order differs")
    metrics = records(run / "steps.jsonl")
    rewards = records(trace)
    require([row["step"] for row in metrics] == list(range(1, steps + 1)), "Missing step metrics")
    for i, row in enumerate(metrics):
        require(all(value is None or type(value) in (int, float) for value in row.values()),
                "Public step metrics must be numeric")
        require(abs(row["reward"] - fmean(x["total"] for x in rewards[i*group_size:(i+1)*group_size])) < 1e-6,
                f"Step {i + 1} reward did not replay")

    initial = run / "initial_adapter/adapter_model.safetensors"
    require(sha256(initial) == training["starting_adapter_sha256"] != config["initial_adapter_sha256"],
            "Unexpected LoRA starting weights")
    initial_tensors, zero_b = tensor_hashes(initial)
    require(zero_b, "Fresh LoRA B matrices are nonzero")
    expected = [row["id"] for row in records(Path("data/manifests/val.jsonl"))]
    require(len(expected) == 2304 and len(set(expected)) == 2304, "VAL denominator changed")
    selected = {}
    candidates, references, comparisons = {}, {}, {}
    for step in config["checkpoint_steps"]:
        cp = run / f"checkpoints/checkpoint-{step}"
        adapter = cp / "adapter_model.safetensors"
        adapter5 = run5 / f"checkpoints/checkpoint-{step}/adapter_config.json"
        require(lora_checkpoint_settings(cp / "adapter_config.json") == lora_checkpoint_settings(adapter5),
                "LoRA checkpoint settings differ")
        require(tensor_hashes(cp / "ref/adapter_model.safetensors")[0] == initial_tensors,
                "Frozen reference changed after base initialization")
        folder = val_path.parent / f"checkpoint-{step}"
        folder5 = val5_path.parent / f"checkpoint-{step}"
        generation = read(folder / "generation_config.json")
        generation5 = read(folder5 / "generation_config.json")
        ignored = {"data", "train_data", "output", "adapter"}
        require({k: v for k, v in generation.items() if k not in ignored}
                == {k: v for k, v in generation5.items() if k not in ignored}, "VAL generation settings differ")
        row = val["result"]["checkpoint_results"][str(step)]
        row5 = val5["result"]["checkpoint_results"][str(step)]
        pred, pred5 = folder / "generation/predictions.jsonl", folder5 / "generation/predictions.jsonl"
        per, per5 = folder / "evaluation/per_question.jsonl", folder5 / "evaluation/per_question.jsonl"
        require(sha256(adapter) == training["checkpoint_adapter_sha256_by_step"][str(step)] == row["adapter_sha256"]
                and sha256(pred) == row["predictions_sha256"] and sha256(per) == row["per_question_sha256"]
                and sha256(pred5) == row5["predictions_sha256"] and sha256(per5) == row5["per_question_sha256"]
                and row["generation_cost_usd"] == 0, "VAL input or output digest differs")
        candidate, reference = records(per), records(per5)
        require(all([r["id"] for r in items] == expected for items in
                    (candidate, reference, records(pred), records(pred5))), "VAL question order differs")
        require(summarize(candidate, seed=config["seed"]) == row["summary"]
                and sum(x["correct"] for x in candidate) == row["correct"], "Phase 6 VAL score did not replay")
        selected[step] = row["correct"]
        candidates[step], references[step] = candidate, reference
        comparisons[str(step)] = comparison(reference, candidate, config["seed"])

    chosen = min(selected, key=lambda step: (-selected[step], step))
    chosen5 = phase5["selected_checkpoint"]
    require(chosen == val["result"]["selected_step"] and chosen5 == val5["result"]["selected_step"],
            "Incorrect checkpoint selected")
    return {
        "phase": 6, "ablation": "grpo_from_base", "status": "verified",
        "run_source_commit": args.source, "phase5_source_commit": phase5["run_source_commit"],
        "final_test_accessed": False, "seed": config["seed"], "optimizer_steps": steps,
        "matched_candidate_pool_size": config["candidate_pool_size"],
        "matched_train_cohort_sha256": sha256(run / "cohort.json"),
        "matched_optimizer_question_schedule_sha256": digest("\n".join(schedule).encode()).hexdigest(),
        "train_manifest_sha256": sha256(train_path), "val_manifest_sha256": sha256(val_path),
        "steps_sha256": sha256(run / "steps.jsonl"),
        "phase5_training_manifest_sha256": sha256(train5_path), "phase5_val_manifest_sha256": sha256(val5_path),
        "selected_checkpoint": chosen, "phase5_selected_checkpoint": chosen5,
        "training": training, "validation": val["result"],
        "matched_step_comparisons": comparisons,
        "selected_checkpoint_comparison": comparison(references[chosen5], candidates[chosen], config["seed"]),
        "training_gpu_hours": training["gpu_hours"],
        "val_generation_gpu_hours": sum(row["generation_gpu_hours"]
                                        for row in val["result"]["checkpoint_results"].values()),
        "cash_cost_usd": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    for name in ("training", "validation", "phase5-training", "phase5-validation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, verify(args))


if __name__ == "__main__":
    main()
