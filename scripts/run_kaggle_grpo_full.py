"""Run the frozen Phase 5 TRAIN job or the separate full-VAL checkpoint selection."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from fetch_train import RangeReader
from prepare_val_t4 import extract
from run_kaggle_grpo_smoke import starting_inputs
from sqlrl.common import sha256, write_json
from sqlrl.data.guard import load_records
from sqlrl.train_grpo import full_run_candidates


CONFIG = Path("configs/phase5_grpo_full.json")
SFT_EVAL = Path("configs/free_batch8_v2/sft_eval.json")


def read_json(path):
    return json.loads(path.read_bytes())


def training_archive_member(dataset, member, database):
    directory = {"spider": "database", "bird": "train_databases"}[dataset]
    return Path(member.filename).parts[-3:] == (directory, database, f"{database}.sqlite")


def restore_databases(config, rows, root):
    audit = read_json(Path("results/data_audit.json"))["sources"]
    verified = {}
    for dataset in ("spider", "bird"):
        ids = sorted({row["db_id"] for row in rows if row["dataset"] == dataset})
        if not ids:
            raise ValueError(f"Cohort has no {dataset} databases")
        targets = {name: root / dataset / name / (name + ".sqlite") for name in ids}
        hashes = {name: audit[dataset]["database_sha256"][name] for name in ids}
        source = RangeReader(config[f"{dataset}_archive_url"])
        # The pinned BIRD ZIP contains only official TRAIN databases. Buffer
        # that archive to reduce HTTP requests while inflating large members.
        stream = io.BufferedReader(source, buffer_size=32 * 1024**2) if dataset == "bird" else source
        with stream, zipfile.ZipFile(stream) as archive:
            extract(archive, targets, hashes,
                    member_matches=lambda member, name: training_archive_member(dataset, member, name))
        verified[dataset] = hashes
    return verified


def kaggle_environment(work):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(Path("src").resolve()),
           "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}

    def run(*args, **kwargs):
        return subprocess.run(args, env=env, check=True, text=True, **kwargs)

    gpu = run("nvidia-smi", "--id=0", "--query-gpu=name,memory.total",
              "--format=csv,noheader,nounits", stdout=subprocess.PIPE).stdout.strip()
    name, memory = gpu.split(",")
    if "T4" not in name or int(memory) < 15000:
        raise RuntimeError("Expected one visible Tesla T4 with at least 15000 MiB")
    venv = work / "venv"
    python = str(venv / "bin/python")
    run(sys.executable, "-m", "pip", "install", "--quiet", "uv==0.13.7")
    run("uv", "venv", "--python", "3.12", str(venv))
    run("uv", "pip", "sync", "--python", python, "requirements-free.lock",
        "--extra-index-url", "https://download.pytorch.org/whl/cu126",
        "--index-strategy", "unsafe-best-match")
    return run, python, name


def train(config, inputs, work, output, receipt, phase5_run=None, *, config_path=CONFIG, match_sft=False,
          resume=None):
    train_data = inputs / "processed/train_eligible.jsonl"
    rows = full_run_candidates(config, train_data)
    receipt["stage"] = "training_database_verification"
    databases = work / "databases"
    hashes = restore_databases(config, rows, databases)
    write_json(output / "training_database_hashes.json", hashes)
    counterfactual_args = []
    if config.get("reward_profile") == "counterfactual":
        from prepare_training_counterfactuals import prepare
        receipt["stage"] = "counterfactual_verification"
        manifest = prepare(databases, output / "counterfactuals")
        receipt["counterfactual_manifest_sha256"] = sha256(manifest)
        counterfactual_args = ["--counterfactual-manifest", str(manifest)]
    receipt["stage"] = "environment_setup"
    run, python, receipt["gpu"] = kaggle_environment(work)
    receipt["stage"] = "training"
    reference_option = "--matched-sft-run" if match_sft else "--phase5-run"
    resume_options = ["--resume-archive", str(resume[0]), "--resume-archive-sha256", resume[1]] if resume else []
    run(python, "-m", "sqlrl.train_grpo.run", "--config", str(config_path),
        "--train-data", str(train_data), "--starting-adapter", str(inputs / "run/sft/adapter"),
        "--database-root", str(databases), "--output", str(output / "run"),
        *([reference_option, str(phase5_run)] if phase5_run is not None else []),
        *resume_options, *counterfactual_args)
    return read_json(output / "run/status.json")


def training_artifact(config, expected_commit, *, phase=5, input_root=Path("/kaggle/input")):
    manifests = list(input_root.rglob(f"phase{phase}_full_training_manifest.json"))
    if len(manifests) != 1:
        raise ValueError(f"Attach exactly one successful private Phase {phase} training version")
    manifest_path, = manifests
    manifest = read_json(manifest_path)
    source = manifest_path.parent
    status = manifest["result"]
    if (manifest["status"] != "complete" or manifest["run_source_commit"] != expected_commit
            or manifest["config_sha256"] != sha256(CONFIG) or manifest["final_test_accessed"]
            or status["optimizer_steps"] != config["max_steps"]):
        raise ValueError(f"Unexpected Phase {phase} training artifact")
    if phase == 5 and status["starting_adapter_sha256"] != config["initial_adapter_sha256"]:
        raise ValueError("Unexpected Phase 5 SFT starting adapter")
    if phase == 6 and (status["initialization"] != "base"
                       or status["starting_adapter_sha256"] == config["initial_adapter_sha256"]
                       or status["starting_adapter_sha256"] != manifest["files"]["run/initial_adapter/adapter_model.safetensors"]):
        raise ValueError("Unexpected Phase 6 base initialization")
    verify_checkpoint_files(config, manifest_path)
    return source, manifest_path, status


def verify_checkpoint_files(config, manifest_path):
    manifest = read_json(manifest_path)
    source = manifest_path.parent
    status = manifest["result"]
    for step in config["checkpoint_steps"]:
        prefix = f"run/checkpoints/checkpoint-{step}"
        adapter_file = f"{prefix}/adapter_model.safetensors"
        if manifest["files"][adapter_file] != status["checkpoint_adapter_sha256_by_step"][str(step)]:
            raise ValueError(f"Checkpoint receipt mismatch: {step}")
        for relative in (adapter_file, f"{prefix}/adapter_config.json"):
            if sha256(source / relative) != manifest["files"][relative]:
                raise ValueError(f"Checkpoint bytes changed: {relative}")


def select_checkpoint(config, inputs, work, output, receipt, training_commit, *, verified_training=None):
    receipt["stage"] = "training_artifact_verification"
    trained, manifest, status = verified_training or training_artifact(
        config, training_commit, phase=receipt["phase"]
    )
    receipt["stage"] = "validation_database_verification"
    val_data = inputs / "processed/val.jsonl"
    if sha256(val_data) != config["val_sha256"]:
        raise ValueError("Frozen VAL bytes changed")
    rows = load_records(val_data, expected_split="val")
    expected_ids = [row["id"] for row in rows]
    databases = work / "databases"
    hashes = restore_databases(config, rows, databases)
    if len(rows) != 2304 or sum(map(len, hashes.values())) != 31:
        raise ValueError("Expected the complete frozen VAL split")
    Path("data/databases").symlink_to(databases, target_is_directory=True)
    write_json(output / "validation_database_hashes.json", hashes)
    receipt["stage"] = "environment_setup"
    run, python, receipt["gpu"] = kaggle_environment(work)
    results = {}
    for step in config["checkpoint_steps"]:
        receipt["stage"] = f"validation_checkpoint_{step}"
        folder = output / f"checkpoint-{step}"
        folder.mkdir()
        generated = folder / "generation"
        evaluated = folder / "evaluation"
        settings = read_json(SFT_EVAL)
        settings.update(data=str(val_data), train_data=str(inputs / "processed/train_eligible.jsonl"),
                        output=str(generated),
                        adapter=str(trained / f"run/checkpoints/checkpoint-{step}"),
                        generate_without_databases=False)
        generation_config = folder / "generation_config.json"
        write_json(generation_config, settings)
        start = time.monotonic()
        run(python, "scripts/run_batched_generation.py", "--config", str(generation_config))
        gpu_hours = (time.monotonic() - start) / 3600
        predictions = generated / "predictions.jsonl"
        with predictions.open(encoding="utf-8") as stream:
            if [json.loads(line)["id"] for line in stream] != expected_ids:
                raise ValueError("Prediction order differs from frozen VAL")
        run(python, "-m", "sqlrl.eval.run", "--data", str(val_data), "--predictions", str(predictions),
            "--output", str(evaluated), "--seed", str(config["seed"]))
        with (evaluated / "per_question.jsonl").open(encoding="utf-8") as stream:
            correct = sum(json.loads(line)["correct"] for line in stream)
        results[str(step)] = {
            "correct": correct, "summary": read_json(evaluated / "summary.json"),
            "predictions_sha256": sha256(predictions), "adapter_sha256":
                status["checkpoint_adapter_sha256_by_step"][str(step)],
            "per_question_sha256": sha256(evaluated / "per_question.jsonl"),
            "generation_gpu_hours": gpu_hours, "generation_cost_usd": 0,
        }
        write_json(output / "checkpoint_validation_progress.json", results)
    selected = min(config["checkpoint_steps"], key=lambda step: (-results[str(step)]["correct"], step))
    return {"selected_step": selected, "selection_rule": "VAL correct count, ties to earlier checkpoint",
            "validation_questions": len(rows), "validation_databases": sum(map(len, hashes.values())),
            "training_manifest_sha256": sha256(manifest), "checkpoint_results": results}


def verified_phase5_run(config, input_root=Path("/kaggle/input")):
    verified = read_json(Path("results/phase5_grpo_full_verified_20261207.json"))
    if not verified["phase5_complete"] or verified["final_test_accessed"] or verified["cash_cost_usd"] != 0:
        raise ValueError("Phase 5 must be verified before Phase 6")
    manifests = list(input_root.rglob("phase5_full_training_manifest.json"))
    if len(manifests) != 1 or sha256(manifests[0]) != verified["training_manifest_sha256"]:
        raise ValueError("Phase 5 TRAIN receipt differs from the published evidence")
    manifest_path, = manifests
    root = manifest_path.parent
    manifest = read_json(manifest_path)
    if (manifest["run_source_commit"] != verified["run_source_commit"]
            or manifest["config_sha256"] != sha256(CONFIG)
            or manifest["result"]["optimizer_steps"] != config["max_steps"]):
        raise ValueError("Unexpected Phase 5 schedule source")
    for relative in ("run/cohort.json", "run/rewards.jsonl"):
        if sha256(root / relative) != manifest["files"][relative]:
            raise ValueError(f"Phase 5 TRAIN schedule input differs: {relative}")
    return root / "run", sha256(manifest_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("training", "validation"))
    parser.add_argument("--training-commit")
    parser.add_argument("--base", action="store_true", help="Run the Phase 6 base-initialized ablation")
    args = parser.parse_args()
    if args.stage == "validation" and not args.training_commit:
        parser.error("--training-commit is required for validation")
    config = read_json(CONFIG)
    phase = 6 if args.base else 5
    work = Path(f"/kaggle/temp/sqlrl-grpo-phase{phase}-{args.stage}")
    work.mkdir()
    output = Path(f"/kaggle/working/sqlrl_grpo_{'full' if phase == 5 else 'phase6'}_{args.stage}")
    output.mkdir()
    receipt = {"phase": phase, "kind": args.stage, "stage": "input_verification", "status": "failed",
               "cash_budget_usd": 0, "final_test_accessed": False, "config_sha256": sha256(CONFIG),
               "run_source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    try:
        inputs = starting_inputs(config)
        if args.stage == "training":
            phase5_run = None
            if args.base:
                phase5_run, receipt["phase5_training_manifest_sha256"] = verified_phase5_run(config)
            result = train(config, inputs, work, output, receipt, phase5_run)
        else:
            result = select_checkpoint(config, inputs, work, output, receipt, args.training_commit)
        receipt.update(result=result, stage="verification", status="complete")
    except Exception as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        receipt["files"] = {path.relative_to(output).as_posix(): sha256(path)
                            for path in sorted(output.rglob("*")) if path.is_file()}
        write_json(output / f"phase{phase}_full_{args.stage}_manifest.json", receipt)
        print(json.dumps({key: value for key, value in receipt.items() if key != "files"}), flush=True)


if __name__ == "__main__":
    main()
