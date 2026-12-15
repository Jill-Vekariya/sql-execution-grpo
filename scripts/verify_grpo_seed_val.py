"""Verify one fresh Kaggle GRPO seed from saved TRAIN and VAL artifacts on CPU."""

import argparse
import json
from math import isfinite
from pathlib import Path

from sqlrl.common import sha256

from verify_lower_kl_val import ROOT, STEPS, read, require, verified_file, verify_followup


SOURCE_COMMIT = "56e0ece9502eb3a78fffd2bf1b6bc13440ad4523"
PROVIDER = "Kaggle free T4"
CONFIG = ROOT / "configs/phase5_grpo_full.json"


def verified_training(path, seed):
    trial = f"seed-{seed}"
    manifest = read(path)
    config = read(CONFIG)
    require(manifest["trial"] == trial and manifest["provider"] == PROVIDER
            and manifest["run_source_commit"] == SOURCE_COMMIT
            and manifest["phase5_config_sha256"] == sha256(CONFIG)
            and manifest["kind"] == "training" and manifest["status"] == "complete"
            and manifest["stage"] == "verification" and manifest["final_test_accessed"] is False
            and manifest["cash_budget_usd"] == 0 and "T4" in manifest["gpu"],
            "Expected a complete fresh Kaggle TRAIN run for the requested seed")
    config_path = verified_file(path, manifest, "experiment_config.json",
                                manifest["config_sha256"], label="TRAIN")
    require(read(config_path) == (config | {"seed": seed, "profile": f"kaggle_free_t4_grpo_{trial}"}),
            "The seed trial changed a frozen Phase 5 configuration field")

    status = manifest["result"]
    hours = status["gpu_hours"]
    steps = config["max_steps"]
    require(status == read(verified_file(path, manifest, "run/status.json", label="TRAIN"))
            and status["status"] == "training_verified" and status["initialization"] == "sft"
            and status["starting_adapter_sha256"] == config["initial_adapter_sha256"]
            and "resumed_from_optimizer_step" not in status
            and status["optimizer_steps"] == status["checkpoint_step"] == steps
            and status["generated_completions"] == steps * config["num_generations"]
            and status["cost_usd"] == 0 and isfinite(hours) and hours > 0,
            "TRAIN result disagrees with the frozen protocol or reuses an earlier checkpoint")
    adapters = status["checkpoint_adapter_sha256_by_step"]
    require(set(adapters) == set(STEPS) and status["checkpoint_adapter_sha256"] == adapters[str(steps)],
            "TRAIN checkpoint list disagrees with the frozen protocol")
    for step in STEPS:
        prefix = f"run/checkpoints/checkpoint-{step}"
        verified_file(path, manifest, f"{prefix}/adapter_model.safetensors", adapters[step], label="TRAIN")
        verified_file(path, manifest, f"{prefix}/adapter_config.json", label="TRAIN")
    return {
        "trial": trial, "provider": PROVIDER, "run_source_commit": SOURCE_COMMIT,
        "manifest_sha256": sha256(path), "experiment_config_sha256": sha256(config_path),
        "training_gpu_hours": hours, "checkpoint_adapter_sha256_from_manifest": adapters,
    }


def verify(training_path, validation_path, reference_path, *, seed):
    training = verified_training(training_path, seed)
    return verify_followup(validation_path, reference_path, training, phase=5, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(43, 44), required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new path for the verification receipt")
    receipt = verify(args.training_manifest, args.validation_manifest, args.reference_manifest, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
