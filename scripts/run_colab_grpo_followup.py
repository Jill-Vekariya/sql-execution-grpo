"""Run one GRPO follow-up on a confirmed free T4 runtime."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile

from run_kaggle_grpo_full import (
    CONFIG, read_json, select_checkpoint, train, verified_phase5_run, verify_checkpoint_files,
)
from run_kaggle_grpo_smoke import starting_inputs
from sqlrl.common import sha256, write_json


TRIALS = {
    "without-valid-and-length": {"reward_profile": "without_valid_and_length"},
    "lower-kl": {"beta": 0.02},
    "seed-43": {"seed": 43},
    "seed-44": {"seed": 44},
    "counterfactual-reward": {"reward_profile": "counterfactual"},
}
PROVIDERS = {"colab": "Google Colab free T4", "kaggle": "Kaggle free T4"}


def training_inputs(config, manifest_path, expected_trial, expected_config_sha256, source_commit):
    manifest = read_json(manifest_path)
    result = manifest["result"]
    if (manifest["status"] != "complete" or manifest["kind"] != "training"
            or manifest["trial"] != expected_trial or manifest["run_source_commit"] != source_commit
            or manifest["config_sha256"] != expected_config_sha256
            or manifest["final_test_accessed"] is not False or manifest["cash_budget_usd"] != 0
            or result["cost_usd"] != 0 or result["optimizer_steps"] != config["max_steps"]
            or result["initialization"] != "sft"
            or result["starting_adapter_sha256"] != config["initial_adapter_sha256"]):
        raise ValueError("Unexpected follow-up training manifest")
    verify_checkpoint_files(config, manifest_path)
    return manifest_path.parent, manifest_path, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("training", "validation"))
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("--provider", choices=PROVIDERS, default="colab")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path,
                        help="Reuse cached TRAIN or VAL databases after checksum verification")
    parser.add_argument("--training-manifest", type=Path)
    parser.add_argument("--resume-archive", type=Path, help="Private step 150 trainer-state archive")
    parser.add_argument("--resume-archive-sha256")
    parser.add_argument("--free-runtime-confirmed", action="store_true",
                        help="Confirm a T4 allocation with no cash charges")
    args = parser.parse_args()
    if not args.free_runtime_confirmed:
        parser.error("Verify the free T4 allocation before running")
    if args.stage == "validation" and args.training_manifest is None:
        parser.error("--training-manifest is required for validation")
    if bool(args.resume_archive) != bool(args.resume_archive_sha256):
        parser.error("--resume-archive and --resume-archive-sha256 are required together")
    resume = None
    if args.resume_archive:
        if args.stage != "training" or not args.trial.startswith("seed-"):
            parser.error("Checkpoint recovery is available for the additional seed training runs")
        resume = (args.resume_archive.resolve(), args.resume_archive_sha256)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.work_dir is None:
        work = Path(tempfile.mkdtemp(prefix=f"sqlrl-{args.trial}-{args.stage}-"))
    else:
        work = args.work_dir.resolve()
        work.mkdir(parents=True, exist_ok=True)
    base_config = read_json(CONFIG)
    config = {**base_config, **TRIALS[args.trial],
              "profile": f"{args.provider}_free_t4_grpo_{args.trial}"}
    config_path = output / "experiment_config.json"
    write_json(config_path, config)
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    receipt = {
        "kind": args.stage, "trial": args.trial, "provider": PROVIDERS[args.provider],
        "run_source_commit": source_commit, "phase5_config_sha256": sha256(CONFIG),
        "config_sha256": sha256(config_path), "cash_budget_usd": 0, "final_test_accessed": False,
        "stage": "input_verification", "status": "failed", "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        expected = read_json(Path("results/phase4_reward_hardening_20261207.json"))
        if sha256("src/sqlrl/reward/__init__.py") != expected["reward_source_sha256"]:
            raise ValueError("The hardened Phase 4 executor reward source has changed")
        inputs = starting_inputs(config, args.inputs)
        if args.stage == "training":
            phase5_run = None
            if args.trial in ("without-valid-and-length", "lower-kl", "counterfactual-reward"):
                phase5_run, receipt["phase5_training_manifest_sha256"] = verified_phase5_run(
                    base_config, input_root=args.inputs
                )
            result = train(config, inputs, work, output, receipt, phase5_run,
                           config_path=config_path, match_sft=True, resume=resume)
        else:
            verified = training_inputs(config, args.training_manifest, args.trial,
                                       receipt["config_sha256"], source_commit)
            result = select_checkpoint(config, inputs, work, output, receipt, source_commit,
                                       verified_training=verified)
        receipt.update(result=result, stage="verification", status="complete")
    except Exception as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        receipt["files"] = {path.relative_to(output).as_posix(): sha256(path)
                            for path in sorted(output.rglob("*")) if path.is_file()}
        receipt["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "colab_grpo_manifest.json", receipt)
        print(json.dumps({key: value for key, value in receipt.items() if key != "files"}), flush=True)


if __name__ == "__main__":
    main()
