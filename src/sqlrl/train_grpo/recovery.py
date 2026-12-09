"""Restore a complete trainer checkpoint from a verified private backup."""
import json
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

from sqlrl.common import sha256, write_json


ORIGINAL_RUNNER_SHA256 = "9051e1453b518e7ca10bc76b2eaedbe1f7468e1c34b8459cc14db3dd9c5323b7"
RUNNER_SOURCE = "src/sqlrl/train_grpo/run.py"
RECOVERY_SOURCE = "src/sqlrl/train_grpo/recovery.py"
RECOVERY_MANIFEST = "checkpoint150_manifest.json"
CHECKPOINT = "run/checkpoints/checkpoint-150"
CHECKPOINT_FILES = (
    "adapter_config.json", "adapter_model.safetensors", "trainer_state.json",
    "optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state.pth",
)
RECOVERY_FILES = {
    "experiment_config.json", "training_database_hashes.json", "run/config.json",
    "run/environment.json", "run/cohort.json", "run/trainer_config.json",
    "run/steps.jsonl", "run/rewards.jsonl",
    *(f"{CHECKPOINT}/{name}" for name in CHECKPOINT_FILES),
}


def validate_origin(source, config, manifest, repo):
    previous_config = json.loads((source / "run/config.json").read_bytes())
    previous_runner = previous_config.pop("runner_source_sha256")
    current_config = {key: value for key, value in config.items() if key != "runner_source_sha256"}
    if previous_runner != ORIGINAL_RUNNER_SHA256 or previous_config != current_config:
        raise ValueError("Original GRPO configuration or runner differs")
    environment = json.loads((source / "run/environment.json").read_bytes())
    previous_sources = environment["source_sha256"].copy()
    if (environment["git_commit"] != manifest["run_source_commit"]
            or previous_sources.pop(RUNNER_SOURCE) != ORIGINAL_RUNNER_SHA256):
        raise ValueError("Original checkpoint source receipt differs")
    current_sources = {path.relative_to(repo).as_posix(): sha256(path)
                       for path in (repo / "src").rglob("*.py")
                       if path.relative_to(repo).as_posix() not in {RUNNER_SOURCE, RECOVERY_SOURCE}}
    if previous_sources != current_sources:
        raise ValueError("GRPO source files outside checkpoint recovery changed")


def restore_resume_archive(archive_path, expected_digest, output, config_path, config, *, repo=Path(".")):
    if output.exists():
        raise FileExistsError(output)
    if sha256(archive_path) != expected_digest:
        raise ValueError("Checkpoint archive digest differs")
    with tempfile.TemporaryDirectory(prefix=".grpo-resume-", dir=output.parent) as directory:
        source = Path(directory)
        with zipfile.ZipFile(archive_path) as archive:
            members = [item.filename for item in archive.infolist() if not item.is_dir()]
            if len(members) != len(RECOVERY_FILES) + 1 or set(members) != RECOVERY_FILES | {RECOVERY_MANIFEST}:
                raise ValueError("Unexpected GRPO checkpoint archive members")
            manifest = json.loads(archive.read(RECOVERY_MANIFEST))
            seconds = manifest["trainer_seconds_through_checkpoint_lower_bound"]
            if (manifest["trial"] != f"seed-{config['seed']}" or manifest["optimizer_step"] != 150
                    or manifest["final_test_accessed"] is not False or set(manifest["files"]) != RECOVERY_FILES
                    or not isinstance(seconds, (float, int)) or not math.isfinite(seconds) or seconds < 0):
                raise ValueError("Unexpected GRPO checkpoint receipt")
            for name in sorted(RECOVERY_FILES):
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as reader, path.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
                if sha256(path) != manifest["files"][name]:
                    raise ValueError(f"Checkpoint member digest differs: {name}")
        if sha256(config_path) != manifest["files"]["experiment_config.json"]:
            raise ValueError("Checkpoint experiment config differs")
        validate_origin(source, config, manifest, repo)
        state = json.loads((source / CHECKPOINT / "trainer_state.json").read_bytes())
        steps = (source / "run/steps.jsonl").read_bytes().splitlines()
        rewards = (source / "run/rewards.jsonl").read_bytes().splitlines()
        if (state["global_step"] != 150 or state["max_steps"] != config["max_steps"]
                or [json.loads(line)["step"] for line in steps] != list(range(1, 151))
                or [json.loads(line)["optimizer_step"] for line in rewards] != [
                    step for step in range(1, 151) for _ in range(config["num_generations"])
                ]):
            raise ValueError("Checkpoint and training log prefixes disagree")
        run = source / "run"
        (run / "config.json").rename(run / "initial_config.json")
        (run / "trainer_config.json").rename(run / "initial_trainer_config.json")
        write_json(run / "config.json", config)
        write_json(run / "resume_receipt.json", {**manifest, "archive_sha256": expected_digest})
        run.rename(output)
    return output / "checkpoints/checkpoint-150", seconds
