"""Restore a verified Phase 3 archive into a fresh checkout of the training source."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

from colab_restore_private import stream_digest, validated_members

REQUIRED_STATE = {
    "adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
    "rng_state.pth", "scaler.pt", "scheduler.pt", "trainer_state.json",
}
REQUIRED_RUN_FILES = {"config.json", "environment.json", "first_adapter_update.json"}
CONFIG_PATH = Path("configs/free_batch8_v2/sft_t4_resume.json")


def file_digest(path):
    with path.open("rb") as stream:
        return stream_digest(stream)


def checked_manifest(archive):
    members = validated_members(archive)
    manifest = json.loads(archive.read("checkpoint_manifest.json"))
    step = manifest["step"]
    if not isinstance(step, int) or step < 1 or manifest.get("final_test_accessed") is not False:
        raise ValueError("Invalid Phase 3 checkpoint manifest")
    prefix = f"checkpoints/checkpoint-{step}/"
    files = manifest["files"]
    saved_names = {member.filename for member in members if not member.is_dir()}
    if saved_names != set(files) | {"checkpoint_manifest.json"}:
        raise ValueError("Checkpoint member list differs from its manifest")
    if not REQUIRED_RUN_FILES | {prefix + name for name in REQUIRED_STATE} <= set(files):
        raise ValueError("The archive is missing required trainer state")
    if not any(name.startswith("sessions/") and name.endswith(".json") for name in files):
        raise ValueError("Training session accounting is missing")
    for name in files:
        parts = PurePosixPath(name).parts
        if not all(part.replace(".", "").replace("-", "").replace("_", "").isalnum() for part in parts):
            raise ValueError("Unexpected checkpoint member name")
        if not (len(parts) == 1 or name.startswith(prefix) or
                (len(parts) == 2 and parts[0] == "sessions" and name.endswith(".json"))):
            raise ValueError("A checkpoint ZIP must contain just one trainer checkpoint")
    state = json.loads(archive.read(prefix + "trainer_state.json"))
    if state.get("global_step") != step:
        raise ValueError("Trainer state and checkpoint name disagree")
    return manifest


def restore_checkpoint(archive_path, expected_sha256, config_path=CONFIG_PATH):
    if file_digest(archive_path) != expected_sha256.lower():
        raise ValueError("Checkpoint ZIP SHA-256 mismatch")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_config = dict(config)
    for key, expected in config["frozen_data_sha256"].items():
        expected_config[f"{key}_sha256"] = expected
    destination = Path(config["output"])
    if destination.exists():
        raise FileExistsError(f"Preserving existing run directory {destination}")

    with zipfile.ZipFile(archive_path) as archive:
        manifest = checked_manifest(archive)
        if json.loads(archive.read("config.json")) != expected_config:
            raise ValueError("Saved training config differs from the frozen config")
        environment = json.loads(archive.read("environment.json"))
        actual_source = {path.as_posix(): file_digest(path) for path in sorted(Path("src").rglob("*.py"))}
        if not actual_source or environment["source_sha256"] != actual_source:
            raise ValueError("Training source differs from the checkpoint source")
        if environment["git_commit"] != manifest["source_commit"]:
            raise ValueError("Checkpoint and environment commit disagree")

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".phase3-restore-", dir=destination.parent) as staging:
            staged = Path(staging) / "run"
            for name, checksum in manifest["files"].items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as member, target.open("xb") as output:
                    shutil.copyfileobj(member, output, length=8 * 1024**2)
                if file_digest(target) != checksum:
                    raise ValueError(f"SHA-256 mismatch for {name}")
            if destination.exists():
                raise FileExistsError(f"Preserving existing run directory {destination}")
            staged.rename(destination)

    checkpoint = destination / "checkpoints" / f"checkpoint-{manifest['step']}"
    return {
        "checkpoint": checkpoint.as_posix(),
        "step": manifest["step"],
        "checkpoint_sha256": expected_sha256.lower(),
        "source_commit": manifest["source_commit"],
        "final_test_accessed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True, help="SHA-256 recorded when the archive was exported")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    print(json.dumps(restore_checkpoint(args.archive, args.sha256, args.config), indent=2))


if __name__ == "__main__":
    main()
