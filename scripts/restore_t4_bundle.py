"""Restore the trainer state and frozen inputs from a verified recovery ZIP."""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

from colab_restore_private import validated_members
from restore_t4_checkpoint import CONFIG_PATH, checked_manifest, file_digest, restore_checkpoint


def copy_member(archive, name, target):
    with archive.open(name) as source, target.open("xb") as staged:
        shutil.copyfileobj(source, staged, length=8 * 1024**2)


def restore_bundle(bundle, expected_sha256):
    if file_digest(bundle) != expected_sha256.lower():
        raise ValueError("Recovery bundle SHA-256 mismatch")
    config = json.loads(CONFIG_PATH.read_bytes())
    if Path(config["output"]).exists():
        raise FileExistsError("Preserving the existing SFT run directory")

    inputs = {Path(config[key]): digest for key, digest in config["frozen_data_sha256"].items()}
    input_archive = "sqlrl-phase3-frozen-inputs.zip"
    with tempfile.TemporaryDirectory(prefix="phase3-recovery-") as temporary, ZipFile(bundle) as recovery:
        staging = Path(temporary)
        names = {member.filename for member in validated_members(recovery)}
        checkpoints = names - {input_archive}
        if input_archive not in names or len(checkpoints) != 1:
            raise ValueError("Expected one frozen-input ZIP and one trainer checkpoint ZIP")
        checkpoint_name, = checkpoints
        name_match = re.fullmatch(r"sqlrl-phase3-t4-step-([1-9][0-9]*).zip", checkpoint_name)
        if not name_match:
            raise ValueError("Unexpected trainer checkpoint filename")
        checkpoint = staging / checkpoint_name
        copy_member(recovery, checkpoint_name, checkpoint)
        with ZipFile(checkpoint) as trainer:
            if checked_manifest(trainer)["step"] != int(name_match.group(1)):
                raise ValueError("Recovery filename and trainer step disagree")

        with recovery.open(input_archive) as frozen_stream, ZipFile(frozen_stream) as frozen:
            names = {member.filename for member in validated_members(frozen)}
            expected_members = {path.as_posix(): digest for path, digest in inputs.items()}
            if names != set(expected_members) | {"frozen_input_manifest.json"}:
                raise ValueError("Frozen-input archive membership differs from the training configuration")
            manifest = json.loads(frozen.read("frozen_input_manifest.json"))
            if manifest.get("files") != expected_members or manifest.get("final_test_accessed") is not False:
                raise ValueError("Frozen-input manifest differs from the training configuration")
            for path, digest in inputs.items():
                if path.exists() and file_digest(path) != digest:
                    raise ValueError(f"Preserving different existing input {path}")
                copy_member(frozen, path.as_posix(), staging / path.name)
                if file_digest(staging / path.name) != digest:
                    raise ValueError(f"Frozen input SHA-256 mismatch for {path}")

        # The existing checkpoint restore checks source, configuration and every member.
        # Put staged inputs beside their targets so publication is atomic across filesystems.
        for path in inputs:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix=".phase3-input-", dir=path.parent) as directory:
                    staged = Path(directory) / path.name
                    shutil.copyfile(staging / path.name, staged)
                    staged.replace(path)
        return restore_checkpoint(checkpoint, file_digest(checkpoint))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--sha256", required=True, help="Verified checksum of the outer recovery ZIP")
    args = parser.parse_args()
    print(json.dumps(restore_bundle(args.bundle, args.sha256), indent=2))


if __name__ == "__main__":
    main()
