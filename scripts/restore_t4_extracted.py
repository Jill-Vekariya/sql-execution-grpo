"""Restore the approved step-20 recovery after Kaggle recursively extracts it."""
import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
from restore_t4_checkpoint import file_digest
from restore_t4_bundle import restore_bundle

CHECKPOINT_MANIFEST = "ec3be166d7e4f7515afa69436376a163831ad9dfb824673f0cee37560fa218d7"
FROZEN_MANIFEST = "aa1990736fbc558b5ab2f2e791a2a0ca1b1c6bb534dcf2d2682e31d1224efc91"

def checked_files(root, name, digest):
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name}, found {len(matches)}")
    manifest_path = matches[0]
    if file_digest(manifest_path) != digest:
        raise ValueError(f"Original manifest SHA-256 mismatch: {name}")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("final_test_accessed") is not False:
        raise ValueError("Final test seal not confirmed")
    base = manifest_path.parent
    files = {name: manifest_path}
    for relative, expected in manifest["files"].items():
        path = base / relative
        if not path.resolve().is_relative_to(base.resolve()) or not path.is_file():
            raise ValueError(f"Missing or unsafe member: {relative}")
        if file_digest(path) != expected:
            raise ValueError(f"Member SHA-256 mismatch: {relative}")
        files[relative] = path
    return manifest, files

def restore_extracted(root):
    checkpoint, members = checked_files(root, "checkpoint_manifest.json", CHECKPOINT_MANIFEST)
    frozen, inputs = checked_files(root, "frozen_input_manifest.json", FROZEN_MANIFEST)
    if checkpoint["step"] != 20:
        raise ValueError("Expected step 20")
    with tempfile.TemporaryDirectory(prefix="verified-extracted-") as tmp:
        tmp = Path(tmp)
        archives = []
        for name, files in [
            ("sqlrl-phase3-t4-step-20.zip", members),
            ("sqlrl-phase3-frozen-inputs.zip", inputs),
        ]:
            archive = tmp / name
            with ZipFile(archive, "w", compression=ZIP_STORED) as out:
                for relative, path in files.items():
                    out.write(path, relative)
            archives.append(archive)
        bundle = tmp / "verified-repacked.zip"
        with ZipFile(bundle, "w", compression=ZIP_STORED) as out:
            for archive in archives:
                out.write(archive, archive.name)
        receipt = restore_bundle(bundle, file_digest(bundle))
        receipt.update({
            "recovery_mode": "extracted_members_verified_against_original_manifests",
            "original_checkpoint_manifest_sha256": CHECKPOINT_MANIFEST,
            "original_frozen_manifest_sha256": FROZEN_MANIFEST,
            "repacked_archive_not_original_zip": True,
        })
        return receipt

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(restore_extracted(args.root), indent=2))
