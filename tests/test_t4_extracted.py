"""Unit checks for manifest-anchored extracted recovery (no model, no GPU)."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from restore_t4_extracted import checked_files


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture(root):
    member = root / "checkpoints" / "checkpoint-20" / "optimizer.pt"
    member.parent.mkdir(parents=True)
    member.write_bytes(b"synthetic optimizer state")
    manifest = root / "checkpoint_manifest.json"
    content = json.dumps({"step":20, "files":{
        member.relative_to(root).as_posix():digest(member.read_bytes())
    }, "final_test_accessed":False}).encode()
    manifest.write_bytes(content)
    return member, manifest, digest(content)


def test_extracted_members_verified(tmp_path):
    member, manifest, sha = fixture(tmp_path)
    result, files = checked_files(tmp_path, manifest.name, sha)
    assert result["step"] == 20
    assert len(files) == 2
    assert member in files.values()


def test_extracted_tampering_detected(tmp_path):
    member, manifest, sha = fixture(tmp_path)
    member.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Member SHA-256 mismatch"):
        checked_files(tmp_path, manifest.name, sha)


def test_manifest_tampering_detected(tmp_path):
    member, manifest, sha = fixture(tmp_path)
    manifest.write_bytes(manifest.read_bytes()+b" ")
    with pytest.raises(ValueError, match="Original manifest SHA-256 mismatch"):
        checked_files(tmp_path, manifest.name, sha)


def test_missing_member_detected(tmp_path):
    member, manifest, sha = fixture(tmp_path)
    member.unlink()
    with pytest.raises(ValueError, match="Missing or unsafe member"):
        checked_files(tmp_path, manifest.name, sha)


def test_ambiguous_manifest_detected(tmp_path):
    member, manifest, sha = fixture(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / manifest.name).write_bytes(manifest.read_bytes())
    with pytest.raises(ValueError, match="Expected exactly one"):
        checked_files(tmp_path, manifest.name, sha)
