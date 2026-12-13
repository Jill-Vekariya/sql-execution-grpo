import importlib
import json
from pathlib import Path

import pytest

from sqlrl.common import sha256


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def saved_checkpoints(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    verifier = importlib.import_module("run_kaggle_grpo_full").verify_checkpoint_files
    config = {"checkpoint_steps": [150, 300]}
    manifest = {"files": {}, "result": {"checkpoint_adapter_sha256_by_step": {}}}
    for step in config["checkpoint_steps"]:
        checkpoint = tmp_path / "run" / "checkpoints" / f"checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        adapter = checkpoint / "adapter_model.safetensors"
        adapter.write_bytes(f"Test bytes for checkpoint {step}".encode())
        settings = checkpoint / "adapter_config.json"
        settings.write_text('{"r": 16}', encoding="utf-8")
        for path in (adapter, settings):
            manifest["files"][path.relative_to(tmp_path).as_posix()] = sha256(path)
        manifest["result"]["checkpoint_adapter_sha256_by_step"][str(step)] = sha256(adapter)
    path = tmp_path / "colab_grpo_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return verifier, config, path


def test_accepts_both_checkpoint_files_with_matching_digests(saved_checkpoints):
    verify, config, path = saved_checkpoints
    verify(config, path)


@pytest.mark.parametrize(("step", "filename"), [
    (150, "adapter_model.safetensors"),
    (300, "adapter_model.safetensors"),
    (300, "adapter_config.json"),
])
def test_rejects_modified_checkpoint_files(saved_checkpoints, step, filename):
    verify, config, path = saved_checkpoints
    target = path.parent / "run" / "checkpoints" / f"checkpoint-{step}" / filename
    target.write_bytes(b"Changed bytes")
    with pytest.raises(ValueError, match=f"Checkpoint bytes changed: .*/checkpoint-{step}/{filename}"):
        verify(config, path)


def test_rejects_conflicting_adapter_digest_in_manifest(saved_checkpoints):
    verify, config, path = saved_checkpoints
    data = json.loads(path.read_bytes())
    data["result"]["checkpoint_adapter_sha256_by_step"]["300"] = "0" * 64
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Checkpoint receipt mismatch: 300"):
        verify(config, path)
