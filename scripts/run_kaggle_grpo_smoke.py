"""Restore verified inputs and launch the locked Phase 5 Kaggle smoke run."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from fetch_train import RangeReader
from sqlrl.common import sha256, write_json


SFT_MANIFEST_SHA256 = "05f7d76c5f2b2b2802836fed26a39fda0a0be583a64c86de7ad88a572844747f"


def starting_inputs(config, input_root=Path("/kaggle/input")):
    candidates = [p for p in input_root.rglob("phase3_output_manifest.json")
                  if sha256(p) == SFT_MANIFEST_SHA256]
    if len(candidates) != 1:
        raise ValueError("Attach the private version 4 SFT output")
    manifest_path = candidates[0]
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["final_test_accessed"] is not False:
        raise ValueError("Unexpected SFT input scope")
    root = manifest_path.parent
    for relative, expected in [
        ("run/sft/adapter/adapter_model.safetensors", config["initial_adapter_sha256"]),
        ("processed/train_eligible.jsonl", config["train_manifest_sha256"]),
        ("run/sft/adapter/adapter_config.json", manifest["files"]["run/sft/adapter/adapter_config.json"]),
    ]:
        if manifest["files"][relative] != expected or sha256(root / relative) != expected:
            raise ValueError("Changed SFT input: " + relative)
    return root


def prepare_databases(config, root):
    expected = json.loads(Path("results/data_audit.json").read_bytes())["sources"]["spider"]["database_sha256"]
    with zipfile.ZipFile(RangeReader(config["spider_archive_url"])) as archive:
        for name in config["database_ids"]:
            members = [p for p in archive.namelist()
                       if p.endswith(f"/database/{name}/{name}.sqlite") and "__MACOSX" not in p]
            if len(members) != 1:
                raise ValueError(f"Expected one original SQLite member for TRAIN database {name}")
            path = root / name / (name + ".sqlite")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(members[0]))
            if sha256(path) != expected[name]:
                raise ValueError(f"TRAIN SQLite hash differs: {name}")
            print(f"Verified public TRAIN snapshot {name}", flush=True)


def main():
    config_path = Path("configs/phase5_grpo_smoke.json")
    config = json.loads(config_path.read_bytes())
    work = Path("/kaggle/temp/sqlrl-grpo-runtime")
    work.mkdir()
    output = Path("/kaggle/working/sqlrl_grpo_smoke")
    output.mkdir()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(Path("src").resolve()),
           "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}

    def run(*args, **kwargs):
        return subprocess.run(args, env=env, check=True, text=True, **kwargs)

    receipt = {"phase": 5, "kind": "50_step_smoke", "cash_budget_usd": 0,
               "final_test_accessed": False, "status": "failed"}
    try:
        receipt["stage"] = "input_verification"
        root = starting_inputs(config)
        databases = work / "spider"
        prepare_databases(config, databases)
        receipt["stage"] = "environment_setup"
        gpu = run("nvidia-smi", "--id=0", "--query-gpu=name,memory.total",
                  "--format=csv,noheader,nounits", stdout=subprocess.PIPE).stdout.strip()
        name, memory = gpu.split(",")
        if "T4" not in name or int(memory) < 15000:
            raise RuntimeError("Expected one visible 15-GiB Tesla T4")
        receipt["gpu"] = name
        venv = work / "venv"
        python = str(venv / "bin/python")
        run(sys.executable, "-m", "pip", "install", "--quiet", "uv==0.13.7")
        run("uv", "venv", "--python", "3.12", str(venv))
        run("uv", "pip", "sync", "--python", python, "requirements-free.lock",
            "--extra-index-url", "https://download.pytorch.org/whl/cu126",
            "--index-strategy", "unsafe-best-match")
        receipt["stage"] = "training"
        run(python, "-m", "sqlrl.train_grpo.run", "--config", str(config_path),
            "--train-data", str(root / "processed/train_eligible.jsonl"),
            "--starting-adapter", str(root / "run/sft/adapter"), "--database-root", str(databases),
            "--output", str(output / "run"))
        receipt.update(status="complete", stage="verification",
                       result=json.loads((output / "run/status.json").read_bytes()))
    except Exception as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        receipt["files"] = {path.relative_to(output).as_posix(): sha256(path)
                            for path in sorted(output.rglob("*")) if path.is_file()}
        write_json(output / "grpo_smoke_manifest.json", receipt)
        print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
