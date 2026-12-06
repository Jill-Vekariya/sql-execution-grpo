"""Generate Phase 3 VAL predictions on Kaggle from the verified v4 adapter."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


V4_MANIFEST = "05f7d76c5f2b2b2802836fed26a39fda0a0be583a64c86de7ad88a572844747f"
ADAPTER = "run/sft/adapter/adapter_model.safetensors"
ADAPTER_SHA256 = "49ce8740f4ce5490edaffeec4b517c361497fafcd0ae0c9e9d722bdfccbdff72"


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_inputs(input_root):
    matched = [path for path in input_root.rglob("phase3_output_manifest.json")
               if sha256(path) == V4_MANIFEST]
    if len(matched) != 1:
        raise ValueError("Attach the verified version 4 output of the training notebook")
    manifest, = matched
    root = manifest.parent
    records = read(manifest)
    if records["final_test_accessed"] is not False or records["files"][ADAPTER] != ADAPTER_SHA256:
        raise ValueError("Unexpected training manifest")
    for name in ("processed/val.jsonl", "processed/train_eligible.jsonl",
                 ADAPTER, "run/sft/adapter/adapter_config.json", "phase3_report.json"):
        if sha256(root / name) != records["files"][name]:
            raise ValueError("Changed version 4 input: " + name)
    config = read(Path("configs/free_batch8_v2/sft_t4_resume.json"))
    if any(records["files"]["processed/" + Path(config[key]).name] != digest
           for key, digest in config["frozen_data_sha256"].items()):
        raise ValueError("Frozen inputs differ from the training configuration")
    report = read(root / "phase3_report.json")
    if (report["optimizer_steps"], report["training_status"]["status"], report["adapter_sha256"]) != (
        807, "trained", ADAPTER_SHA256
    ):
        raise ValueError("Input is not the completed final-epoch adapter")
    return root


def main():
    root = check_inputs(Path("/kaggle/input"))
    output = Path("/kaggle/working/phase3_val")
    output.mkdir()
    receipt = {"stage": "sft_val_generation", "training_version": 4, "training_steps": 807,
               "training_manifest_sha256": V4_MANIFEST, "adapter_sha256": ADAPTER_SHA256,
               "final_test_accessed": False, "cost_usd": 0, "status": "failed"}
    try:
        Path("data/processed").symlink_to(root / "processed", target_is_directory=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(Path("src").resolve()),
               "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}
        def run(*command, **kwargs):
            return subprocess.run(command, env=env, check=True, text=True, **kwargs)

        gpu = run("nvidia-smi", "--id=0", "--query-gpu=name,memory.total",
                  "--format=csv,noheader,nounits", stdout=subprocess.PIPE).stdout.strip()
        name, memory = gpu.split(",")
        if "T4" not in name or int(memory) < 15000:
            raise RuntimeError("Expected a Tesla T4 with at least 15000 MiB")
        receipt["gpu"] = name
        receipt["visible_gpus"] = 1
        venv = Path("/kaggle/temp/sqlrl-val-venv")
        python = str(venv / "bin/python")
        run(sys.executable, "-m", "pip", "install", "--quiet", "uv==0.13.7")
        run("uv", "venv", "--python", "3.12", str(venv))
        run("uv", "pip", "sync", "--python", python, "requirements-free.lock",
            "--extra-index-url", "https://download.pytorch.org/whl/cu126",
            "--index-strategy", "unsafe-best-match")
        config = read(Path("configs/free_batch8_v2/sft_eval.json"))
        config.update(output=str(output / "sft_eval"),
                      adapter=str(root / ADAPTER.rsplit("/", 1)[0]),
                      generate_without_databases=True)
        config_path = output / "requested_generation_config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        started = time.monotonic()
        try:
            run(python, "scripts/run_batched_generation.py", "--config", str(config_path))
        finally:
            receipt["generation_gpu_hours"] = (time.monotonic() - started) / 3600
        run_dir = output / "sft_eval"
        prediction_path = run_dir / "predictions.jsonl"
        with prediction_path.open(encoding="utf-8") as stream:
            ids = [json.loads(line)["id"] for line in stream]
        with Path("data/manifests/val.jsonl").open(encoding="utf-8") as stream:
            expected_ids = [json.loads(line)["id"] for line in stream]
        if len(ids) != 2304 or ids != expected_ids or read(run_dir / "status.json")["status"] != "completed":
            raise ValueError("Generation did not cover the ordered frozen VAL cohort")
        receipt.update(status="generated", predictions=len(ids), predictions_sha256=sha256(prediction_path))
    finally:
        (output / "generation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
