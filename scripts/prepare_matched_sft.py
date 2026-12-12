"""Prepare a warm-start SFT control from the verified Phase 5 question order."""

import argparse
import json
from pathlib import Path

from run_kaggle_sft_val import check_inputs, V4_MANIFEST
from sqlrl.common import sha256, write_json
from sqlrl.data.guard import load_records


RECEIPT = Path("results/phase5_matched_control_inputs_20261212.json")
PROFILE = Path("configs/free_batch8_v2/sft_t4_resume.json")
GRPO = Path("configs/phase5_grpo_full.json")


def read(path):
    return json.loads(path.read_bytes())


def prepare(input_root, output, run):
    expected = read(RECEIPT)
    profile = read(PROFILE)
    grpo = read(GRPO)
    if (expected["status"] != "verified_matched_control_inputs"
            or expected["phase3_manifest_sha256"] != V4_MANIFEST
            or expected["training_examples"] != grpo["max_steps"]
            or expected["seed"] != grpo["seed"]
            or expected["final_test_accessed"] is not False):
        raise ValueError("The matched receipt differs from the reference training configuration")
    audit_path, = input_root.rglob("matched_control_input_receipt.json")
    observed = read(audit_path)
    if observed != {key: value for key, value in expected.items()
                    if key not in {"verified_after_download", "kaggle_version"}}:
        raise ValueError("Unexpected matched-control audit receipt")
    audit = audit_path.parent
    train = audit / "matched_train.jsonl"
    schedule_path = audit / "schedule.json"
    if (sha256(train) != expected["matched_train_sha256"]
            or sha256(schedule_path) != expected["schedule_sha256"]):
        raise ValueError("Matched TRAIN bytes or schedule changed")
    schedule = read(schedule_path)
    rows = load_records(train, expected_split="train")
    if [row["id"] for row in rows] != schedule or len(rows) != grpo["max_steps"]:
        raise ValueError("Matched examples do not follow the verified Phase 5 schedule")

    original = check_inputs(input_root)
    val = original / "processed/val.jsonl"
    adapter = original / "run/sft/adapter"
    profile.update(
        profile_id="sft_continuation_matched_to_grpo_seed42",
        train_data=str(train.resolve()), val_data=str(val.resolve()), output=str(run.resolve()),
        seed=grpo["seed"], epochs=1, gradient_accumulation_steps=1,
        learning_rate=grpo["learning_rate"], warmup_steps=0, weight_decay=0,
        checkpoint_steps=len(rows), train_sampling_strategy="sequential", eval_strategy="no",
        frozen_data_sha256={"train_data": sha256(train), "val_data": sha256(val)},
        starting_adapter={
            "directory": str(adapter.resolve()),
            "weights_sha256": sha256(adapter / "adapter_model.safetensors"),
            "config_sha256": sha256(adapter / "adapter_config.json"),
        },
        reference_schedule_sha256=expected["schedule_sha256"],
    )
    if profile["frozen_data_sha256"]["val_data"] != expected["val_sha256"]:
        raise ValueError("VAL differs from the reference GRPO evaluation input")
    if output.exists() or run.exists():
        raise ValueError("Use a new config and output directory for the matched control")
    write_json(output, profile)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = prepare(args.inputs, args.config, args.output)
    print(json.dumps({
        "status": "matched_sft_config_verified", "schedule_sha256": config["reference_schedule_sha256"],
        "config_sha256": sha256(args.config), "final_test_accessed": False,
    }), flush=True)


if __name__ == "__main__":
    main()
