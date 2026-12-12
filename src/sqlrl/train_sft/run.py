"""LoRA SFT using TRL's verified prompt-completion API.

The final epoch is the preregistered SFT baseline. Validation loss is logged;
it is never presented as execution accuracy. No final-test loader exists here.
"""
import argparse
import gc
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlrl.common import seed_everything, sha256, start_run, resume_run, write_json
from sqlrl.data.guard import load_records
from sqlrl.eval.prompts import messages, count_chat_tokens


def prepare_fp16_trainables(model, fp32):
    # TRL 1.17.1 casts trainable 4-bit PEFT parameters to BF16. FP16
    # GradScaler on a T4 needs FP32 trainable weights and gradients.
    trainables = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainables:
        raise ValueError("The trainer has no trainable adapter parameters")
    for _, param in trainables:
        if param.dtype != fp32:
            param.data = param.data.to(fp32)
    return trainables


def verify_frozen_data(config):
    expected = config.get("frozen_data_sha256")
    if expected is None:
        return False
    keys = {"train_data", "val_data"}
    if expected.keys() != keys or any(sha256(config[key]) != expected[key] for key in keys):
        raise ValueError("TRAIN or VAL bytes differ from the frozen SFT inputs")
    return True


def verified_starting_adapter(config):
    starting = config.get("starting_adapter")
    if starting is None:
        return None
    directory = Path(starting["directory"])
    for file, key in (("adapter_config.json", "config_sha256"),
                      ("adapter_model.safetensors", "weights_sha256")):
        if sha256(directory / file) != starting[key]:
            raise ValueError(f"Starting SFT adapter differs: {file}")
    return directory


def train(config, directory, *, resume_from_checkpoint=None, session_seconds=None):
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("No NVIDIA CUDA runtime detected; Qwen SFT was not started and no adapter exists")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; full Qwen SFT was not started")
    if torch.cuda.device_count()!=1:
        raise RuntimeError("This configuration is for one CUDA GPU; expose one device with CUDA_VISIBLE_DEVICES")
    if not config.get("revision"):
        raise RuntimeError("Model revision must be an immutable Hub commit")
    frozen_inputs = verify_frozen_data(config)
    starting_adapter = verified_starting_adapter(config)
    if starting_adapter is not None and not frozen_inputs:
        raise ValueError("Warm-start SFT requires frozen input hashes")
    rows = load_records(config["train_data"], expected_split="train")
    validation = load_records(config["val_data"], expected_split="val")
    if {(r["dataset"],r["db_id"]) for r in rows} & {(r["dataset"],r["db_id"]) for r in validation}:
        raise ValueError("Training/validation databases overlap")
    if any(not row.get("schema") for row in rows + validation):
        raise RuntimeError("The declared corpus requires schemas for all TRAIN and VAL records")
    # Optimization reads prompt/response text. A frozen JSONL already carries
    # the verified schemas and labels. Execution evaluation still requires SQLite.
    if not frozen_inputs and any(not Path(row["db_path"]).is_file() for row in rows + validation):
        raise RuntimeError("The declared corpus is incomplete; refusing silent training-data changes")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    seed_everything(config["seed"])
    excluded = []

    def convert(records):
        converted = []
        for row in records:
            prompt = messages(row)
            completion = [{"role":"assistant", "content":"```sql\n" + row["sql"] + "\n```"}]
            length = count_chat_tokens(tokenizer,prompt+completion)
            if length > config["max_length"]:
                excluded.append({"id":row["id"], "split":row["split"], "tokens":length, "reason":"context_limit"})
                continue
            converted.append({"prompt":prompt, "completion":completion})
        if not converted:
            raise ValueError("No examples fit the context budget")
        return Dataset.from_list(converted)

    train_dataset, val_dataset = convert(rows), convert(validation)
    if frozen_inputs and excluded:
        raise ValueError("Frozen SFT inputs must all fit the original context budget")
    write_json(directory / "preprocessing.json", {"train_examples":len(train_dataset), "val_examples":len(val_dataset), "excluded":excluded})
    from sqlrl.model_loading import model_kwargs
    model = AutoModelForCausalLM.from_pretrained(config["model"], revision=config["revision"], attn_implementation="sdpa", **model_kwargs(config, training=True))
    if config.get("quantization") == "nf4":
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant":False})
    model.config.use_cache = False
    if starting_adapter is None:
        lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                          target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    else:
        model = PeftModel.from_pretrained(model, starting_adapter, is_trainable=True)
        lora = None
    args = SFTConfig(
        output_dir=str(directory / "checkpoints"), num_train_epochs=config["epochs"],
        learning_rate=config["learning_rate"], per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=config["gradient_accumulation_steps"],
        warmup_steps=config.get("warmup_steps", 20),
        weight_decay=config.get("weight_decay", 0.01), max_length=config["max_length"],
        train_sampling_strategy=config.get("train_sampling_strategy", "random"),
        completion_only_loss=True, packing=False, bf16=config.get("precision", "bf16") == "bf16",
        fp16=config.get("precision", "bf16") == "fp16", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False}, optim="adamw_torch",
        seed=config["seed"], data_seed=config["seed"], logging_steps=10, logging_first_step=True,
        save_strategy="steps", save_steps=config.get("checkpoint_steps",100), save_total_limit=2,
        eval_strategy=config.get("eval_strategy", "steps"), eval_steps=100,
        report_to="none", load_best_model_at_end=False,
    )

    class JsonLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            with (directory / "training_metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(logs or {}, step=state.global_step)) + "\n")

    trainer = SFTTrainer(model=model, args=args, train_dataset=train_dataset,
                         eval_dataset=val_dataset, processing_class=tokenizer, peft_config=lora,
                         callbacks=[JsonLog()])
    if starting_adapter is not None and len(trainer.train_dataset) != len(rows):
        raise ValueError("The trainer dropped matched TRAIN examples")
    trainables = prepare_fp16_trainables(trainer.model, torch.float32) if args.fp16 else [
        (name, param) for name, param in trainer.model.named_parameters() if param.requires_grad
    ]
    write_json(directory / "precision.json", {
        "gpu": torch.cuda.get_device_name(0), "fp16": args.fp16, "bf16": args.bf16,
        "trainable_parameters": sum(param.numel() for _, param in trainables),
        "trainable_dtypes": sorted({str(param.dtype) for _, param in trainables}),
    })

    sessions = directory / "sessions"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    session = sessions / f"{stamp}.json"
    proof_file = directory / "first_adapter_update.json"
    probe = next(param for name, param in trainables if ".lora_B." in name)
    baseline = None if proof_file.exists() else probe.detach().cpu().clone()
    started = time.monotonic()

    def record_session(state, status):
        write_json(session, {
            "status": status, "step": state.global_step, "planned_steps": state.max_steps,
            "elapsed_s": time.monotonic() - started, "session_limit_s": session_seconds,
            "resume_checkpoint": resume_from_checkpoint,
        })

    class SessionProgress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            record_session(state, "running")

        def on_step_end(self, args, state, control, **kwargs):
            if not proof_file.exists() and not trainer.accelerator.optimizer_step_was_skipped:
                if not torch.equal(baseline, probe.detach().cpu()):
                    write_json(proof_file, {
                        "step": state.global_step, "planned_steps": state.max_steps,
                        "optimizer_step_skipped": False, "adapter_weights_changed": True,
                        "elapsed_s": time.monotonic() - started,
                    })
                    # Preserve the first real update without changing the schedule.
                    control.should_save = True
            record_session(state, "running")
            if session_seconds is not None and time.monotonic() - started >= session_seconds:
                control.should_save = True
                control.should_training_stop = True
                control.should_evaluate = False

    trainer.add_callback(SessionProgress())
    try:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    except BaseException:
        record_session(trainer.state, "interrupted")
        raise
    record_session(trainer.state, "returned")
    gpu_hours = sum(json.loads(path.read_text())["elapsed_s"] for path in sessions.glob("*.json")) / 3600
    price = config.get("gpu_price_usd_per_hour")
    if trainer.state.global_step < trainer.state.max_steps:
        write_json(directory / "status.json", {
            "status": "paused", "reason": "session_time_limit", "step": trainer.state.global_step,
            "planned_steps": trainer.state.max_steps, "gpu_hours": gpu_hours,
            "training_cost_usd": gpu_hours * price if price is not None else None,
        })
        return
    if not proof_file.exists():
        raise RuntimeError("The adapter update was never verified")
    adapter = directory / "adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    status = {"status":"trained", "selection_rule":"final_epoch_preregistered",
        "gpu_hours":gpu_hours, "gpu_count":1, "gpu_price_usd_per_hour":price,
        "training_cost_usd":gpu_hours*price if price is not None else None,
        "seed":config["seed"], "model":config["model"], "revision":config["revision"],
        "precision":config.get("precision", "bf16"), "quantization":config.get("quantization"),
        "resumed_from_checkpoint":resume_from_checkpoint, "gpu_hours_scope":"sum of recorded trainer sessions; hard disconnects count through the last recorded step",
        "validation_execution_evaluation":"pending separate generation/evaluation commands"}
    if starting_adapter is not None:
        status["starting_adapter_sha256"] = config["starting_adapter"]["weights_sha256"]
        status["optimizer_steps"] = trainer.state.global_step
    write_json(directory / "status.json", status)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft.json")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--session-seconds", type=int, help="Pause with a checkpoint after the next optimizer step")
    args = parser.parse_args()
    if args.session_seconds is not None and args.session_seconds <= 0:
        parser.error("--session-seconds must be positive")
    config = json.load(open(args.config))
    for key in ["train_data", "val_data"]:
        config[key + "_sha256"] = sha256(config[key]) if Path(config[key]).exists() else None
    if args.resume_from_checkpoint:
        checkpoint = Path(args.resume_from_checkpoint).resolve()
        checkpoint.relative_to((Path(config["output"]) / "checkpoints").resolve())
        required = {"trainer_state.json", "adapter_model.safetensors", "adapter_config.json",
                    "optimizer.pt", "scheduler.pt", "rng_state.pth"}
        if config.get("precision") == "fp16":
            required.add("scaler.pt")
        if any(not (checkpoint / name).is_file() for name in required):
            raise ValueError("A full saved trainer checkpoint is required")
        directory = resume_run(config["output"], config)
    else:
        directory = start_run(config["output"], config)
    try:
        train(config, directory, resume_from_checkpoint=args.resume_from_checkpoint, session_seconds=args.session_seconds)
    except Exception as error:
        write_json(directory / "status.json", {"status":"blocked_or_failed", "error_type":type(error).__name__, "reason":str(error)[:500]})
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
