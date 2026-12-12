"""Run Phase 5 GRPO on frozen TRAIN examples."""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import random
import time

from sqlrl.common import seed_everything, sha256, start_run, write_json
from sqlrl.data.guard import load_records
from sqlrl.eval.prompts import count_chat_tokens, messages
from sqlrl.executor import execute
from sqlrl.model_loading import model_kwargs
from sqlrl.reward import Reward, score
from sqlrl.reward.counterfactual import score_with_counterfactuals
from sqlrl.train_grpo import full_run_candidates
from sqlrl.train_grpo.recovery import restore_resume_archive


REWARD_FIELDS = ("raw_execution", "execution", "valid", "format", "penalty", "total")
REWARD_PROFILES = ("phase4_robust", "without_valid_and_length", "counterfactual")


def full_run_rows(config, train_data, database_root, tokenizer, *, frozen_cohort=None):
    audit = json.loads(Path("results/data_audit.json").read_bytes())["sources"]
    verified, accepted, excluded = {}, [], []
    frozen_exclusions = {row["question_id"]: row for row in frozen_cohort["excluded"]} if frozen_cohort else {}
    for row in full_run_candidates(config, train_data):
        dataset, name = row["dataset"], row["db_id"]
        database = database_root / dataset / name / (name + ".sqlite")
        key = f"{dataset}/{name}"
        if key not in verified:
            digest = audit[dataset]["database_sha256"][name]
            if sha256(database) != digest:
                raise ValueError(f"TRAIN database digest differs: {key}")
            verified[key] = digest
        if row["id"] in frozen_exclusions:
            excluded.append(frozen_exclusions[row["id"]])
            continue
        prompt = messages(row)
        if count_chat_tokens(tokenizer, prompt, add_generation_prompt=True) > config["max_prompt_tokens"]:
            excluded.append({"question_id": row["id"], "reason": "prompt_token_budget"})
            continue
        if frozen_cohort is None:
            gold = execute(database, row["sql"])
            if gold.status != "ok":
                excluded.append({"question_id": row["id"], "reason": "gold_" + gold.status})
                continue
        accepted.append({"prompt": prompt, "question_id": row["id"],
                         "gold_sql": row["sql"], "database_path": str(database)})
    if len(accepted) < config["max_steps"]:
        raise ValueError("Fewer executable TRAIN prompts than planned optimizer steps")
    cohort = {"database_sha256": verified, "excluded": excluded,
              "ordered_training_ids": [row["question_id"] for row in accepted]}
    if frozen_cohort is not None and cohort != frozen_cohort:
        raise ValueError("TRAIN cohort differs from the verified Phase 5 cohort")
    return accepted, cohort


def training_rows(config, train_data, database_root, tokenizer):
    if "candidate_pool_size" in config:
        return full_run_rows(config, train_data, database_root, tokenizer)
    if sha256(train_data) != config["train_manifest_sha256"]:
        raise ValueError("Frozen eligible TRAIN digest differs")
    audit = json.loads(Path("results/data_audit.json").read_bytes())
    expected = audit["sources"]["spider"]["database_sha256"]
    selected = set(config["database_ids"])
    rows = defaultdict(list)
    for row in load_records(train_data, expected_split="train"):
        if row["dataset"] == "spider" and row["db_id"] in selected:
            rows[row["db_id"]].append(row)

    accepted, excluded, verified = [], [], {}
    for name in config["database_ids"]:
        database = database_root / name / (name + ".sqlite")
        if sha256(database) != expected[name]:
            raise ValueError(f"TRAIN database digest differs: {name}")
        verified[name] = expected[name]
        cohort = random.Random(f"{config['seed']}:{name}").sample(
            sorted(rows[name], key=lambda row: row["id"]), config["examples_per_database"]
        )
        for row in cohort:
            prompt = messages(row)
            reason = None
            if count_chat_tokens(tokenizer, prompt, add_generation_prompt=True) > config["max_prompt_tokens"]:
                reason = "prompt_token_budget"
            elif (gold := execute(database, row["sql"])).status != "ok":
                reason = "gold_" + gold.status
            if reason:
                excluded.append({"question_id": row["id"], "reason": reason})
                continue
            accepted.append({"prompt": prompt, "question_id": row["id"],
                             "gold_sql": row["sql"], "database_path": str(database)})
    if len(accepted) < config["max_steps"]:
        raise ValueError("Smoke cohort contains fewer eligible prompts than optimizer steps")
    receipt = {"database_sha256": verified, "excluded": excluded,
               "ordered_training_ids": [row["question_id"] for row in accepted]}
    return accepted, receipt


def append_record(path, row):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def phase5_schedule(path, steps, group_size):
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    expected_steps = [step for step in range(1, steps + 1) for _ in range(group_size)]
    if [row["optimizer_step"] for row in records] != expected_steps:
        raise ValueError("Incomplete Phase 5 training schedule")
    schedule = [row["question_id"] for row in records]
    if any(len(set(schedule[i:i + group_size])) != 1 for i in range(0, len(schedule), group_size)):
        raise ValueError("Phase 5 rollout group spans multiple questions")
    return schedule[::group_size]


def load_counterfactuals(path, rows, schedule):
    manifest = json.loads(path.read_bytes())
    bank = manifest["questions"]
    if manifest["final_test_accessed"] is not False or not bank or schedule is None or set(bank) - set(schedule):
        raise ValueError("Counterfactuals require verified questions from the matched TRAIN schedule")
    training = {row["question_id"]: row for row in rows}
    snapshots = {}
    for question_id, entry in bank.items():
        row = training[question_id]
        alternate = (path.parent / entry["alternate"]).resolve()
        parent = path.resolve().parent
        sql_hash = hashlib.sha256(row["gold_sql"].encode("utf-8")).hexdigest()
        if (not alternate.is_relative_to(parent) or sql_hash != entry["sql_sha256"]
                or sha256(row["database_path"]) != entry["source_snapshot_sha256"]
                or sha256(alternate) != entry["alternate_sha256"]):
            raise ValueError(f"Counterfactual snapshot or gold SQL changed: {question_id}")
        snapshots[question_id] = (alternate,)
    return snapshots


def make_reward(output, expected_schedule=None, *, profile="phase4_robust", counterfactuals=None):
    if profile not in REWARD_PROFILES:
        raise ValueError(f"Unknown GRPO reward profile: {profile}")
    if (profile == "counterfactual") != bool(counterfactuals):
        raise ValueError("The counterfactual reward requires a verified alternate bank")

    def sql_reward(completions, question_id, gold_sql, database_path, completion_ids,
                   trainer_state, log_metric, **_):
        if expected_schedule is not None:
            expected = expected_schedule[trainer_state.global_step]
            if any(item != expected for item in question_id):
                raise ValueError(f"TRAIN question differs from Phase 5 at step {trainer_state.global_step + 1}")
        answers = [item if isinstance(item, str) else item[0]["content"] for item in completions]
        scores, unavailable = [], set()
        for query_id, gold, database, answer in zip(question_id, gold_sql, database_path, answers, strict=True):
            try:
                if profile == "counterfactual":
                    value = score_with_counterfactuals(
                        database, gold, answer, counterfactual_databases=counterfactuals.get(query_id, ()),
                    )
                else:
                    value = score(database, gold, answer)
            except ValueError as error:
                if not str(error).startswith("Gold query failed: "):
                    raise
                unavailable.add(query_id)
                value = None
            scores.append(value)

        # A slow reference can time out transiently. Give every completion for
        # that prompt zero advantage rather than rewarding better timing luck.
        scores = [Reward(flags=["gold_unavailable"]) if query_id in unavailable else value
                  for query_id, value in zip(question_id, scores, strict=True)]
        log_metric("sql/invalid_fraction", fmean(
            value.valid == 0 and "gold_unavailable" not in value.flags for value in scores
        ))
        if profile == "without_valid_and_length":
            # Change the training signal while keeping the executor limits and timeout penalty.
            scores = [replace(value, valid=0.0,
                              penalty=0.0 if "output_length_limit" in value.flags else value.penalty)
                      for value in scores]
        for field in REWARD_FIELDS:
            log_metric("sql/" + field, fmean(getattr(value, field) for value in scores))
        log_metric("sql/gold_unavailable_fraction", fmean(query_id in unavailable for query_id in question_id))
        for query_id, answer, tokens, value in zip(question_id, answers, completion_ids, scores, strict=True):
            append_record(output / "rewards.jsonl", {
                "optimizer_step": trainer_state.global_step + 1, "question_id": query_id,
                "answer": answer, "completion_tokens": len(tokens), **asdict(value), "total": value.total,
            })
        return [value.total for value in scores]

    return sql_reward


def create_trainer(model, tokenizer, rows, output, config, *, cpu=False,
                   expected_schedule=None, counterfactuals=None):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    class StepMetrics(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                clean = {key: value if math.isfinite(value) else None for key, value in logs.items()
                         if isinstance(value, (int, float))}
                append_record(output / "steps.jsonl", {"step": state.global_step, **clean})

    policy_before = {name: p.detach().cpu().float().clone()
                     for name, p in model.named_parameters() if p.requires_grad}
    if not policy_before or any(".default." not in name for name in policy_before):
        raise ValueError("Expected trainable parameters from the default LoRA adapter only")
    args = GRPOConfig(
        output_dir=str(output / "checkpoints"), use_cpu=cpu, fp16=not cpu, bf16=False,
        max_steps=config["max_steps"], per_device_train_batch_size=1,
        gradient_accumulation_steps=config["accumulation_steps"],
        num_generations=config["num_generations"], max_completion_length=config["max_completion_length"],
        temperature=config["temperature"], beta=config["beta"], learning_rate=config["learning_rate"],
        scale_rewards="group", loss_type="grpo", use_vllm=False,
        use_transformers_continuous_batching=False, gradient_checkpointing=not cpu,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        report_to="none", save_strategy="steps", save_steps=config["save_steps"],
        save_total_limit=len(config.get("checkpoint_steps", [config["max_steps"]])),
        logging_steps=1, seed=config["seed"], data_seed=config["seed"], log_completions=False,
    )
    trainer = GRPOTrainer(
        model=model, args=args, train_dataset=Dataset.from_list(rows), processing_class=tokenizer,
        reward_funcs=make_reward(output, expected_schedule,
                                 profile=config.get("reward_profile", "phase4_robust"),
                                 counterfactuals=counterfactuals),
        callbacks=[StepMetrics()],
    )
    if trainer.optimizer is not None:
        raise ValueError("Expected to validate adapter precision before optimizer construction")
    if trainer.args.generation_batch_size != config["num_generations"]:
        raise ValueError("Expected exactly one rollout group per optimizer step")
    write_json(output / "trainer_config.json", trainer.args.to_dict())
    # The pinned TRL release casts trainable QLoRA parameters to BF16. Restore
    # the exact FP32 warm start before FP16 AMP on the T4, including the KL copy.
    with torch.no_grad():
        for name, initial in policy_before.items():
            policy = model.get_parameter(name)
            reference = model.get_parameter(name.replace(".default.", ".ref."))
            if not policy.requires_grad or reference.requires_grad:
                raise ValueError("Policy or reference adapter has unexpected trainability")
            policy.data = initial.to(device=policy.device, copy=True)
            reference.data = initial.to(device=reference.device, copy=True)
    return trainer, policy_before


def summarize_run(output, planned, group_size):
    steps = [json.loads(line) for line in (output / "steps.jsonl").read_bytes().splitlines()]
    rewards = [json.loads(line) for line in (output / "rewards.jsonl").read_bytes().splitlines()]
    if [row["step"] for row in steps] != list(range(1, planned + 1)):
        raise ValueError("Expected one metric record per optimizer step")
    grouped_steps = [row["optimizer_step"] for row in rewards]
    if grouped_steps != [step for step in range(1, planned + 1) for _ in range(group_size)]:
        raise ValueError("Expected one full reward group per optimizer step")
    required = ("reward", "kl", "entropy", "completions/mean_length",
                "sql/invalid_fraction", *("sql/" + field for field in REWARD_FIELDS))
    if any(row.get(key) is None for row in steps for key in required):
        raise ValueError("Required GRPO metrics are absent or nonfinite")
    window = min(10, planned)
    return {"optimizer_steps": planned, "generated_completions": len(rewards),
            "comparison_window_steps": window,
            "mean_reward_first_window": fmean(row["reward"] for row in steps[:window]),
            "mean_reward_last_window": fmean(row["reward"] for row in steps[-window:]),
            "mean_adjusted_execution": fmean(row["execution"] for row in rewards),
            "mean_invalid_fraction": fmean(row["sql/invalid_fraction"] for row in steps),
            "mean_gold_unavailable_fraction": fmean(row["sql/gold_unavailable_fraction"] for row in steps),
            "optimizer_steps_with_reward_variation": sum(row.get("reward_std", 0) > 0 for row in steps)}


def main():
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "train-data", "database-root", "starting-adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--phase5-run", type=Path,
                           help="Match Phase 5 TRAIN with a fresh LoRA adapter")
    reference.add_argument("--matched-sft-run", type=Path,
                           help="Match Phase 5 TRAIN with its verified SFT adapter")
    parser.add_argument("--resume-archive", type=Path, help="Verified private step 150 backup")
    parser.add_argument("--resume-archive-sha256")
    parser.add_argument("--counterfactual-manifest", type=Path)
    args = parser.parse_args()
    if bool(args.resume_archive) != bool(args.resume_archive_sha256):
        parser.error("--resume-archive and --resume-archive-sha256 are required together")
    if args.resume_archive and (args.phase5_run or args.matched_sft_run):
        parser.error("Resume uses the archived cohort from the same SFT-initialized seed")
    config = json.loads(args.config.read_bytes())
    if (config.get("reward_profile") == "counterfactual") != bool(args.counterfactual_manifest):
        parser.error("Use --counterfactual-manifest only with the counterfactual reward")
    if args.counterfactual_manifest:
        config["counterfactual_manifest_sha256"] = sha256(args.counterfactual_manifest)
        config["counterfactual_scorer_sha256"] = sha256("src/sqlrl/reward/counterfactual.py")
    config["phase4_reward_sha256"] = sha256("configs/phase4_reward.json")
    config["phase4_reward_source_sha256"] = sha256("src/sqlrl/reward/__init__.py")
    config["runner_source_sha256"] = sha256(__file__)
    if sha256(args.starting_adapter / "adapter_model.safetensors") != config["initial_adapter_sha256"]:
        raise ValueError("Starting SFT adapter differs from the verified result")
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected one visible Tesla T4")

    checkpoint = None
    previous_seconds = 0.0
    if args.resume_archive:
        directory = args.output
        checkpoint, previous_seconds = restore_resume_archive(
            args.resume_archive, args.resume_archive_sha256, directory, args.config, config,
        )
    else:
        directory = start_run(args.output, config)
    try:
        seed_everything(config["seed"])
        tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
        expected_schedule = None
        matched_run = args.phase5_run or args.matched_sft_run
        if checkpoint:
            frozen_cohort = json.loads((directory / "cohort.json").read_bytes())
            rows, cohort = full_run_rows(config, args.train_data, args.database_root, tokenizer,
                                         frozen_cohort=frozen_cohort)
        elif matched_run is None:
            rows, cohort = training_rows(config, args.train_data, args.database_root, tokenizer)
        else:
            frozen_cohort = json.loads((matched_run / "cohort.json").read_bytes())
            rows, cohort = full_run_rows(config, args.train_data, args.database_root, tokenizer,
                                         frozen_cohort=frozen_cohort)
            expected_schedule = phase5_schedule(matched_run / "rewards.jsonl",
                                                config["max_steps"], config["num_generations"])
        write_json(directory / "cohort.json", cohort)
        counterfactuals = (load_counterfactuals(args.counterfactual_manifest, rows, expected_schedule)
                           if args.counterfactual_manifest else None)
        base = AutoModelForCausalLM.from_pretrained(
            config["model"], revision=config["revision"], **model_kwargs(config, training=True)
        )
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        initialization = "sft"
        starting_digest = config["initial_adapter_sha256"]
        if args.phase5_run is None:
            model = PeftModel.from_pretrained(base, args.starting_adapter, is_trainable=True)
        else:
            lora = LoraConfig.from_pretrained(args.starting_adapter)
            if lora.init_lora_weights is not True or lora.use_dora or lora.bias != "none" or lora.modules_to_save:
                raise ValueError("Expected a zero-effect LoRA initialization on the original base")
            lora.inference_mode = False
            model = get_peft_model(base, lora)
            matrices = [p for name, p in model.named_parameters() if ".lora_B.default." in name]
            if not matrices or any(torch.count_nonzero(matrix).item() for matrix in matrices):
                raise ValueError("Fresh LoRA changes the base model at initialization")
            initial = directory / "initial_adapter"
            model.save_pretrained(initial, save_embedding_layers=False)
            starting_digest = sha256(initial / "adapter_model.safetensors")
            if starting_digest == config["initial_adapter_sha256"]:
                raise ValueError("Base run starts from the trained SFT adapter")
            initialization = "base"
        trainer, starting_policy = create_trainer(model, tokenizer, rows, directory, config,
                                                  expected_schedule=expected_schedule,
                                                  counterfactuals=counterfactuals)
        if checkpoint and (trainer.num_iterations != 1
                           or trainer.args.steps_per_generation != config["accumulation_steps"]):
            raise ValueError("Resume requires a checkpoint on a complete rollout group")
        started = time.monotonic()
        if checkpoint:
            result = trainer.train(resume_from_checkpoint=str(checkpoint))
        else:
            result = trainer.train()
        session_seconds = time.monotonic() - started
        gpu_hours = (previous_seconds + session_seconds) / 3600
        if trainer.state.global_step != config["max_steps"] or not math.isfinite(result.training_loss):
            raise ValueError("Incomplete training or nonfinite training loss")
        if not any(not torch.equal(model.get_parameter(name).detach().cpu(), before)
                   for name, before in starting_policy.items()):
            raise ValueError("The optimizer did not change the policy adapter")
        if any(not torch.equal(model.get_parameter(name.replace(".default.", ".ref.")).detach().cpu(), before)
               for name, before in starting_policy.items()):
            raise ValueError("The reference adapter changed")
        summary = summarize_run(directory, config["max_steps"], config["num_generations"])
        checkpoint_steps = config.get("checkpoint_steps", [trainer.state.global_step])
        adapters = {
            str(step): sha256(directory / "checkpoints" / f"checkpoint-{step}" / "adapter_model.safetensors")
            for step in checkpoint_steps
        }
        summary.update(status="training_verified" if "checkpoint_steps" in config else "smoke_verified",
                       final_test_accessed=False, validation_accessed=False,
                       gpu=torch.cuda.get_device_name(0), gpu_hours=gpu_hours, cost_usd=0,
                       model_adapter_updated=True, reference_adapter_unchanged=True,
                       initialization=initialization, starting_adapter_sha256=starting_digest,
                       checkpoint_adapter_sha256=adapters[str(trainer.state.global_step)],
                       checkpoint_adapter_sha256_by_step=adapters, checkpoint_step=trainer.state.global_step,
                       reward_profile=config.get("reward_profile", "phase4_robust"), benchmark_result=False)
        if checkpoint:
            summary.update(resumed_from_optimizer_step=150, resumed_trainer_seconds=session_seconds,
                           previous_trainer_seconds_lower_bound=previous_seconds,
                           gpu_hours_scope="first-session lower bound through checkpoint plus resumed trainer wall time")
        if counterfactuals:
            summary["counterfactual_train_exposures"] = sum(q in counterfactuals for q in expected_schedule)
        write_json(directory / "status.json", summary)
        print(json.dumps(summary), flush=True)
    except Exception as error:
        write_json(directory / "status.json", {"status": "failed", "error": str(error),
                                              "final_test_accessed": False})
        raise


if __name__ == "__main__":
    main()
