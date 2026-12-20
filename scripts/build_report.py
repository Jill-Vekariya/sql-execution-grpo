"""Render the project README using archived validation and final receipts."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path


COST = Path("results/phase8_cost_efficiency_20261209.json")
ZERO_CASH = Path("results/phase8_zero_shot_cash_recovered_20261212.json")
FEW_SHOT = Path("results/phase8_few_shot_val_cost_summary_20261220.json")
FOLLOWUPS = Path("results/grpo_followup_summary_20261220.json")
GRPO = Path("results/phase5_grpo_full_verified_20261207.json")
ABLATION = Path("results/phase6_reward_ablation_val_verified_20261212.json")
GOLD = Path("results/phase1_full_resource_replay_20261212.json")
FRONTIER = Path("results/phase2_gemini_val_recheck_20261210.json")
FRONTIER_PROGRESS = Path("results/phase2_gemini_free_val_progress_20261212.json")
FINAL = Path("results/phase9_verified.json")
PREFLIGHT = Path("results/phase9_kaggle_cpu_preflight_20261210.json")
RELEASE = Path("results/phase10_adapter_release_verified_20261212.json")
README = Path("README.md")


def read(path):
    return json.loads(path.read_bytes())


def accuracy(row):
    low, high = row["accuracy_ci95"]
    return f"{row['accuracy']:.2%} [{low:.2%}, {high:.2%}]"


def cash(value):
    return "Unmeasured" if value is None else f"${value:.2f}"


def paired(delta):
    low, high = delta["delta_ci95"]
    return f"{delta['delta'] * 100:+.2f} pp [{low * 100:+.2f}, {high * 100:+.2f}]"


def ablation_note(result, reference):
    """Select on VAL and cross-check the paired counts against the reference."""
    val = reference["validation"]
    checkpoints = result["checkpoints"]
    n = result["questions"]
    if (result["trial"] != "without-valid-and-length" or result["status"] != "verified_saved_val"
            or result["final_test_accessed"] is not False or result["cash_cost_usd"] != 0
            or result["reference_manifest_sha256"] != reference["val_manifest_sha256"]
            or n != val["validation_questions"] or result["databases"] != val["validation_databases"]
            or set(checkpoints) != set(val["checkpoint_results"])):
        raise ValueError("Unexpected reward ablation evidence")
    selected = min(checkpoints, key=lambda step: (-checkpoints[step]["correct"], int(step)))
    ref_step = str(reference["selected_checkpoint"])
    row = checkpoints[selected]
    pair = result["paired_selected_vs_reference"]
    difference = row["correct"] - val["checkpoint_results"][ref_step]["correct"]
    if (int(selected) != result["selected_checkpoint"] or int(ref_step) != result["reference_selected_checkpoint"]
            or row["correct"] / n != row["execution_accuracy"]
            or pair["wins"] + pair["losses"] + pair["ties"] != n
            or pair["wins"] - pair["losses"] != difference or pair["delta"] != difference / n):
        raise ValueError("Inconsistent reward ablation selection or paired counts")
    return (
        f"Removing the validity bonus and length penalty gave **{row['execution_accuracy']:.2%}** "
        f"at step {selected}. The paired difference from full GRPO was **{paired(pair)}**. "
        f"[Reward ablation]({ABLATION.as_posix()})"
    )


def few_shot_cash(result, questions):
    if (result["status"] != "verified_saved_cost_and_historical_prompt_identity"
            or result["system"] != "Qwen few-shot" or result["split"] != "val"
            or result["historical_archive_verified"] is not True
            or result["final_test_accessed"] is not False
            or result["questions"] != questions or result["historical_prompt_rows_matched"] != questions
            or result["inference_cash_usd_per_1000_queries"] != result["cash_cost_usd"] * 1000 / questions):
        raise ValueError("Unexpected few-shot cost evidence")
    return result["inference_cash_usd_per_1000_queries"]


def followup_note(result, reference):
    questions = result["questions"]
    reference_val = reference["validation"]
    reference_step = reference["selected_checkpoint"]
    reference_correct = reference_val["checkpoint_results"][str(reference_step)]["correct"]
    seed44 = result["seed44"]
    matched = result["matched_sft"]
    strict = result["strict_counterfactual_val"]
    if (result["split"] != "val" or result["final_test_accessed"] is not False
            or questions != reference_val["validation_questions"]
            or result["databases"] != reference_val["validation_databases"]
            or result["reference_checkpoint"] != reference_step or result["reference_correct"] != reference_correct):
        raise ValueError("Unexpected validation follow-up evidence")
    selected = []
    for row in (seed44, strict):
        counts = row["checkpoint_correct"]
        if set(counts) != set(reference_val["checkpoint_results"]):
            raise ValueError("Unexpected validation follow-up checkpoints")
        chosen = min(counts, key=lambda step: (-counts[step], int(step)))
        if row["selected_checkpoint"] != int(chosen):
            raise ValueError("Incorrect validation follow-up checkpoint selection")
        selected.append(counts[chosen])
    seed44_correct, strict_correct = selected
    for row, correct in ((seed44, seed44_correct), (matched, matched["correct"]), (strict, strict_correct)):
        pair = row["paired_vs_reference"]
        if (row["status"] != "verified_saved_val" or not 0 <= correct <= questions
                or pair["wins"] + pair["losses"] + pair["ties"] != questions
                or pair["wins"] - pair["losses"] != correct - reference_correct
                or pair["delta"] != (correct - reference_correct) / questions):
            raise ValueError("Inconsistent validation follow-up counts")
    return (
        f"The selected seed 44 checkpoint scored **{seed44_correct / questions:.2%}**. "
        f"The matched-example SFT continuation scored **{matched['correct'] / questions:.2%}**. "
        f"Strict counterfactual reward scored **{strict_correct / questions:.2%}**, "
        f"a paired difference of **{paired(strict['paired_vs_reference'])}** versus Phase 5 GRPO. "
        f"[Verified follow-up aggregates]({FOLLOWUPS.as_posix()})"
    )


def final_section():
    if not FINAL.exists():
        return [
            "", "The base, SFT, and GRPO final run is frozen. The Kaggle CPU preflight passed.",
            f"The official dev sets remain sealed. [Preflight receipt]({PREFLIGHT.as_posix()})",
        ]
    evidence = read(FINAL)
    if (evidence["status"] != "verified_saved_run" or evidence["phase"] != 9
            or evidence["freeze_commit"] != read(PREFLIGHT)["freeze_commit"]):
        raise ValueError("README requires the verified final receipt for the approved freeze")
    lines = [
        "", "## One-time final test", "",
        "| System | Final execution accuracy [95% CI] | Generation GPU-hours | Generation cash |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, name in (("Base zero-shot", "base"), ("LoRA SFT", "sft"), ("GRPO", "grpo")):
        result = evidence["metrics"][name]
        score = result["all"]
        value = accuracy({"accuracy": score["execution_accuracy"], "accuracy_ci95": score["execution_accuracy_ci95"]})
        lines.append(f"| {label} | {value} | {result['generation_gpu_hours']:.2f} | {cash(result['generation_cash_cost_usd'])} |")
    lines.append("| Gemini frontier | Outside the approved three-system test | — | — |")
    comparisons = evidence["comparisons"]
    base = comparisons["grpo_minus_base"]["all"]
    sft = comparisons["grpo_minus_sft"]["all"]
    comparison_note = ""
    if all(not entry["all"]["distinguishable_at_95pct"] for entry in comparisons.values()):
        comparison_note = " All paired 95% intervals include zero."
    gold_errors = evidence["metrics"]["base"]["all"]["gold_errors"]
    n = sum(evidence["questions"].values())
    lines += [
        "",
        f"On {n:,} official-dev questions, GRPO gained **{paired(base)}** over base and **{paired(sft)}** over SFT. "
        f"The primary metric counts {gold_errors} gold-query failures for every system as incorrect."
        f"{comparison_note} "
        f"[Final results and paired comparisons]({FINAL.as_posix()})",
    ]
    return lines


def render():
    evidence = read(COST)
    grpo = read(GRPO)
    gold = read(GOLD)["frozen_audit"]
    hosted = read(FRONTIER)
    progress = read(FRONTIER_PROGRESS) if FRONTIER_PROGRESS.exists() else None
    hosted_count = hosted["completed_val_predictions"]
    hosted_note = f"The initial Gemini requests returned HTTP {hosted['http_status']}."
    if progress is not None:
        hosted_count = progress["completed_predictions"]
        if (progress["status"] != "verified_partial_val_prefix" or progress["split"] != "val"
                or progress["model"] != hosted["model"] or progress["final_test_accessed"] is not False
                or progress["required_predictions"] != evidence["validation_questions_per_system"]
                or progress["remaining_predictions"] != progress["required_predictions"] - hosted_count
                or progress["execution_accuracy"] is not None or progress["full_val_inference_cost_per_1000"] is not None
                or not 0 < hosted_count < progress["required_predictions"]
                or hosted_count != len(progress["verified_ordered_request_hashes"])):
            raise ValueError("Unexpected frontier VAL progress receipt")
        hosted_note += (
            f" Gemini recovered and saved {hosted_count:,} of {progress['required_predictions']:,} VAL predictions for "
            f"{cash(progress['cash_spent_usd'])}. Full-cohort accuracy and costs are pending. "
            f"[Progress receipt]({FRONTIER_PROGRESS.as_posix()})"
        )
    hosted_note += f" [Attempt receipt]({FRONTIER.as_posix()})"
    rows = {row["system"]: row for row in evidence["systems"]}
    release = read(RELEASE) if RELEASE.exists() else None
    recovered = read(ZERO_CASH) if ZERO_CASH.exists() else None
    measured_few_shot = few_shot_cash(read(FEW_SHOT), evidence["validation_questions_per_system"])
    if recovered:
        if (recovered["system"] != "Qwen zero-shot"
                or recovered["questions"] != evidence["validation_questions_per_system"]
                or recovered["final_test_accessed"] is not False):
            raise ValueError("Recovered cash receipt differs from the zero-shot validation run")
        for path, expected_hash in recovered["source_sha256"].items():
            with Path(path).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected_hash:
                    raise ValueError(f"Recovered cash source differs: {path}")
    selected = grpo["selected_checkpoint"]
    lines = [
        "# Execution-rewarded text-to-SQL with GRPO", "",
        "Can execution rewards help a small Qwen model write more accurate SQLite queries than prompting or LoRA SFT?", "",
        *([f"[Download the GRPO adapter]({release['release_url']}) · [Publication receipt]({RELEASE.as_posix()})", ""]
          if release and release["status"] == "verified_public_release" else []),
        "## Validation", "",
        "| System | Execution accuracy [95% CI] | TRAIN GPU-hours | Inference cash / 1k queries |",
        "| --- | ---: | ---: | ---: |",
    ]
    labels = {
        "Qwen zero-shot": "Base zero-shot",
        "Qwen few-shot": "Base few-shot",
        "LoRA SFT": "LoRA SFT",
        f"Phase 5 GRPO from SFT, step {selected}": "GRPO",
    }
    for name, label in labels.items():
        row = rows[name]
        inference_cash = row["inference_cash_usd_per_1000_queries"]
        if label == "Base zero-shot" and recovered:
            inference_cash = recovered["inference_cash_usd_per_1000_queries"]
        if label == "Base few-shot":
            inference_cash = measured_few_shot
        lines.append(f"| {label} | {accuracy(row)} | {row['pipeline_training_gpu_hours']:.2f} | {cash(inference_cash)} |")
    lines += [
        f"| Gemini frontier | Pending, {hosted_count:,} predictions | — | Unmeasured |",
        "",
        f"All local systems use the same {evidence['validation_questions_per_system']:,} VAL questions. "
        f"GRPO's training time includes SFT. SFT and GRPO used free allocations. [VAL and cost receipts]({COST.as_posix()})",
        *([f"[Recovered zero-shot cost receipt]({ZERO_CASH.as_posix()})"] if recovered else []),
        f"[Verified few-shot cost summary]({FEW_SHOT.as_posix()})",
        "",
        f"GRPO gained **{paired(grpo['paired_comparisons']['zero_shot']['all_val'])}** over zero-shot "
        f"and **{paired(grpo['paired_comparisons']['sft']['all_val'])}** over SFT. "
        f"The SFT comparison remains inconclusive. [Paired VAL results]({GRPO.as_posix()})",
        "", ablation_note(read(ABLATION), grpo),
        "", followup_note(read(FOLLOWUPS), grpo),
        *final_section(),
        "",
        "```mermaid",
        "flowchart TD",
        '  T["TRAIN questions"] --> S["LoRA SFT"]',
        '  S --> R["GRPO"]',
        '  R --> Q["SQLite execution reward"]',
        '  Q --> R',
        '  R --> V["VAL checkpoint selection"]',
        '  V --> F["Frozen final comparison"]',
        '  B["Base and SFT"] --> F',
        "```",
        "",
        "## Reproduce the evidence on CPU", "",
        "```bash",
        "uv sync --frozen --extra test --extra data",
        "uv run --no-sync pytest -q",
        "uv run --no-sync python scripts/build_report.py --check",
        "```",
        "",
        "[Training and evaluation reproduction](docs/REPRODUCE.md) · "
        "[Adapter model card](MODEL_CARD.md) · [Phase 9 protocol](docs/PHASE9_FINAL.md)",
        "",
        "## Failures and limitations", "",
        f"- {hosted_note}",
        f"- Gold SQL executed for {gold['executed']:,} of {gold['total']:,} TRAIN and VAL questions "
        f"({gold['execution_rate']:.2%}). [Frozen score and diagnostic replay]({GOLD.as_posix()})",
        "- A saved maximum-reward query lost correctness when a valid duplicate row was added. "
        "[Shortcut evidence](results/phase7_train_shortcuts_20261210.json)",
        "- The reference GRPO result uses one seed. Benchmark contamination is possible. "
        "Evaluation covers SQLite, with official dev as the project final test. "
        f"[Run receipt]({GRPO.as_posix()}) · [Cohort protocol](results/phase9_preflight_20261210.json)",
        "",
        "## How I would extend this", "",
        "- Repeat the matched-example SFT comparison across more seeds.",
        "- Test reward equivalence on more counterfactual database snapshots.",
        "- Measure the hosted comparison with the same prompt.",
        "",
        "[Failure log](docs/FAILURES.md) · [Reward-hacking analysis](docs/WHAT_THE_MODEL_LEARNED_TO_CHEAT.md) · "
        "[Cost report](docs/PHASE8_COST_EFFICIENCY.md) · [Follow-up runs](docs/GRPO_FOLLOWUPS.md) · "
        "[Data terms](DATA_LICENSES.md)",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify README without overwriting project files")
    args = parser.parse_args()
    content = render()
    if args.check:
        actual = README.read_text(encoding="utf-8")
        if actual != content:
            print("".join(difflib.unified_diff(actual.splitlines(keepends=True), content.splitlines(keepends=True),
                                             fromfile="README.md", tofile="saved evidence")), end="")
            raise SystemExit("README differs from saved evidence")
        print("README matches the saved results.")
    else:
        README.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
