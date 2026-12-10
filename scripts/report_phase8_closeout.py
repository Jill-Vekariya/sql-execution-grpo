"""Calculate Phase 8 cost comparisons from saved TRAIN and VAL receipts."""

import argparse
from math import ceil, isclose
from pathlib import Path

from report_phase8_cost_efficiency import P5, read, verify_scope
from sqlrl.common import sha256, write_json


COST = "results/phase8_cost_efficiency_20261209.json"
HOSTED = "results/phase2_gemini_val_recheck_20261209.json"
INTERRUPTED = "results/phase5_seed43_colab_quota_20261210.json"
RATE_CARD = "https://aistudio.google.com/docs/pricing#gemini-3.8-flash"


def frontier_estimate(zero, hosted):
    if (hosted["model"] != "gemini-3.8-flash" or hosted["tier"] != "Free"
            or hosted["billing_account_linked"] or hosted["hosted_val"]["saved_predictions"] != 0):
        raise ValueError("Review the changed Gemini receipt before estimating costs")
    if hosted["prompt_preflight"]["archived_prompt_file_sha256"] != zero["telemetry"]["predictions_sha256"]:
        raise ValueError("The Gemini prompt preflight does not match the Qwen zero-shot source")
    input_proxy = zero["telemetry"]["input_tokens"] / zero["questions"]
    rates = {
        "through_2026_12_31": {"input": 0.75, "output_including_thinking": 3.75},
        "from_2027_01_01": {"input": 1.50, "output_including_thinking": 7.50},
    }
    scenarios = []
    for output in (64, 128, 256, 512):
        scenarios.append({
            "assumed_billable_output_tokens_per_query": output,
            "estimated_usd_per_1000_queries": {
                period: (input_proxy * price["input"] + output * price["output_including_thinking"]) / 1000
                for period, price in rates.items()
            },
        })
    daily_quota = hosted["quota"]["requests_per_day"]
    return {
        "model": hosted["model"], "completed_val_predictions": 0,
        "measured_accuracy": None, "measured_usd_per_1000_queries": None,
        "published_free_tier_usd_per_1000_eligible_queries": 0,
        "last_observed_daily_request_quota": daily_quota,
        "minimum_quota_days_for_1000_queries": ceil(1000 / daily_quota),
        "minimum_quota_days_for_full_val": ceil(zero["questions"] / daily_quota),
        "latest_generation_http_statuses": [row["http_status"] for row in hosted["attempts"]],
        "latest_attempt_cash_usd": hosted["cash_spent_usd"],
        "paid_scenario_only": {
            "provider_pricing_url": RATE_CARD, "rate_check_date_ist": "2026-12-10",
            "tier": "Standard, uncached text", "usd_per_million_tokens": rates,
            "mean_input_tokens_per_query_proxy": input_proxy,
            "input_proxy_source": "Qwen zero-shot token counts for the same frozen prompt text",
            "provider_requests": 0, "estimates": scenarios,
        },
    }


def closeout():
    cost, phase5, hosted, interrupted = map(read, (COST, P5, HOSTED, INTERRUPTED))
    verify_scope((cost, phase5, hosted, interrupted))
    zero, few, sft = cost["systems"][:3]
    grpo, = [row for row in cost["systems"] if row["system"].startswith("Phase 5 GRPO")
             and row.get("selected_checkpoint")]
    paired = phase5["paired_comparisons"]["sft"]["all_val"]
    if not isclose(grpo["accuracy"] - sft["accuracy"], paired["delta"], abs_tol=1e-12):
        raise ValueError("GRPO and SFT accuracy difference does not match the paired evidence")
    delta_pp = 100 * paired["delta"]
    observed = interrupted["latest_verified_live_observation"]
    if interrupted["followup"]["validation_result_verified"] or not interrupted["quota_warning_visible"]:
        raise ValueError("Review the changed seed 43 receipt before summarizing the interruption")
    return {
        "phase": 8, "date_ist": "2026-12-10", "final_test_accessed": False,
        "cash_cost_usd_for_closeout": 0, "new_model_runs": 0,
        "validation_questions_per_system": zero["questions"],
        "saved_cost_report_sha256": sha256(COST),
        "generation_batch_wall_hours_for_prompted_qwen": {
            row["system"]: row["telemetry"]["batch_wall_seconds_sum"] / 3600 for row in (zero, few)
        },
        "grpo_increment_over_sft": {
            "observed_accuracy_gain_pp": delta_pp,
            "paired_ci95_pp": [100 * value for value in paired["delta_ci95"]],
            "extra_training_gpu_hours": grpo["training_gpu_hours"],
            "training_gpu_hours_per_observed_accuracy_point": grpo["training_gpu_hours"] / delta_pp if delta_pp > 0 else None,
            "extra_pipeline_cash_usd": grpo["pipeline_train_and_one_val_cash_usd"] - sft["pipeline_train_and_one_val_cash_usd"],
        },
        "interrupted_seed43": {
            "verified_optimizer_steps": observed["logged_optimizer_steps"],
            "planned_optimizer_steps": interrupted["planned_optimizer_steps"],
            "elapsed_gpu_runtime_hours_lower_bound": observed["seconds_first_to_latest_optimizer_log"] / 3600,
            "cash_cost_usd": interrupted["cash_cost_usd"], "validation_accuracy": None,
        },
        "frontier": frontier_estimate(zero, hosted),
        "source_evidence": {name: sha256(name) for name in (COST, P5, HOSTED, INTERRUPTED)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, closeout())


if __name__ == "__main__":
    main()
