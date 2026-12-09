# Execution-rewarded text-to-SQL with GRPO

Study whether execution rewards improve a small Qwen model beyond prompting and LoRA SFT, with auditable costs and reward exploits.

**The Qwen prompting baselines, LoRA SFT, Phase 5 GRPO, and the Phase 6 matched ablation are verified on frozen VAL. The hosted comparison is pending.** [Saved status](results/project_status.json)

| System | Validation execution accuracy / 95% CI | Measured cost | Status |
|---|---|---|---|
| Base zero-shot | **64.76% [58.68, 70.53]** | Unknown | Complete |
| Base few-shot | **63.28% [57.12, 69.03]** | Unknown | Complete |
| Hosted Gemini 3.8 Flash | Not measured | Unknown | Generation timed out during the latest free-tier check |
| SFT | **67.01% [60.56%, 73.74%]** | USD 0 training and generation | Verified. [Validation receipt](results/phase3_kaggle_val_verified.json) |
| GRPO | **67.23% [61.31%, 73.52%]** | USD 0 training and generation | Step 300. [Verified receipt](results/phase5_grpo_full_verified_20261207.json) |
| GRPO from base, Phase 6 | **64.93% [59.42%, 70.51%]** | USD 0 training and generation | Step 300. [Verified receipt](results/phase6_base_grpo_verified_20261208.json) |

[Validation results, paired comparison, and difficulty breakdown](docs/PHASE2_BASELINES.md) · [SFT closeout](docs/PHASE3_CLOSEOUT.md) · [Kaggle GPU preflight](results/phase3_kaggle_preflight_20261205.json)

Both prompting runs use pinned Qwen3-4B-Instruct-2507, NF4/FP16, seed 42, and generation batch size 8. Zero-shot answers **1,492 of 2,304** project VAL questions correctly across **31 held-out databases**. The interval uses **2,000 database-cluster bootstrap samples**. [Raw outputs, config and environment](results/free_runs_batch8_v2/base_zero) · [Evaluation](results/free_runs_batch8_v2/base_zero_evaluation/summary.json) · [Recomputed evidence](results/saved_baseline_check_20261118.json)

The Phase 5 step-150 checkpoint scored **1,547/2,304 (67.14% [61.27%, 73.44%])**. Step 300 was selected by execution-correct count. Compared with zero-shot Qwen, the selected checkpoint gained **+2.47 points (paired 95% CI +0.89 to +4.52)**. Compared with SFT, the difference was **+0.22 points (paired 95% CI -0.58 to +1.06)**. [Paired comparisons for both checkpoints](results/phase5_grpo_full_paired_by_checkpoint_20261208.json)

SFT recorded **16.7800 GPU-hours** (15.5422 for training and 1.2378 for VAL generation). Phase 5 recorded **4.2160 GPU-hours** (1.9352 for training and 2.2808 for both VAL checkpoints). Both used free GPU allocations. The final test set is sealed for Phase 9.

Phase 6 scored **1,493 / 2,304 (64.80% [59.26%, 70.25%])** at step 150 and selected step 300 with **1,496 / 2,304**. The selected base-initialized checkpoint scored **-2.30 pp (paired 95% CI -4.39 to -0.44)** relative to Phase 5's selected SFT-initialized checkpoint. Phase 6 recorded **4.3652 GPU-hours** (2.0336 TRAIN and 2.3316 VAL) on free Kaggle Tesla T4. [Matched-step and selected-checkpoint evidence](docs/PHASE6_BASE_GRPO.md)

Zero-shot led few-shot by **1.48 percentage points**. The paired database-bootstrap 95% interval **[−0.23, 3.21]** includes zero. All **26** gold-query errors remain in each denominator. The supplemental difficulty breakdown applies the official Spider hardness rules. BIRD difficulty is unknown. Recorded generation latency measures batch wall time. [Phase 8 cost and efficiency report](docs/PHASE8_COST_EFFICIENCY.md). [Comparison data](results/phase2_val_aggregates_20261129.json)

The CPU verifier suite passed **120 tests**. TRAIN and VAL share zero database IDs, database hashes, or normalized question hashes. The audit removed **57 duplicates** and produced **12,908 eligible training examples**. Gold SQL executed for **15,651 of 16,371 questions (95.60%)**, below the near-100% target. All **720** failures are classified. [Run verification](results/phase03_verification_20261205.json) · [Split audit](results/phase0_reverification_20261129.json) · [Gold failure analysis](docs/GOLD_QUERY_FAILURE_ANALYSIS.md)

[Phase 4 reward validation](docs/PHASE4_REWARD.md) confirms the frozen reward on synthetic cases and sampled TRAIN references. [Saved evidence](results/phase4_reward_validation_20261207.json)

Planned comparison:

```mermaid
flowchart TD
  T["Frozen train / VAL cohorts"] --> B["Base prompting"]
  T --> S["LoRA SFT"]
  S --> R["GRPO full run"]
  B --> E["SQLite verification on VAL"]
  S --> E
  R --> E
  E --> C["Select by accuracy; account for cost"]
```

CPU verification in three commands (Python 3.12 and pinned uv):

```bash
uv sync --frozen --extra test --extra data
uv run --no-sync pytest
uv run --no-sync python scripts/verify_saved_baseline.py --output results/reproduction_baseline_check.json
```

The third command checks imported hashes and recomputes metrics and intervals from saved execution records. The experiment uses a zero cash budget and the configured Flash model as its hosted comparison. [Full reproduction](docs/REPRODUCE.md) · [Free GPU notebook](notebooks/Free_Phase03_Colab_Batch8_Resume.ipynb)

The failure log records environment, export, and data-schema problems. The decision log explains evaluation choices. The Phase 7 analysis audits saved TRAIN reward decisions and categorizes paired VAL gains and losses. [Failures](docs/FAILURES.md) · [Decisions](docs/DECISIONS.md) · [Cheating analysis](docs/WHAT_THE_MODEL_LEARNED_TO_CHEAT.md)

Limitations include pending RL and hosted runs, possible benchmark contamination, SQLite-only execution, and a resource-limited comparator. The official dev data is reserved for the one-time final evaluation and its checksum and overlap checks. [Project status](results/project_status.json)

How I would extend this:

- Finish the hosted comparison.
- Finalize the reward with counterfactual-database checks.
- Run budget-matched GRPO ablations and multiple seeds.
- Report measured costs, paired differences and concrete exploits.
- Freeze all systems before the single final-test evaluation.

Code: MIT. Dataset terms and primary sources: [data audit](docs/DATA_AUDIT.md).
