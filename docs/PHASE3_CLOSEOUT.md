# Phase 3 Kaggle SFT closeout

**Complete · 2026-12-07 IST**

Kaggle version 4 completed all 807 optimizer steps of the preregistered
Qwen3-4B-Instruct-2507 LoRA run. It resumed from step 464 with seed 42
and the original NF4/FP16 configuration. The final adapter matched the
step-807 checkpoint. The separate private Kaggle validation notebook
generated all predictions from that adapter using one visible T4.

[Training receipt](../results/phase3_kaggle_v4_training_verified.json) · [Frozen configuration](../configs/free_batch8_v2/sft_t4_resume.json)

## Frozen validation results

| System | Correct / total | Execution accuracy and 95% CI |
| --- | ---: | ---: |
| Qwen zero-shot | 1,492 / 2,304 | 64.76% [58.68%, 70.53%] |
| Qwen few-shot | 1,458 / 2,304 | 63.28% [57.12%, 69.03%] |
| Qwen LoRA SFT | 1,544 / 2,304 | 67.01% [60.56%, 73.74%] |

The execution score uses every frozen VAL question and 31 checksum-verified
SQLite databases. The evaluator counted 24 gold-query
errors in the denominator. SFT valid-SQL and timeout rates were 93.53% and 0.43%.
Mean output length was 48.54 tokens.

| SFT compared with | Difference in percentage points | Paired 95% CI | SFT wins / losses / ties |
| --- | ---: | ---: | ---: |
| zero-shot | +2.26 | [+0.62, +4.38] | 229 / 177 / 1898 |
| few-shot | +3.73 | [+1.57, +6.18] | 256 / 170 / 1878 |

Intervals use 2,000 database-cluster bootstrap samples with seed 42.
The stored percentage-point differences use exact counts.

## Verification and cost

The independent SQLite replay returned 1,547 correct
with 3 changed correctness verdicts and
3 differences in the detailed execution records.
The three affected gold queries exceeded the fixed three-second timeout on the
first pass and completed with matching answers on replay. The first pass is
the primary result. Both paired comparison conclusions were reproduced.
All 2,304 prediction IDs matched the original order. The adapter, raw predictions
and execution records are retained privately. The final test set stays sealed.

The recovered training schedule recorded 15.542 GPU-hours.
The dedicated validation generation stage recorded 1.238 GPU-hours.
Both used free allocations at USD 0 cash cost. The timing excludes unused
reserved GPU capacity and provider setup outside the measured stages.
Historical discarded attempts add at least 1.995 hours of observed elapsed training time.

[Validation receipt](../results/phase3_kaggle_val_verified.json)

The hosted frontier result remains pending. Phase 3 measures the SFT
baseline for the later GRPO comparison.
