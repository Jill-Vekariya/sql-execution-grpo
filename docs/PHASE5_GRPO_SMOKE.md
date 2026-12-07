# Phase 5 GRPO smoke run

The smoke run starts from the hash-verified step-807 SFT adapter and uses the
frozen Phase 4 reward. It runs 50 optimizer steps on one visible Kaggle Tesla T4
with seed 42 and a cash budget of USD 0. The full-budget training run and checkpoint
selection by VAL follow separate approval.

The seeded cohort draws 16 eligible Spider TRAIN questions from each of six
preselected small databases. The run verifies the frozen training input and each
original SQLite member against the audit before execution. Preflight logs
references that time out and prompts that exceed the token cap. One prompt contributes
four generated completions per optimizer step. Real alternate snapshots are absent
from this smoke cohort, so the frozen reward treats unwitnessed alternative
empty matches and changed row caps conservatively.

The pinned CPU fixture exercised groups of two and four with KL coefficients
of 0.02 and 0.04 respectively. Fixed toy completions gave the optimizer a known
reward difference. Both variants changed the policy adapter, preserved the KL
reference, and saved a checkpoint. The GPU run uses the four-completion setup
for diversity. The fixed CPU fixtures support an operational choice and provide
no accuracy comparison between these configurations.

The reference distribution comes from the original SFT adapter. The pinned TRL
release casts the trainable quantized-model adapter to BF16 during initialization.
The runner restores the verified FP32 adapter values before initializing the
optimizer so the T4 uses FP16 mixed precision with FP32 trainable weights.
The run uses the pinned Transformers generation path.

The run logs reward components, raw and adjusted execution, entropy, KL,
generation length and invalid SQL per step. A gold timeout neutralizes the
whole prompt group. The trainer saves checkpoints every 10 steps and retains
the latest. The first and last 10-step reward means are diagnostics on the
sequence of sampled TRAIN prompts. The final test set remains sealed.

[Frozen smoke configuration](../configs/phase5_grpo_smoke.json) ·
[CPU fixture receipt](../results/phase5_cpu_smoke_20261207.json) ·
[Phase 4 reward evidence](PHASE4_REWARD.md)

## Verified GPU result

Private Kaggle version 1 completed 50 optimizer steps and generated 200
completions on one visible Tesla T4. The run used 0.1714 GPU-hours during
training at USD 0 cash cost. Dependency setup and model download are
outside the recorded training interval.

| TRAIN diagnostic | Value |
| --- | ---: |
| Mean reward, first 10 steps | 0.85425 |
| Mean reward, last 10 steps | 0.95500 |
| Mean adjusted execution credit | 0.800 |
| Invalid SQL fraction | 0.035 |
| Optimizer steps with within-group reward variation | 12 / 50 |

An independent download and replay verified the step-50 policy adapter,
the frozen SFT reference, and the per-completion reward logs. The first
and last windows contain different sampled TRAIN prompts. A controlled VAL
comparison is required to measure the effect of GRPO on accuracy. The
full training run and VAL checkpoint selection remain pending.

[Launch receipt](../results/phase5_kaggle_smoke_launch_20261207.json) ·
[Per-step metrics](../results/phase5_kaggle_smoke_steps_20261207.jsonl) ·
[Verified GPU receipt](../results/phase5_kaggle_smoke_verified_20261207.json)
