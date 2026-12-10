# Phase 6 GRPO from the original Qwen model

This ablation compares GRPO from the pinned Qwen3-4B-Instruct-2507 revision
with Phase 5 GRPO from the verified SFT checkpoint. The original Qwen
weights receive a fresh LoRA adapter with zero initial contribution. The
adapter uses the Phase 5 LoRA architecture, and its initial state serves
as the frozen KL reference.

Both runs use seed 42, the same 480 TRAIN candidates, the same accepted
cohort and per-step question order, the hardened execution reward, and
300 optimizer steps with four completions per step. Validation uses the
Phase 5 generation and execution settings on all 2,304 frozen VAL
questions. Both runs select between steps 150 and 300 by execution-correct
count, with ties going to the earlier checkpoint. Paired comparisons
also use the two matched checkpoints to show results at equal step budgets.

The experiment uses one visible Kaggle free-tier Tesla T4 per job. Cash
cost is USD 0. The final test set remains sealed for Phase 9.

## Verified results

Base-initialized GRPO selected step 300. SFT-initialized GRPO selected step 300. The paired intervals use a 95% database-cluster bootstrap.

| Comparison on 2,304 VAL questions | SFT initialization correct | Base initialization correct | Base minus SFT, pp [95% CI] | Base wins / losses / ties |
| --- | ---: | ---: | ---: | ---: |
| Step 150 | 1,547 | 1,493 | -2.34 [-4.24, -0.77] | 180 / 234 / 1890 |
| Step 300 | 1,549 | 1,496 | -2.30 [-4.39, -0.44] | 181 / 234 / 1889 |
| Selected checkpoints | 1,549 | 1,496 | -2.30 [-4.39, -0.44] | 181 / 234 / 1889 |

Phase 6 recorded 2.0336 training GPU-hours and 2.3316 VAL generation GPU-hours. Cash cost was USD 0. The final test set remains sealed.

Among the 2,282 questions where gold SQL executed in both step 300 runs,
base initialization scored 2.32 percentage points lower, with a paired
95% interval of −4.42 to −0.44 points. The comparison covers one seed.

[Verified receipt](../results/phase6_base_grpo_verified_20261208.json) · [Per-step metrics](../results/phase6_base_grpo_steps_20261208.jsonl)

## Checkpoint accuracy and run provenance

| Phase 6 checkpoint | Correct / frozen VAL | Execution accuracy [95% CI] | VAL generation GPU-hours |
| --- | ---: | ---: | ---: |
| Step 150 | 1,493 / 2,304 | 64.80% [59.26%, 70.25%] | 1.1782 |
| Step 300 | 1,496 / 2,304 | 64.93% [59.42%, 70.51%] | 1.1534 |

TRAIN version 2 and VAL version 1 ran on free Kaggle Tesla T4. Both used the pinned Phase 6 run source in the receipt.

The verifier compares LoRA target module lists independently of serialization order. The two phases recorded the same target names and LoRA settings.

## Status of the planned ablations on 10 December 2026

| Priority | Ablation | Status |
| --- | --- | --- |
| 1 | Base vs SFT initialization | Verified at steps 150 and 300 on all 2,304 validation questions. |
| 2 | Remove validity bonus and output-length penalty | Setup was observed. No verified training or VAL result is available. |
| 3 | Reduce KL coefficient from 0.04 to 0.02 | Deferred for free GPU availability. |

The matched Phase 5 reference used about 4.22 GPU-hours for training and both
VAL generations. Colab refused a new free GPU due to usage limits, and the
last shown Kaggle quota was 51 minutes on 9 December. The connected PC has
Intel Iris Xe graphics. Both additional trials remain dependent on a free
GPU allocation. The reward trial retains the timeout penalty and hard
output limit, and the KL trial retains four generations per step.

[Closeout receipt](../results/phase6_ablations_closeout_20261210.json) · [Follow-up plan](GRPO_FOLLOWUPS.md)
