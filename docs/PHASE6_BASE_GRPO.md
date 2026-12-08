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
