# Phase 9 final evaluation

The user approved a three-system final evaluation on 10 December 2026.
It compares zero-shot Qwen3-4B-Instruct-2507, the step-807 LoRA SFT
adapter, and the Phase 5 seed-42 GRPO adapter at step 300. Phase 5 selected
this checkpoint on VAL. It has the highest verified VAL execution count
among GRPO checkpoints at the freeze. Saturday's additional training runs
are outside this final checkpoint selection. The frontier comparison
remains open. [Frozen configuration](../configs/phase9_final.json) ·
[Phase 5 selection evidence](../results/phase5_grpo_full_verified_20261207.json)

## Final cohort and metric

Use the original Spider 1.0 and BIRD official dev distributions.
Both serve as project final test sets. The intake checks each database ID
and snapshot hash against TRAIN and VAL. It drops any final question
whose normalized hash matches TRAIN or VAL, preserving the official IDs
and recording every removal. It saves the split manifest and its SHA-256
before asking the models for answers. The sources are the [Spider
release](https://yale-lily.github.io/spider/) and [BIRD release](https://bird-bench.github.io/).

All three systems use the same zero-shot prompt, greedy decoding, model
revision, FP16/NF4 profile, and batch size as the VAL adapter comparison.
The verifier uses the existing SQLite executor, timeout, and comparison
rules. Each gold query runs once. Its result is shared by all three
systems so a gold timeout affects the same question for each model.
Report overall and per-dataset execution accuracy and database-cluster
95% bootstrap intervals. Report the three paired differences with wins,
losses, ties, and intervals. The primary denominator keeps gold failures.
A sensitivity analysis uses the common executable-gold subset. The report
uses the prespecified bootstrap seed and marginal intervals for each pair.

## Run and preserve the evidence

In the private Kaggle notebook, attach the existing Phase 3 T4 Resume and
Phase 5 GRPO Full Train outputs. Use the [Phase 9 notebook](../notebooks/Phase09_Kaggle_Final.ipynb)
in CPU preflight mode to verify both adapter files per checkpoint and the
TRAIN and VAL manifests. The notebook clones the preregistered tag.

Launch the final notebook version once after confirming sufficient free T4
quota. The runner checks the frozen Git checkout and model revision before
opening the official dev sets. It saves atomic prediction prefixes and
outputs the manifest, gold failure statuses, raw predictions, per-question
scores, and paired comparisons under `/kaggle/working/sqlrl_phase9_final`.
Keep the notebook and raw outputs private. If it stops after consuming
final questions, preserve the run history and any partial results. The
final runner has no rerun or resume option.

## Preflight status on 10 December 2026

Colab declined the free T4 request. Kaggle displayed 52 minutes remaining
with the quota reset on Saturday, 12 December, at 05:30 IST. Scaling the
observed three VAL generation times to the upstream final cohort gives
about 3.69 T4 hours for generation, before setup and SQL verification.
No final data was opened and no final generation was launched. Synthetic
fixtures passed the cohort intake, duplicate removal, adapter integrity,
and paired scoring checks. [Preflight receipt](../results/phase9_preflight_20261210.json)
