# Phase 5 GRPO training and checkpoint selection

The free-tier run uses one visible Tesla T4 and seed 42. It starts from the
verified step-807 SFT adapter and the hardened Phase 4 reward. The schedule
has 300 optimizer steps with four completions per group and a KL coefficient
of 0.04. The run keeps checkpoints at steps 150 and 300.

The candidate pool is a fixed sample of 480 records from the same frozen
12,908-example Spider and BIRD TRAIN corpus used for SFT. Prompts above
2,048 tokens and gold queries that fail the executor are excluded with
recorded reasons. Both datasets are included. This budget-limited run uses
fewer training examples than SFT, so it does not isolate the effect of the
objective under matched example counts. The smoke adapter is excluded from
the starting state.

The pinned archives expose more than one directory for some database
names. Read only the `database` tree for Spider and the `train_databases`
tree for BIRD. Check the SHA-256 of every extracted SQLite file against
the original audit.

Validation generates and executes SQL for both candidates on the same
checksum-verified 2,304 VAL questions and 31 databases. It uses the SFT
generation settings, with the selected checkpoint as the adapter. Checkpoint
selection uses the count of execution-correct answers, with ties going to
the earlier checkpoint. Gold errors remain in the denominator. Training
reward is used only to diagnose the optimizer. Evaluation and selection
use VAL. The subsequent final comparison used only the frozen reference.

[Frozen configuration](../configs/phase5_grpo_full.json) ·
[Reference smoke evidence](../results/phase5_kaggle_smoke_verified_20261207.json)

## Verified result

| Checkpoint | Correct / 2,304 | Execution accuracy and 95% CI |
| --- | ---: | ---: |
| Step 150 | 1,547 / 2,304 | 67.14% [61.27%, 73.44%] |
| Step 300 | 1,549 / 2,304 | 67.23% [61.31%, 73.52%] |

Step 300 was selected by the preregistered VAL count. The selected adapter SHA-256 is `a79a290ddcca1dd42eea81d7963a76ae17ba0d596475ac43836e9f6187c8140b`.

| Baseline on 2,304 VAL questions | Baseline correct | GRPO minus baseline, pp [95% CI] | GRPO wins / losses / ties |
| --- | ---: | ---: | ---: |
| SFT | 1,544 | +0.22 [-0.58, +1.06] | 45 / 40 / 2219 |
| Zero-shot Qwen | 1,492 | +2.47 [+0.89, +4.52] | 231 / 174 / 1899 |

Paired intervals use a 95% database-cluster bootstrap. The receipt includes a shared-gold-success analysis.

Training recorded 1.9352 GPU-hours. The two VAL generations recorded 2.2808 GPU-hours combined. The cash cost was USD 0. VAL was used for checkpoint selection.

This is a single-seed estimate. The interrupted Colab seed 43 run has no
verified VAL score. The additional seeds need fresh TRAIN and VAL runs.
The [matched continuation inputs](../results/phase5_matched_control_inputs_20261212.json)
cover the same 300 TRAIN exposures. The [CPU smoke test](../results/phase4_5_control_cpu_smoke_20261212.json)
checks the implementation only. A matched SFT result still requires training and VAL.

[Verified receipt](../results/phase5_grpo_full_verified_20261207.json) · [Per-step metrics](../results/phase5_grpo_full_steps_20261207.jsonl)

## Comparisons by checkpoint

Each comparison uses the same 2,304 VAL questions and a 95% database-cluster bootstrap interval.

| Checkpoint | Baseline | Baseline correct | GRPO minus baseline, pp [95% CI] | GRPO wins / losses / ties |
| --- | --- | ---: | ---: | ---: |
| Step 150 | SFT | 1,544 | +0.13 [-0.80, +1.05] | 47 / 44 / 2213 |
| Step 150 | Zero-shot Qwen | 1,492 | +2.39 [+0.94, +4.28] | 230 / 175 / 1899 |
| Step 300 | SFT | 1,544 | +0.22 [-0.58, +1.06] | 45 / 40 / 2219 |
| Step 300 | Zero-shot Qwen | 1,492 | +2.47 [+0.89, +4.52] | 231 / 174 / 1899 |

| Checkpoint | Adapter SHA-256 | VAL generation GPU-hours | Cash cost (USD) |
| --- | --- | ---: | ---: |
| Step 150 | e7bcab90b29722960d602f67425861a7bbd38c8375d147ef076d7a6dc67db08f | 1.1582 | 0 |
| Step 300 | a79a290ddcca1dd42eea81d7963a76ae17ba0d596475ac43836e9f6187c8140b | 1.1226 | 0 |

[Paired comparison receipt](../results/phase5_grpo_full_paired_by_checkpoint_20261208.json)
