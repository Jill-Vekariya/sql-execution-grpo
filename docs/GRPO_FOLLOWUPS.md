# GRPO follow-up runs

The completed Phase 5 and first Phase 6 runs are the reference. The
follow-up runs use the original TRAIN and VAL manifests, the verified SFT
adapter, and the Phase 5 model revision, precision, generation settings,
checkpoint steps and validation procedure.

| Trial | Change from Phase 5 |
| --- | --- |
| without-valid-and-length | Remove the validity bonus and output-length penalty from the reward total. Retain the output limit, timeout penalty, format term and hardened execution credit. |
| lower-kl | Change the KL coefficient from 0.04 to 0.02. Keep the rollout group at four. |
| seed-43 | Set the training and data seed to 43. |
| seed-44 | Set the training and data seed to 44. |

The two ablations use seed 42 and verify the accepted cohort and every
optimizer-step question ID against the published Phase 5 training receipt.
The additional seeds use the same eligibility rules and sampling procedure
with a different seed. Their candidate order and rollout draws can differ.

Training and validation are separate stages. Validation checks both
checkpoint adapters before generating on the frozen 2,304-question VAL
split. The earlier step wins ties on execution-correct count. Compare the
same question IDs against Phase 5 at matched steps and at the selected
checkpoint. Report measured GPU-hours, cash cost and the provider.

## Reward ablation result

The seed 42 run without validity and length terms selected step 300 on
the 2,304-question VAL split. Step 300 scored **66.93%** (95% CI 60.74%
to 73.24%), and step 150 scored **66.67%** (95% CI 60.64% to 72.94%).
Against the selected Phase 5 checkpoint, step 300 won 14 questions and
lost 21. The paired change was **−0.30 percentage points** (95% CI −0.94
to +0.19). The interval includes zero.

Training took **1.83 GPU-hours** and generating predictions for both
checkpoints took **2.37 GPU-hours**. Kaggle's free allocation cost **USD 0**.
The CPU verifier reproduced both scores, their intervals, and the checkpoint
selection from the saved VAL artifacts.
[Aggregate receipt](../results/phase6_reward_ablation_val_verified_20261212.json)

## Lower-KL training result

Kaggle TRAIN version 381873179 finished all 300 steps with seed 42 and
KL coefficient 0.02. It saved checkpoint steps 150 and 300. The run
used 2.034 TRAIN GPU-hours and cost USD 0. The saved configuration and
logs match the manifest hashes, and the 1,200 recorded rewards
reproduce the 300 step summaries. The saved VAL results below determine checkpoint selection.
[TRAIN receipt](../results/phase6_lower_kl_train_verified_20261213.json)

Both adapter configs and both trainer states match the Kaggle manifest
byte for byte by SHA-256. The final trainer state preserves the first
150 log entries. Before generation the VAL runner also verifies the
mounted adapter weights for both checkpoints. The browser did not
provide a weight file for an independent byte check.
[Checkpoint metadata receipt](../results/phase6_lower_kl_checkpoint_metadata_20261213.json)

### Matched TRAIN comparison

Compare seed 42 on the same 294 training questions. Exclude six steps
from both runs because the lower-KL run could not execute the gold SQL
on those steps. Each question had four sampled completions.

| TRAIN metric | Phase 5, KL coefficient 0.04 | Lower-KL, coefficient 0.02 |
| --- | ---: | ---: |
| Execution points awarded | 737 / 1,176 (62.67%) | 717 / 1,176 (60.97%) |
| Mean logged KL | 0.001070 | 0.000764 |
| Mean output tokens | 47.80 | 47.83 |

The lower-KL run earned more execution points on 36 questions, fewer on
48, and tied on 210. The outputs were sampled during training as each
policy changed. Use the frozen VAL evaluation to compare the saved
checkpoints.
[Matched TRAIN comparison](../results/phase6_lower_kl_train_comparison_20261213.json)

Reproduce the comparison on CPU with the private version 381873179 step log.

```sh
uv run --no-sync python scripts/compare_lower_kl_train.py /path/to/lower_kl_train/run/steps.jsonl
```

On 13 December 2026, the project owner approved running the free Kaggle
follow-ups alongside the separate Gemini VAL baseline. Run fresh TRAIN
and VAL for seeds 43 and 44 in order. Keep the old Colab checkpoint in Colab. Use one free Kaggle
GPU job at a time and check current quota, active jobs and hardware before
each stage. The few-shot cost pass follows the seed runs. The
counterfactual and matched SFT controls follow that pass.

### Verified lower-KL VAL result

Kaggle VAL version 382153573 evaluated both checkpoints on the 2,304
frozen project validation questions from 31 databases. Step 150 scored
1,530 / 2,304 (66.41%). Step 300 scored 1,541 / 2,304 (66.88%) and was
selected. Against the selected Phase 5 reference it had 14 wins, 22 losses
and 2,268 ties, a difference of −0.35 percentage points (95% database-cluster
bootstrap CI −0.84 to +0.17). Validation used 2.443 GPU-hours for generation
and cost USD 0.

[CPU-verified VAL receipt](../results/phase6_lower_kl_val_verified_20261213.json)

### Verify the saved lower-KL VAL run on CPU

Once both checkpoints have saved results, point the verifier at the
private lower-KL VAL manifest and the verified Phase 5 VAL manifest.
It checks the pinned TRAIN link, both checkpoint digests as recorded in
the VAL receipt, the saved VAL file digests, the complete question order,
the database snapshots, and the ordered prompts and generation settings.
It recomputes both checkpoint scores and the paired database-cluster
bootstrap from saved per-question verdicts. It saves aggregate results
without running the model or executing SQL again.

```sh
uv run --no-sync python scripts/verify_lower_kl_val.py \
  --validation-manifest "$LOWER_KL_VAL_MANIFEST" \
  --reference-manifest "$PHASE5_VAL_MANIFEST" \
  --output "$PRIVATE_OUTPUT/lower_kl_val_verified.json"
```

### Verify each fresh seed run on CPU

After a fresh Kaggle TRAIN and VAL run finishes, verify seed 43 or 44
against the pinned Phase 5 reference. The verifier checks the complete
TRAIN receipt and both adapter files, frozen VAL prompts and database
snapshots, scores and checkpoint selection. It reproduces the saved
bootstrap using the run's seed and writes paired comparisons with seed 42.
Save the aggregate receipt and keep the input artifacts private.

```sh
uv run --no-sync python scripts/verify_grpo_seed_val.py --seed 43 \
  --training-manifest "$SEED_TRAIN_MANIFEST" \
  --validation-manifest "$SEED_VAL_MANIFEST" \
  --reference-manifest "$PHASE5_VAL_MANIFEST" \
  --output "$PRIVATE_OUTPUT/seed43_val_verified.json"
```

### Verified fresh seed 43 results

The fresh Kaggle seed 43 run trained for 300 steps. Independent CPU
verification matched the saved predictions, adapter checksums and Phase 5
reference on the same 2,304 frozen VAL questions from 31 databases.

| Checkpoint | Correct | Execution accuracy | 95% database-bootstrap CI |
| --- | ---: | ---: | ---: |
| Step 150 | 1,560 / 2,304 | 67.71% | 61.73% to 74.51% |
| Step 300 (VAL-selected) | 1,565 / 2,304 | 67.93% | 61.85% to 74.71% |

The selected checkpoint had 52 wins, 36 losses and 2,216 ties against
the selected Phase 5 seed 42 checkpoint. The paired gain was 0.69
percentage points (95% database-bootstrap CI 0.00 to 1.46). The interval
includes zero. Training used 1.859 GPU-hours and VAL generation used 2.268
GPU-hours, with USD 0 cash cost.

[CPU-verified seed 43 receipt](../results/phase5_seed43_val_verified_20261215.json)

### Verified fresh seed 44 results

Independent CPU verification confirmed 1,543 of 2,304 correct at step 150
(66.97%) and 1,550 at the VAL-selected step 300 (67.27%). The selected
checkpoint had 42 wins, 41 losses and 2,221 ties against Phase 5 seed 42.
The difference was +0.04 percentage points (95% database-bootstrap CI
−0.74 to +0.79). Training took 1.815 GPU-hours and VAL generation for both
checkpoints took 2.352 GPU-hours. The cash cost was USD 0.
[Seed 44 aggregate](../results/grpo_followup_summary_20261220.json)

## Historical checkpoint recovery test

Keep the step 150 archive private with its recorded SHA-256. It contains the
LoRA adapter, optimizer, scheduler, FP16 scaler, random state, frozen TRAIN
cohort and the first 150 steps of logs. Point the follow-up runner at a
fresh output directory on a free T4.

```sh
PYTHONPATH=src python scripts/run_colab_grpo_followup.py training seed-43 \
  --inputs /path/to/verified-inputs --output /path/to/new-training-output \
  --resume-archive /path/to/checkpoint150.zip \
  --resume-archive-sha256 "$CHECKPOINT_SHA256" --free-runtime-confirmed
```

Recovery verifies the archived configuration, source files and log prefix,
then passes step 150 to the pinned Transformers Trainer resume API. The
original initialization is loaded again to reconstruct the frozen KL reference
adapter. The reported GPU-hours combine a lower bound through step 150 with
measured wall time inside the resumed Trainer loop. Any work after the saved
checkpoint that was lost to a disconnect is accounted for separately when
measurable. A restored GPU run still needs its own training receipt and full
VAL evaluation.

The runner uses buffered HTTP byte ranges for the pinned BIRD official-TRAIN
database archive to reduce requests for large members. It verifies each
restored SQLite file against the original data audit checksum.

[Checkpoint recovery test receipt](../results/phase5_checkpoint_recovery_tests_20261209.json)

On 9 December 2026, Kaggle showed 51 minutes of GPU quota. The Colab
account showed zero compute units and connected to a free T4. Colab
displayed an estimated runtime of up to 4 hours 30 minutes. This estimate
can change. Use a verified free allocation for each stage.

Phase 9 has finished. These follow-ups never use official dev and cannot
change the [frozen three-system comparison](../results/phase9_verified.json).

## Run the reward ablation on Kaggle's free quota

On 10 December 2026, the Kaggle editor showed 29 hours 8 minutes used out
of 30 hours. It showed the next reset on 12 December 2026 at 05:30 IST.
The matched reference used 1.94 training GPU-hours and 2.28 GPU-hours
for both VAL generations. Check the available free quota and T4
allocation before each stage. Run the reward ablation first.

Attach the verified private SFT output and Phase 5 TRAIN output as Kaggle
inputs. Use the same source commit for TRAIN and VAL. Save the completed
TRAIN notebook output as a private version and attach it to the VAL job.

```sh
PYTHONPATH=src python scripts/run_colab_grpo_followup.py training without-valid-and-length \
  --provider kaggle --inputs /kaggle/input --output /kaggle/working/reward_ablation_train \
  --work-dir /kaggle/temp/reward_ablation_train --free-runtime-confirmed

PYTHONPATH=src python scripts/run_colab_grpo_followup.py validation without-valid-and-length \
  --provider kaggle --inputs /kaggle/input --output /kaggle/working/reward_ablation_val \
  --work-dir /kaggle/temp/reward_ablation_val --training-manifest "$TRAINING_MANIFEST" \
  --free-runtime-confirmed
```

Set `TRAINING_MANIFEST` to the mounted `colab_grpo_manifest.json` from
the completed TRAIN notebook output. The follow-up runner verifies the
required input hashes and the original question schedule. Repeat with `lower-kl`
and separate output directories when the free quota can cover both stages.

[Observed Kaggle quota](../results/grpo_followup_free_gpu_quota_20261210.json)

## Matched SFT and strict reward controls

For a matched-example comparison, recover the ordered question IDs from the
verified Phase 5 step log and check them against the frozen eligible TRAIN
manifest. Start a supervised continuation from the same step-807 SFT adapter,
using the gold SQL for exactly those question exposures. Evaluate both arms
on frozen VAL. Report example exposures, optimizer steps, tokens and GPU-hours
separately because matching the questions does not match the computational
budget of the two objectives.

The private matched-input audit verifies **300 distinct TRAIN examples**
in reference rollout order. Attach that output and the verified Phase 3
SFT output. The preparation command verifies both mounts on CPU and
writes a config for a one-epoch, sequential continuation with one example
per optimizer step.

```bash
PYTHONPATH=src python scripts/prepare_matched_sft.py \
  --config /kaggle/working/matched_sft_config.json \
  --output /kaggle/working/matched_sft
PYTHONPATH=src python -m sqlrl.train_sft.run --config /kaggle/working/matched_sft_config.json
```

Run training on a verified free T4 using the locked GPU dependencies.
Evaluate the saved adapter on the same frozen VAL cohort and generation
settings as Phase 5. The CPU smoke test verified ordered sampling and
adapter updates on a tiny fixture.

The matched SFT continuation completed 300 optimizer steps on the 300
reference TRAIN questions. Its saved predictions scored 1,538 of 2,304 on
VAL (66.75%, 95% database-bootstrap CI 60.52% to 73.25%). Against the Phase 5
GRPO checkpoint it had 37 wins, 48 losses and 2,219 ties. The paired difference
was −0.48 percentage points (95% CI −1.36 to +0.55). The interval includes
zero. Training took 0.234 GPU-hours, generation took 4,031.28 seconds, and
cash cost was USD 0. Matching the TRAIN questions controls exposure to those
questions while compute differs between the two objectives.
[Matched SFT aggregate](../results/grpo_followup_summary_20261220.json)

The `counterfactual-reward` follow-up uses the strict row-cap scorer for
the matched Phase 5 TRAIN schedule and adds the verified duplicate-carrier
snapshot for the documented Spider question. Before training, the runner
checks the original snapshot, SQLite integrity and schema, and reproduces
the shortcut rejection. The alternate covers one reference exposure at
step 39. The 300-step TRAIN run completed in 1.905 GPU-hours for USD 0,
and independent CPU verification confirmed both saved checkpoints.

Independent CPU verification confirmed the strict run's saved results on
2,304 frozen VAL questions from 31 train-source databases.

| Checkpoint | Correct | Execution accuracy | 95% database-bootstrap CI |
| --- | ---: | ---: | ---: |
| Step 150 | 1,535 / 2,304 | 66.62% | 60.60% to 72.92% |
| Step 300 (VAL-selected) | 1,542 / 2,304 | 66.93% | 60.84% to 73.25% |

Against Phase 5 step 300, the selected checkpoint had 14 wins, 21 losses
and 2,269 ties. The paired difference was −0.30 percentage points (95%
database-bootstrap CI −0.95 to +0.29). The interval includes zero.
Validation generation took 2.341 GPU-hours, and validation took 9,263.66
seconds from manifest start to completion. The cash cost was USD 0.
[Strict TRAIN and VAL aggregates](../results/grpo_followup_summary_20261220.json)

[Matched-input receipt](../results/phase5_matched_control_inputs_20261212.json) ·
[CPU smoke receipt](../results/phase4_5_control_cpu_smoke_20261212.json)

[Reference training protocol](PHASE5_GRPO_FULL.md) ·
[Counterfactual evidence](PHASE4_REWARD.md)
