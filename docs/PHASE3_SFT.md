# Phase 3 SFT on a free Tesla T4

The pinned TRL trainer casts trainable 4-bit PEFT parameters to BFloat16.
The previous FP16 training attempt failed during CUDA gradient unscaling
before saving a checkpoint. For FP16 training, cast only trainable parameters
to FP32 after constructing the trainer and before creating its optimizer.
The quantized model retains its configured NF4 weights and FP16 compute dtype.

The restart uses the original 12,908 training and 2,304 validation records,
the original model revision, LoRA configuration, seed and one-epoch schedule.
Both processed inputs must match their recorded SHA-256 values. Their
stored schema and SQL labels are sufficient for supervised loss. The
execution evaluator still requires the frozen validation SQLite files.

The training run records the first confirmed adapter update, saves its full
trainer checkpoint and continues the same optimizer schedule. Periodic
checkpoints contain the adapter, optimizer, scheduler, RNG and FP16 scaler
state. A session time limit requests a checkpoint at an optimizer boundary.
The final adapter is selected after the full epoch.

Set up the locked environment using `requirements-free.lock` and place the
two verified JSONL inputs under `data/processed`. Run from the project root.

```sh
PYTHONPATH=src python -m sqlrl.train_sft.run \
  --config configs/free_batch8_v2/sft_t4_resume.json --session-seconds 7500
```

Resume using the same source commit, config and data with
`--resume-from-checkpoint` pointing to the newest complete trainer checkpoint.
The training GPU-hour report sums recorded trainer sessions. An unexpected
runtime loss is counted through the most recent recorded step.

[TRL 1.17.1 implementation](https://github.com/huggingface/trl/blob/v1.17.1/trl/trainer/sft_trainer.py#L947)

## CUDA verification

A synthetic Qwen3 fixture used the locked TRL, PEFT and CUDA stack on a Tesla
T4. The trainer had BFloat16 trainable weights before the correction and
FP32 trainable weights after it. Two optimizer steps changed the adapter
weights and produced a checkpoint with adapter, trainer, optimizer,
scheduler, RNG and scaler state. The fixture supplies a precision and
checkpoint check. Full-epoch validation accuracy is pending.
[Saved smoke-test result](../results/phase3_t4_precision_smoke_20261129.json)

## First full-model checkpoint

The restarted Colab run verified the frozen input hashes, initialized the
pinned Qwen model on a free Tesla T4 and passed the 120 tests. The first
weight-changing optimizer update occurred at step 2 of 807. The step 2 ZIP
was checked against its manifest and contains the full trainer state, including
the optimizer, scheduler, RNG and FP16 gradient scaler. The checkpoint was
verified within the runtime. The full epoch and validation results are pending.
[Run receipt](../results/phase3_t4_first_checkpoint_20261129.json)

## Verified checkpoint copy outside Colab

The step 20 checkpoint ZIP was downloaded and its SHA-256 matched the
verified Colab archive byte for byte. The run had reached step 40 of 807
at the next recorded check. The full epoch and validation remain pending.
[Backup and progress receipt](../results/phase3_t4_checkpoint_backup_20261129.json)

## Restore after a runtime ends

Keep the verified checkpoint ZIP and its exported SHA-256. Use a clean
checkout whose training source matches the archive. Put the two frozen
processed JSONL inputs at the paths in the training configuration. The
trainer checks their SHA-256 hashes again on resume.

```sh
python scripts/restore_t4_checkpoint.py /path/to/checkpoint.zip --sha256 "$checkpoint_sha256"
PYTHONPATH=src python -m sqlrl.train_sft.run \
  --config configs/free_batch8_v2/sft_t4_resume.json \
  --resume-from-checkpoint "$verified_checkpoint_directory" --session-seconds 7500
```

Use the `checkpoint` field printed by the restore command as
`verified_checkpoint_directory`. The restore validates the archive manifest,
source bytes, configuration and each member hash before publishing the run
directory. The downloaded step 20 ZIP passed the restore test in a fresh
checkout. A second restore preserved the existing trainer state, and a
wrong ZIP digest was rejected.
[Restore receipt](../results/phase3_t4_checkpoint_restore_20261129.json)

## Step 20 restored on a free T4

The recovery bundle, frozen input files, and full step 20 trainer state passed
their SHA-256 checks on a fresh Colab T4. The trainer started with the original
model, configuration, and seed. Checkpoint continuation is queued for the
active runtime. After the full epoch, the evaluation checks every frozen VAL
SQLite snapshot before generating and scoring the SFT predictions.
[Run receipt](../results/phase3_t4_resume_20261204.json)

The resumed trainer reached step 88. Colab verified the complete step-80
trainer checkpoint and packaged it with the frozen inputs in a recovery ZIP.
The runtime ended before a durable copy of that bundle was verified.

On 5 December the trainer resumed on a fresh free T4 from the verified
step-20 recovery ZIP. The original training and validation inputs passed
their SHA-256 checks. The notebook restarted database preparation and queued
checkpoint continuation and the full VAL evaluation. Drive authorization
remains unavailable in the replacement runtime.

The replacement passed step 35 of 807 and verified a full step-30 checkpoint.
The recovery ZIP includes the frozen inputs and the optimizer, scheduler,
gradient scaler, RNG and adapter state. Verification completed within the
Colab runtime. The download did not complete during the check.
[Step 30 receipt](../results/phase3_t4_resume_20261204.json#L42)

The replacement trainer reached step 90 and verified its new recovery ZIP
in Colab. A copy in Windows Downloads matched the archive byte count and
SHA-256. The validation preflight checked all 31 required SQLite files
for 2,304 VAL examples against the frozen SHA-256 digests. It found no missing
files or checksum mismatches. The final adapter and validation scores remain
pending.
[Checkpoint and validation preflight receipt](../results/phase3_t4_resume_20261204.json#L57)

## Recovery point after the GPU session ended

The 5 December snapshot at 12:49 IST recorded step 113 of 807 and showed
step 110 as the latest complete checkpoint inside Colab. A later connection
check found the runtime disconnected. Colab declined a new free T4 allocation
under its GPU usage limit.

The newest verified external recovery bundle is
`sqlrl-phase3-recovery-step-90.zip` in Windows Downloads. Its outer ZIP,
inner checkpoint ZIP, both frozen inputs, all 21 manifest-listed checkpoint
files, and pinned training source hashes were checked. Resume the existing
807-step schedule from checkpoint 90 when a free T4 is available. The final
adapter, full VAL evaluation, and complete GPU-hour accounting are pending.
[Run verification](../results/phase03_verification_20261205.json)

## Resume on a free Kaggle T4

The [Kaggle continuation notebook](../notebooks/Phase03_Kaggle_SFT_Resume.ipynb)
installs the locked environment and saves trainer checkpoints as private
notebook output. Attach the step-90 recovery bundle for the first session.
Attach the prior private notebook output for the next session.

Use the private notebook with internet enabled and the **GPU T4 ×2**
accelerator. Expose only GPU 0 so the run retains its single-GPU trainer
configuration. The documented Kaggle GPU session limit is 12 hours, so
allow time to verify and save an output before it ends. A timed segment
pauses at an optimizer boundary and writes a resumable checkpoint.
[Kaggle notebook limits](https://www.kaggle.com/docs/notebooks) ·
[PyTorch CUDA environment variables](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html)

Clone the repository into temporary Kaggle disk and install
`requirements-free.lock` with the CUDA 12.6 wheel index and Python 3.12.
Mount the recovery ZIP through a private notebook input and pass its verified
SHA-256. To persist the run, link `results/phase3_t4_sft` to a folder in
`/kaggle/working` before restoring the archive. Keep raw SQLite files outside
`/kaggle/working`.

The private Kaggle notebook allocated its free T4 runtime and passed a CUDA
kernel check in the locked environment. The draft session was stopped after
the check. Training can resume once the verified recovery ZIP is attached.
[Kaggle preflight receipt](../results/phase3_kaggle_preflight_20261205.json)

```sh
python scripts/restore_t4_bundle.py "$recovery_zip" --sha256 "$recovery_sha256"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m sqlrl.train_sft.run \
  --config configs/free_batch8_v2/sft_t4_resume.json \
  --resume-from-checkpoint "$verified_checkpoint_directory" --session-seconds 21600
```

Use the `checkpoint` field printed by the restore as
`verified_checkpoint_directory`. For a subsequent session, restore the saved
private Kaggle output and resume the newest full checkpoint. After the final
epoch, verify all 31 VAL database hashes before generating and scoring all
2,304 responses with the saved SFT evaluation profile.
