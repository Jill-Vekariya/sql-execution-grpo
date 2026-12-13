# Decisions

## D001 — Scope and authority
The user authorized uninterrupted work through Phases 0, 1, 2 and 3 and a GitHub
push. Phases 4–10 remain future work. Use a new repository so existing projects
are unaffected. Record blocked work rather than asserting runs happened.

## D002 — Model and compute
Choose Qwen/Qwen3-4B-Instruct-2507, with its Hub commit pinned in configs.
Qwen3.5-4B is the newer alternative considered. This is a compatibility and
experimental-simplicity choice, not measured evidence of superior SQL accuracy.
The detected laptop has Intel integrated graphics and 16 GB RAM, no CUDA GPU.
Use WSL Linux for enforced process limits. No paid cloud GPU or API allowance
was supplied; paid jobs are not provisioned. The frontier model remains unset.

## D003 — Data version and splits
Use Spider **1.0**, not Spider 2.0, and original BIRD-SQL 2023 TRAIN annotations.
Do not silently replace BIRD training with its later filtered 6,601-example
subset. Select 15% of each training corpus's database IDs for project validation
with seed 42, then remove normalized duplicate questions, preserving validation.
The normalizer uses Unicode NFKC, casefold and collapsed whitespace. It does
not claim to identify paraphrases. Train/val database identifiers are disjoint;
available file hashes also must be disjoint across those splits.

## D004 — Final-set access and the audit conflict
Reserve both official dev sets for the single Phase 9 final evaluation. Do not
open their questions, gold SQL or database contents in Phases 0–3. The ZIP central
directory may be read to locate TRAIN members, but no dev/test member is opened.
Spider's shared tables.json contains schema metadata; only TRAIN database
metadata is retained. Final split checksums and cross-final question deduplication
cannot honestly be completed without accessing the sealed data. Their manifest
fields therefore remain explicitly pending. This resolves the conflicting
requests in favor of keeping the final evaluation unseen. The Phase 9 protocol
must disclose any discovered overlap without retuning the frozen model.

## D005 — Download budget versus research corpus
Training metadata is fully audited. Initially cap selective database downloads
for practical local verification; sources logs identify every omitted DB.
Missing DBs do **not** silently become a smaller research corpus: benchmark
generation and SFT fail preflight until the declared corpus is available.
Gold-audit results report both the available-data and entire-corpus denominator.

## D006 — SQLite protection
Each query runs in a fresh Python interpreter with a read-only immutable URI,
SQLite authorizer, disabled extensions, query-only mode, address-space/CPU/file
limits, progress interrupt, parent wall timeout and bounded rows/result bytes.
No partial result is scored as correct. WAL snapshots are rejected. SQL parsing
is also done inside the child, so parser CPU/memory abuse cannot stall the
training process before SQLite runs. Linux/WSL is required; unsupported platforms
fail closed. These protections target SQL on
trusted benchmark DBs, not OS-level isolation against malicious database files
or SQLite engine exploits. Hash static database files before use.

A measured audit with SQLGlot imported separately in every child increased
startup overhead and timeout counts. The final executor therefore uses a small
SELECT/WITH prefix check and SQLite's own parser inside the bounded child;
SQLite's authorizer and read-only URI remain the enforcement boundaries. Full
SQLGlot AST parsing is used for result-order/reward analysis, not for starting
each executor process. Both earlier audit versions are retained.

## D007 — Comparator contract
Columns retain their positional meaning; aliases are irrelevant. Column count
is checked even for empty results. Preserve duplicate rows (bag semantics).
Enforce row order only for the outer gold ORDER BY. Nested ORDER BY and window
ORDER BY do not define outer result order. Gold ordering ties remain a limitation:
this contract can reject a different valid ordering within tied keys. NULL equals
NULL, not zero/empty string. SQLite numeric values use rtol=1e-6, atol=1e-8;
text is not coerced to a number. Integer/integer and mixed integer/float answers
must be exactly equal; only float/float comparisons receive tolerance, so a
nearby large integer cannot exploit relative tolerance. Nonfinite floats are
rejected. Unordered
approximate matching uses one-to-one bipartite matching, capped at 500 rows when
exact bags differ; exceeding that cap is a recorded comparison failure.
This stricter metric differs from official benchmark evaluators and is named
explicitly; no leaderboard-comparable claim is made.

## D008 — Prompts and baselines
Use schema DDL, question, BIRD evidence when supplied, and exactly one SQL fence.
Do not include sample values: this reduces retrieval variability and avoids
query-answer leakage through sampling. BIRD may suffer without value grounding;
the same policy applies to every system. Few-shot uses three deterministic
examples from distinct TRAIN databases; their IDs are saved. The same validation
questions, schema and evidence are used across systems. Greedy local generation,
512 completion tokens and a 4096-token prompt limit are fixed in configs;
overlength prompts are failures, not silently truncated or omitted.

## D009 — Uncertainty and cost
Use 2,000 percentile bootstrap replicates resampling databases, seed 42.
Report query-weighted accuracy; resampling databases respects cross-question
dependence. One/small numbers of databases yield weak intervals and must be
disclosed. Paired differences use the same resampled database groups.
Unknown token counts/costs are null, never zero. Local inference cost requires
hardware rate and time; the script does not invent a dollar rate.

## D010 — SFT
One CUDA device, one preregistered epoch, LoRA rank 16/alpha 32/dropout 0.05 on Qwen attention and
MLP projections; completion-only loss, no packing, BF16, batch 1, accumulation 16,
learning rate 2e-4. All values are in configs. Overlength training examples are
excluded with IDs/counts saved rather than truncating the gold answer. The SFT
reference uses the final epoch; intermediate validation loss is diagnostic only.
Execution evaluation follows using the common generator/verifier. Model
training, successful adapter saving and validation EX are distinct milestones.

## D011 — Provisional reward and cheating
Reward code exists and is tested before any training. Phase 4 has not finalized
the RL reward. Execution is 1; valid bonus 0.02; format +0.01/-0.01; timeout/huge
output -0.05. Robust mode withholds execution credit for unverified empty results
and obvious table-free/literal-only answer shortcuts. Raw single-snapshot EX is
logged separately. These heuristics can reject legitimate queries and do not
prove semantic equivalence or eliminate hardcoding. Counterfactual/test-suite
databases are the planned stronger check. No RL reward-improvement claim exists.

## D012 — Dependencies
Check official model cards, TRL SFT/GRPO documentation, PEFT LoRA documentation,
SQLGlot docs and SQLite authorizer docs before implementing. Pin exact direct
versions and a transitive uv.lock. Newest independent package versions are not
assumed compatible: TRL 1.17.1's vLLM extra requires vLLM<0.33; vLLM 0.32 requires
Transformers<5.20 and Torch 2.13.0. Use the resolved matrix and save resolver logs.
GPU execution remains unverified until a real GPU smoke test succeeds.

## D013 — Shared training eligibility
Keep raw train/val manifests intact. Before benchmark training, freeze an
additional train_eligible manifest using only training gold execution status
and the pinned tokenizer's declared SFT context budget. The same eligible IDs
are the SFT, future RL and few-shot training pool. Exclusions are saved with
their reasons and checksums; original labels are never rewritten. This favors
examples supported by the executor/resource budget and can change the query-type
distribution. Report that limitation. Validation is not filtered: nonexecuting
gold remains visible in the evaluation denominator and gold-error count.

## D014 - Resume verification, 18 November 2026

Recheck the existing checkout rather than recreate the project. The fresh audit
verifies saved train/val/eligible manifest hashes, database/question disjointness,
and 111 passing CPU checks without touching held-out content. Existing locks,
model revision, prompts, training parameters, and partial run artifacts remain
unchanged. See results/resume_audit_20261118/summary.json.

The latest saved GPU progress is historical. Verify the newest private backup
and a current free runtime before resuming a prefix or claiming current progress.
A passing verifier suite is not completed Phase 2 inference or Phase 3 SFT.

The current request explicitly requires a model choice before GPU work.
Recommend retaining Qwen3-4B-Instruct-2507 for continuity; offer Qwen3.5-4B
as a newer, separately configured experiment. No SQL best-model claim is made.
The existing zero cash budget remains the ceiling pending any user amendment.

Spider 1.0's official test is public according to the maintainer page.
Keep official dev as the existing final cohort; correct the earlier hidden-test
rationale rather than change the experiment after partial model generation.
Final checksum/dedup work remains pending under D004.

## D015 - Delegated model choice, 18 November 2026

The user delegated the choice ("best for me i trust you"). Retain the pinned
Qwen3-4B-Instruct-2507 and student_free_nf4_fp16_batch8_v2 configuration,
seed 42, unchanged cohorts, and zero cash budget. This chooses continuity
and verified integration, not a claim of best measured SQL capability.

The saved Colab notebook has later historical progress than the repository
handoff: 1,448/2,304 zero-shot predictions at 2026-11-07T10:46:40 UTC.
The newest actual backup remains unverified. A fresh free T4 connected and
ran the original source cell with the expected source hash; no new benchmark
generation or SFT restarted. Details: results/continuation_choice_20261118.json.

Automatic approval review rejected the clean-notebook upload to Google Colab
and the notebook's Allow prompt for Google Drive AND Google Cloud data.
These actions remain blocked; do not route them through another mechanism.
Explicit owner approval for that payload/destination and exact access scope
is needed before resuming backup restoration. Earlier approval records are
retained as history, not treated as a way to bypass these current rejections.

## D016 - Imported baseline evidence and resumed work, 18 November 2026

The user's subsequent "done" resolved the precise clean-notebook upload and
Drive/Google Cloud authorization handoffs. The clean notebook was uploaded and
the existing standard auth completed. The archive was restored and verified
before restarting the private backup worker. No new access scope or paid
resource was added beyond the disclosed approval.

The restored full zero-shot run is reportable: all 2,304 predictions, config,
environment, execution scores and summary were exported and hashed. A separate
CPU replay reproduces the entire summary, including the seeded database-cluster
bootstrap interval. Imported files remain immutable; later live progress is
recorded separately. No incomplete-prefix accuracy is reported.

The laptop's stale BIRD metadata fallback schemas were replaced only after the
saved prompt schemas reproduced the full validation file SHA256 exactly.
Question/evidence/gold/ID fields were unchanged. The stale local file is kept,
and results/validation_schema_investigation_20261118.json documents the proof.
Do not waive data pins just because a file has the right IDs or row count.

Keep the same frozen model, quantization, source, prompts, seed and full cohorts.
TRAIN reconstruction passed, and the bounded controller resumed few-shot
generation rather than regenerating the completed zero-shot run. No checkpoint
selection, training hyperparameter or reward was changed after seeing VAL.
Costs remain null where unmeasured. A free-GPU price setting alone does not
justify inventing measured inference cost. Shared batch latency must be labeled.

## D017 — Resume evidence and gold failure accounting, 19 November 2026

Keep the delegated model/revision, NF4/FP16 profile, seed, cohorts and zero cash
budget fixed. Saved outputs are replayed separately from new benchmark execution.
The fresh baseline replay also checks the processed VAL bytes; it neither
executes benchmark SQL nor calls a model. Final-test content stays sealed.

Classify every saved gold failure exactly once before discussing the missed
near-100-percent execution target. The new diagnostic report preserves every
case ID and source hash, separates resource limits from SQLite errors, and
does not infer annotation noise from an error alone. Regression checks reject
dropped or relabelled failures. No cohort or metric changes follow from it.

The current notebook restore reached the same Drive/Google Cloud prompt,
but automatic approval review rejected Allow for missing action-time confirmation.
Preserve that blocker and the exact scope; do not bypass it through shell,
Drive API credential extraction or a different upload mechanism. Neither
historical notebook output nor the user-reported 872-answer count establishes
the newest backup's current progress. See results/resume_20261119.json.

## D018 — Verified restoration and lossless result storage, 20 November 2026

The owner's yes authorized the exact disclosed private-notebook Drive and
Google Cloud access. Restore/auth completed; archive and member hashes were
verified before restarting backups or TRAIN preparation. The restored 1,552
few-shot answers preserve the previously imported 600-answer prefix byte for
byte. Operational source hashes and all experiment settings remain fixed.

New dated imports preserve old evidence. Prediction JSONL may be stored as
lossless gzip to avoid repeatedly committing large prompt text. The import
manifest records both stored and uncompressed hashes. scripts/verify_saved_run.py
supports plain/gzip artifacts, requires the complete ordered VAL cohort, checks
generation/evaluation input hashes, and replays saved database-bootstrap metrics.
It does not execute SQL or establish new model accuracy from an incomplete run.

## Phase 0 verification and continuation constraints (2026-11-29)

Keep `Qwen/Qwen3-4B-Instruct-2507` at revision
`cdbee75f17c01a7cc42f958dc650907174af0554`. Its non-thinking chat template
supports SQL-only answers, and the pinned checkpoint preserves the comparison
with the existing zero-shot and few-shot generations. Qwen3.5-4B is the
newer 4B alternative and would require new comparator runs. The model cards
do not establish relative SQLite execution accuracy on this validation split.

Use only a free Colab Tesla T4 for SFT and only the existing
`gemini-3.8-flash` configuration on the free tier with billing disabled.
The spending limit is USD 0 for compute and USD 0 for hosted inference.
Obtain approval at each phase boundary before starting the next phase.

The TRAIN and VAL manifest hashes, normalized question hashes and database
memberships were checked against the existing audit. The eligible TRAIN
manifest hash and subset membership were also checked. Official dev remains
reserved for Phase 9.
See [the verification receipt](../results/phase0_reverification_20261129.json).

See the model cards for [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).

## Phase 1 gold-query replay (2026-11-29)

Preserve the original gold SQL, executor limits, result comparator, and VAL
denominator. Replaying a gold failure on a byte-matching snapshot can establish
the recorded failure mechanism. A rewritten query would require a separate
annotation review and would change the comparison with the existing baseline.
The [replay evidence](../results/gold_recheck_20261129.json) records coverage and the checksums
used for the replays.

The 9 December replay uses the original limits on every available case and
applies the pre-existing, bounded diagnostic limits to cases originally flagged
for resource use. Both outcomes enter the replay receipt. The primary audit
continues to use the original query outcomes and frozen denominator.
[Paired replay receipt](../results/phase1_gold_diagnostic_closeout_20261209.json)

## Phase 2 validation reporting (2026-11-29)

Record paired database-bootstrap comparisons on the frozen VAL questions.
The Spider difficulty breakdown uses the pinned official hardness rules on
the original parsed SQL. BIRD VAL difficulty stays unknown because the
original BIRD TRAIN annotations lack difficulty labels. Publish aggregate
metrics and retain the full evidence separately. [Aggregate results](../results/phase2_val_aggregates_20261129.json)

The 9 December hosted recheck uses the same Gemini alias, system message,
VAL prompt and generation settings. It sends the first request and one retry
on the confirmed Free project. An offline check verifies ordered prompt
fingerprints against the archived Qwen zero-shot messages. The hosted VAL
score requires all 2,304 predictions.
[Hosted recheck receipt](../results/phase2_gemini_val_recheck_20261209.json)

## Phase 3 Tesla T4 precision (2026-11-29)

Keep the original run's NF4 base and FP16 compute. Restore FP32 only for the
trainable adapters after TRL creates them, before the FP16 optimizer stage.
Use the original one-epoch schedule and exact TRAIN/VAL hashes. Save the first
verified update and periodic resumable checkpoints.
[Saved smoke-test result](../results/phase3_t4_precision_smoke_20261129.json)

## Phase 0–3 consolidation (2026-12-05)

Keep Qwen3-4B-Instruct-2507 and its pinned revision for both prompting and
SFT so the comparison retains the same starting weights. Keep the frozen
cohort, seed, optimizer schedule, and zero cash budget. Resume from the
newest checksum-verified external trainer state. Publish metrics, checksums,
and recovery instructions. Store raw recovery weights and optimizer state
with the desktop recovery bundle.
[Run verification](../results/phase03_verification_20261205.json)

## Phase 3 validation recovery (2026-12-06 IST)

Use the verified final-epoch adapter from the private Kaggle version 4 output
for validation. GPU generation reads only the frozen prompts and the adapter.
SQLite execution uses the 31 local checksum-pinned validation databases.
Record the same prompt, model revision, NF4/FP16 inference, batch size and seed
as the preregistered profile. Keep the output predictions and adapter private.

[Verified training receipt](../results/phase3_kaggle_v4_training_verified.json)

## Phase 4 frozen reward

The robust execution reward distinguishes raw result agreement from adjusted credit. Exact reference queries keep credit on empty results. Other empty matches and altered outer row caps require an alternate with the relevant evidence. The Phase 5 smoke run will log every reward component.

[Phase 4 design](PHASE4_REWARD.md) · [Validation receipt](../results/phase4_reward_validation_20261207.json)

## Phase 4 reward hardening

Use SQLite's authorizer to record table reads while retaining the existing
authorization rules. Withhold robust execution credit from table-free
or constant-projection answers that match table-backed references on one
snapshot. Apply the same counterfactual witness requirement to removed,
added and changed outer row caps. Keep execution accuracy and all reward
weights fixed.

[Reward hardening receipt](../results/phase4_reward_hardening_20261207.json)

## Phase 4 TRAIN-derived alternate snapshots

Use checksum-verified project TRAIN sources and deterministic row subsets
with identical SQLite schemas. A cardinality change can leave a finite cap
inactive on every supplied subset. The scorer for new counterfactual checks
requires matching effective outer caps and recognizes documented no-op
integer literals. The existing scorer stays pinned for the completed GRPO
experiments and their matched follow-ups.
[Paired reward audit](../results/phase4_train_counterfactuals_20261209.json)

## Phase 5 free-tier budget and selection

Use one seed and 300 optimizer steps so training and two full VAL runs
fit the free-tier compute plan. Sample across the frozen TRAIN corpus used
by SFT and publish any prompt or executor exclusions. Use exact execution
counts on VAL to choose between steps 150 and 300. Prefer the earlier
checkpoint on a tie.

[Phase 5 protocol](PHASE5_GRPO_FULL.md)

## Phase 7 reward and error analysis

Compare the selected Phase 5 checkpoint with SFT on matched frozen VAL
IDs. Use Phase 6 versus Phase 5 to check the initialization ablation.
Use all frozen examples for the primary comparison and report the
shared-gold-success analysis separately. Treat recorded guard flags as
evidence of withheld credit. Interpret the individual Spider cases
against their frozen reference SQL and saved verifier outcomes.

[Phase 7 analysis](WHAT_THE_MODEL_LEARNED_TO_CHEAT.md)

## Phase 8 cost scope

Use observed cash in USD and measured GPU-hours from the verified
receipts. Expose the prerequisite SFT TRAIN hours in the Phase 5 pipeline
cost and count shared GRPO training once in the run totals. Divide
recorded inference cash by the VAL workload for the per-1,000 figure.
Derive amortized generation time from checksum-verified batches, each
counted once. Preserve unknown cash fields for the prompting runs and
pending metrics for the hosted comparator.

[Phase 8 report](PHASE8_COST_EFFICIENCY.md)

- The GRPO follow-up runner keeps the reference hardware class and frozen data.
  The reward ablation leaves the hard output limit and the timeout penalty in
  place. The KL ablation changes only beta. See [GRPO follow-up runs](GRPO_FOLLOWUPS.md).

## Phase 5 follow-up runtime on 9 December 2026

Use a free Colab Tesla T4 for seed 43. Fetch the pinned model and prefetch public
TRAIN databases while the verified private inputs transfer. Reuse prefetched
databases through the runner's work directory and check every digest again.
Keep the Phase 5 reward, sampling procedure and checkpoint selection rule.
Changing the run seed changes sampled questions and their rollout draws.

[Input recovery receipt](../results/phase5_colab_input_recovery_20261209.json)

## Phase 5 generation backend for additional seeds

Keep Transformers rollout generation for the matched seed comparisons.
The vLLM 0.32.0 documentation lists T4 support and requires a separate
plugin for BitsAndBytes. A Qwen NF4 LoRA smoke run is still needed to
establish whether the vLLM stack fits and runs on the free T4.

[Backend documentation check](../results/phase5_vllm_documentation_check_20261209.json)

## Phase 5 evidence after the seed 43 interruption

Use seed 42 as the only completed GRPO seed with VAL evidence. Track the
seed 43 run as interrupted and keep its experiment outputs out of the
checkpoint comparison. The last verified checkpoint was kept in Colab
at the user's request and is unavailable for resume. A new seed 43 run
requires a free GPU allocation and the same verified TRAIN and VAL inputs.

[Free GPU interruption receipt](../results/phase5_seed43_colab_quota_20261210.json)

## Phase 6 ablations under the free GPU budget

Use the matched base-initialization run as the completed Phase 6 ablation.
Compare the full frozen VAL split at both checkpoints and record the
shared gold-success subset as a sensitivity check. The reference and
candidate use equal optimizer-step and rollout budgets. Report measured
GPU-hours for each run. Defer the reward and KL trials until free capacity
can support the same protocol, starting with the reward trial.

[Phase 6 report](PHASE6_BASE_GRPO.md) · [Closeout receipt](../results/phase6_ablations_closeout_20261210.json)

## Phase 7 duplicate-row counterfactual

Screen all saved maximum-reward TRAIN rollouts for statement-level
`DISTINCT`, outer ordering and effective row-cap changes. Treat the counts
as a description of SQL structure. For the reviewed carrier query, add
one device with a new primary key and an existing carrier to a temporary
copy of the checksum-verified TRAIN snapshot. This isolates repeated
carrier values under the released schema. Report the alternate score
alongside the historical reward and keep the paired VAL verdicts tied to
their original receipts.

[Phase 7 analysis](WHAT_THE_MODEL_LEARNED_TO_CHEAT.md) · [TRAIN evidence](../results/phase7_train_shortcuts_20261210.json)

## Free GPU allocation for the remaining ablations

Use the existing Kaggle free T4 allowance for the next matched ablation.
The 10 December quota check showed 52 minutes available and a scheduled
reset on 12 December at 05:30 IST. The reference training stage used
1.94 GPU-hours. Start the reward ablation after a sufficient allocation is
visible and keep the existing matched TRAIN and VAL protocol.

[Quota receipt](../results/grpo_followup_free_gpu_quota_20261210.json) · [Kaggle follow-up workflow](GRPO_FOLLOWUPS.md)

## Phase 8 incremental cost and hosted price scenarios

Report additional GRPO TRAIN GPU-hours against the paired VAL gain over
SFT and retain the interval for that gain. Count the interrupted seed 43
log span as a separate lower bound. For Gemini, use the published
Standard rates and observed Qwen token counts on matching prompts to
illustrate cost sensitivity to output length. Preserve unmeasured Gemini
fields for accuracy, latency and inference cash.

[Phase 8 report](PHASE8_COST_EFFICIENCY.md) · [Closeout results](../results/phase8_closeout_20261210.json)

## Phase 9 readiness after the Phases 0–8 review

Use the original four-system comparison and frozen gold results as the
readiness criteria. The gold-execution target and hosted VAL comparison
remain open under the USD 0 budget. Any change to those criteria requires
approval before final intake. Treat the Saturday GPU follow-ups as a
separate work item as requested.

[Readiness review](PHASE0_8_READINESS.md)

## Phase 9 freeze on 10 December 2026

The approved scope is the base model, the verified step-807 SFT adapter,
and Phase 5 seed 42 at its preselected step 300. All three share the same
generation profile and final split. The source revision, checkpoint
digests, evaluation rules, and bootstrap are frozen before final intake.
A shared gold execution gives all three systems the same gold-failure
denominator. [Phase 9 protocol](PHASE9_FINAL.md)

## CPU-only packaging on 10 December 2026

The README is generated from archived results. Final scores appear when
the one-time final bundle passes the CPU verifier. The verifier reads
saved scores and prediction logs, then recomputes the aggregates and
paired intervals. Generation and SQL evaluation use the tagged protocol.
The model card identifies the exact private artifact and the
available VAL evidence while publication is pending.

## Final evidence and cost recovery on 12 December 2026

Use the CPU-verified aggregate receipt for the public final result. Kaggle
keeps the final manifest, gold statuses, raw predictions and per-question
scores private. The one-time run and its scoring rules remain the benchmark
record. The separate resource-limit diagnostic uses project TRAIN and VAL
only and leaves the primary benchmark metric fixed.

Use the imported Colab session log as the source of the zero-shot generation
cash figure. The runner recorded USD 0 for the complete generation stage on
its free allocation. Preserve the few-shot and Gemini cash fields as
unmeasured until a complete receipt exists.

[Final verification receipt](../results/phase9_verified.json) ·
[Recovered cost receipt](../results/phase8_zero_shot_cash_recovered_20261212.json)

## Follow-up reporting on 13 December 2026

Keep the original audit as the primary score. The diagnostic replay
retests only resource failures, and runtime variability affects even
the original limits. Report [TRAIN and VAL separately](../results/phase1_resource_replay_by_split_20261213.json)
to distinguish resource limits from SQL errors. Preserve the original labels.

Report the [reward ablation](../results/phase6_reward_ablation_val_verified_20261212.json)
on VAL against the seed 42 reference. Its two checkpoint scores share
one training cost. The hosted [partial sample](../results/phase2_gemini_free_val_progress_20261212.json)
supports a progress count and observed spend only. The approved final
comparison closed with three systems. Later trials cannot replace the
frozen selection or add a fourth system to that run.

## Reporting the completed audits on 13 December 2026

Record lower-KL TRAIN separately from VAL. Cross-check both adapter
hashes against the training manifest and notebook receipt. Future VAL
will verify the mounted checkpoint bytes before using them. Record
within-group variation using the execution points awarded by the frozen
reward guards. For the historical few-shot run, report the cash from the
last session against its 752 new predictions and leave full-run cost
unmeasured until all sessions have receipts.

For the lower-KL TRAIN comparison, pair by the checksum-verified optimizer
schedule and compare the number of rewarded completions per question.
Exclude unavailable gold from both matched logs and retain all 300
steps in a separate summary. Checkpoint selection still uses frozen VAL.
[Matched TRAIN comparison](../results/phase6_lower_kl_train_comparison_20261213.json)

The saved lower-KL VAL verifier checks prompt content and the database
snapshot manifest against Phase 5. Report accuracy for both checkpoints,
paired change at the same training step, and paired change between the
VAL-selected checkpoints. Keep the original 2,304-question denominator
for the primary score, including gold errors.
