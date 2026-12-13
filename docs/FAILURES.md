# Failures and unresolved work

Append concrete observations; do not close an item without saved evidence.

| ID | Observation | Evidence / disposition |
|---|---|---|
| F001 | No CUDA GPU on the connected laptop. | results/environment.json; full Qwen inference/SFT blocked. |
| F002 | Docker CLI installed, Linux engine not running. | WSL used; no Docker execution claimed. |
| F003 | No frontier API model, positive budget, or SQLRL_API_KEY configured. | configs/frontier.json and run status; frontier benchmark blocked. |
| F004 | First environment bootstrap attempted logging before the empty results directory had been transferred. | Created the directory and reran bootstrap; this did not involve data/training. |
| F005 | Final checksums and cross-final duplicate audit pending. | Final data remains sealed; see D004. |
| F006 | Early local metadata requests returned buffered output late. | They eventually succeeded; this was not evidence of network denial. |
| F007 | First executor suite: 56 passed, one failed. A too-low RLIMIT_AS did not invalidate already-mapped interpreter memory. | results/tests-initial.xml; fixed by checking current virtual address space before applying the cap. Rerun evidence is retained separately. |
| F008 | BIRD's official training databases are inside a compressed nested ZIP of about 9 GB; selective outer-ZIP reads cannot extract individual DBs. | fetcher explicitly records omitted DBs at the initial 512 MiB download cap. A full-download path is implemented for a larger explicit cap. |
| F009 | An initial PowerShell-to-WSL shell loop expanded a config variable incorrectly, producing a missing configs/.json CLI error before generation. | Replaced the shell loop with scripts/run_preflights.py using argument arrays. No API or model call occurred. |
| F010 | Initial CPU smoke dependency sync omitted the CPU wheel index used during resolution. | Initial install stderr preserved; rerun uses the PyTorch CPU index and the same hashed lockfile. |
| F011 | Desktop Commander stopped responding during the full BIRD download; a write returned "Timeout - no response from device" and a terminal call timed out. | Work continued in the local Linux workspace. The device reconnected after the user requested continuation; the tested source and reports were then synchronized for publishing. |
| F012 | A local audit was started while BIRD extraction was still incomplete. | That report is retained separately under gold_audit_partial_extraction; the primary audit was rerun only after all 209 database snapshots were present. |
| F013 | The tokenizer client could not initialize under the workspace's SOCKS proxy because its optional socksio dependency was absent. | The initial traceback is preserved. socksio is explicitly pinned for training and the CPU environment. |
| F014 | The initial context audit incorrectly counted the two fields of the current tokenizer's BatchEncoding instead of input_ids. | Detected from an impossible 2-token distribution before benchmark training. The incorrect eligibility report is retained; the corrected count has a regression test and eligibility is regenerated. |
| F015 | The first GitHub CI run passed 76 tests and failed a test that assumed 4,000 redundant parentheses must overflow SQLite's parser. The runner instead returned the correct value promptly. | CI run 42278188866 preserves the failure. The test now verifies bounded execution and checks the exact value if the SQLite build accepts the query; executor protections are unchanged. Follow-up CI evidence is recorded in publication_status.json. |

Gold query errors, missing databases and resource-bound failures are recorded
individually in results/gold_audit/queries.jsonl. Their existence is not evidence
that a label is incorrect; inspect the error and original annotation first.

## Resume observations, 18 November 2026

- F016: The saved Spider literature audit incorrectly said official test labels
  were hidden. The maintainer page states the test was released in 2024.
  Corrected the rationale with prior text retained in
  results/literature_audit.json. Existing official-dev final cohort unchanged;
  no held-out content opened.
- F017: Saved Colab progress and old GPU receipts do not confirm a current
  runtime or the newest private backup. Current restoration/GPU status is
  unverified, not a demonstrated runtime failure. See
  results/resume_audit_20261118/summary.json. No inference/SFT completion claimed.
- F018: Current web access could not open the vLLM GRPO documentation URL.
  Recorded in results/resume_audit_20261118/upstream_review.json; no training
  API implementation or dependency change was made on that basis.

- F019 (18 November 2026): Automatic approval review rejected uploading the
  clean private-project resume notebook to Google Colab because the specific
  payload/destination lacked explicit end-user authorization. No upload occurred.
- F020 (18 November 2026): Refreshing the existing notebook's Drive connection
  reached an Allow dialog for Google Drive and Google Cloud data. Automatic
  approval review rejected clicking Allow without explicit authorization for
  that exact scope. Restoration and GPU work remain paused. Both rejections
  and the actual saved progress are in results/continuation_choice_20261118.json.


## Resolved handoffs and evidence import, 18 November 2026

- F019/F020 follow-up: the user explicitly completed/approved the disclosed
  notebook upload and Drive/Google Cloud access. Clean upload, standard auth
  and archive restoration then succeeded. The earlier rejections remain history;
  they are no longer the current restoration blocker. Evidence:
  results/resume_verified_20261118.json.
- F021: both Colab files.download and a File-browser download failed to produce
  an observed native download. A timed-out wait also reset the automation
  runtime. No successful download was claimed. Instead, a read-only visible
  notebook artifact transferred the results-only ZIP in chunks; byte length,
  ZIP integrity, archive SHA256 and every member hash were verified before
  import. Evidence: results/colab_import_20261118/import_manifest.json.
- F022: the first import failed its processed-VAL checksum assertion. All 1,276
  BIRD schemas on the laptop were stale metadata fallbacks; the BIRD database
  files were absent there, so an attempted local actual-DDL read also failed.
  Recovering only schema text from the saved prompts reproduced the entire
  Colab VAL file byte for byte. The old local file was preserved. No question,
  gold SQL or cohort changed and no benchmark was rerun to resolve this.
  Evidence: results/validation_schema_investigation_20261118.json.
- F023: the restored full baseline has 26 gold-error cases and unavailable
  difficulty labels; these are visible evaluation limitations. Keep them in
  the full denominator and report difficulty as unknown. Do not silently
  filter them or relabel them as model failures or confirmed label noise.
  Evidence: results/free_runs_batch8_v2/base_zero_evaluation.
- F003 follow-up: Colab Secrets showed no saved secret. The zero cash budget
  and owner-managed Free tier/billing-disabled credential gate remain; no
  hosted API request, key creation or provider-terms acceptance occurred.

- F024: a nested Windows-to-WSL quoted commit command truncated the unpublished
  title and did not push. A WSL read-only remote lookup then stalled; a headless
  retry returned 128 and gh was absent in WSL. The title was corrected before
  publication, and already-authenticated native Windows Git/gh pushed the
  verified commit successfully. The stalled read-only request was stopped.
  Training/data/results were unaffected. Evidence:
  results/publication_checkpoint_20261118.json.

## Restore blocked again, 19 November 2026

- F025: The existing private Colab notebook connected to a free T4 and completed
  source/setup cells. Backup restoration then reached the Google credentials
  Allow prompt for Google Drive and Google Cloud data. Automatic approval
  review rejected clicking Allow because this sensitive access requires explicit
  action-time confirmation. The prior resolved handoff remains history.
  No workaround was attempted. Current backup counts/checkpoints remain
  unverified; no new inference/SFT completion is claimed.
  Evidence: results/resume_20261119.json.
- Gold investigation follow-up: all 720 previously saved failing cases are
  accounted for in results/gold_failure_analysis_20261119.json. Missing
  tables/columns and compound SELECT ordering explain the observed SQLite
  errors; resource failures remain distinct. This is diagnostic classification,
  not a repair, label-noise proof or new gold execution run.

- F026: Automatic approval review rejected the initial commit/push action
  because it included the private Google access-prompt screenshot.
  No commit or push occurred. The screenshot was unstaged and moved to ignored
  scratch. Publication proceeds with code, tests and text result evidence only;
  the image is not disclosed to GitHub.

## Access resolution and resume checks, 20 November 2026

- F025 resolved: the owner's yes was followed by successful standard Google
  authorization and checksum-verified private-backup restoration. The newest
  verified prefix is 1,552 answers; no SFT checkpoint was restored.
- F027: another tab updated the notebook and triggered an automatic-save
  conflict. The saved remote version was reloaded while preserving the runtime;
  new cells/results saved normally afterward. Operational source hashes match.
- Hosted baseline: the public Colab wrapper still lacks the required output
  controls and usage/version receipts. The existing owner-managed free API
  credential/billing-disabled gate remains; no hosted inference was performed.

## Phase 1 gold-query audit (2026-11-29)

The near-100% gold execution target remains unmet. The frozen TRAIN/VAL audit
executed 15,651 of 16,371 queries. The latest
replay reran 380 previously failing cases and reproduced the saved SQLite
error message for 352 of 352
original SQLite errors. It skipped 340 cases whose official TRAIN database
snapshots were unavailable under the targeted restore.
See the [failure analysis](GOLD_QUERY_FAILURE_ANALYSIS.md) and [replay receipt](../results/gold_recheck_20261129.json).

## Phase 2 hosted baseline (2026-11-29)

Gemini generation returned HTTP 503 on the first frozen VAL request and one
retry. The full run is pending under the 20-request daily Free tier cap.
The prior T4 SFT attempt failed before a checkpoint when CUDA rejected
BFloat16 during gradient unscaling. [Aggregate status](../results/phase2_val_aggregates_20261129.json)

## Phase 3 prior CUDA failure reproduced at initialization (2026-11-29)

TRL initialized the trainable 4-bit adapter weights as BFloat16 in an FP16
trainer. The earlier full-model run failed while unscaling CUDA gradients.
The corrected synthetic T4 fixture changed its adapter weights and saved
a complete checkpoint. The full training corpus is rebuilt from official
TRAIN sources and verified before the corrected run starts.
[Saved smoke-test result](../results/phase3_t4_precision_smoke_20261129.json)

## Phase 3 runtime interruption (2026-11-29)

Colab's session manager showed no active runtime when the notebook was reopened.
The last saved status showed reconstruction of the frozen TRAIN and VAL inputs
and no complete full-model checkpoint. Two attempts stayed on Connecting.
Full SFT and validation remain pending. The notebook now has a restart cell
that fetches the exact trainer commit and locked dependencies from public sources.
[Saved runtime receipt](../results/phase3_t4_runtime_20261129.json)

A later connection reached a Tesla T4 and produced a verified full-model
checkpoint after the first weight-changing optimizer update. The checkpoint
archive was verified within the runtime. A copy outside Colab could not be
verified. [Checkpoint receipt](../results/phase3_t4_first_checkpoint_20261129.json)

## Phase 3 runtime ended and training restarted (2026-11-30 IST)

Colab showed no active session when reopened. The last verified observation
of the prior run was step 61. A complete step 20 checkpoint and both frozen
input files were verified on the desktop. Transfer through terminal output
was blocked by automatic review because it would expose private checkpoint
bytes through that channel. The backup stayed on the desktop.

The replacement started a fresh run on a free Tesla T4 using the same
pinned source, model, configuration, and seed. It rebuilds the frozen
inputs from the official TRAIN sources and checks their digests. This repeats
the early optimizer steps. The recorded elapsed time from the previous run
is a lower bound. The eventual cost report must keep that time separate
from the successful run.
[Restart receipt](../results/phase3_t4_public_restart_20261130.json)

## Free-tier continuation check (2026-12-04 IST)

Gemini 3.8 Flash returned HTTP 200 for model metadata and HTTP 503
`UNAVAILABLE` for a synthetic SQL generation prompt. The check produced
zero benchmark predictions. The existing zero-cash budget applies.

Colab allocated a free Tesla T4 and installed the locked environment
from commit `179aa53`. The desktop reconnected and the SHA-256 of the
step 20 recovery bundle matched the saved receipt. The bundle awaits
upload to the Colab session. Training and validation results are pending.
[Continuation receipt](../results/phase03_continuation_20261204.json)

## Phase 3 checkpoint export (2026-12-05 IST)

The Colab file download timed out for the verified step-30 recovery ZIP and
a small status file. The last verified copy of step 30 remains in the active
runtime. The replacement trainer was still running at step 35.
[Recovery receipt](../results/phase3_t4_resume_20261204.json#L42)

## Free compute and hosted generation (2026-12-05)

The Colab runtime was disconnected when checked. Colab declined a new free
T4 due to its GPU usage limit. The saved 12:49 IST snapshot showed step 113
and a complete step-110 checkpoint inside Colab. The verified desktop copy
contains step 90, so the intervening steps need to be replayed from it.

From the free CPU runtime, Gemini model metadata returned HTTP 200. The
synthetic generation request timed out after 25 seconds. No VAL response
or hosted cost was recorded.
[Run verification](../results/phase03_verification_20261205.json)

## Phase 3 Kaggle validation preparation (2026-12-06 IST)

Kaggle version 4 completed the frozen SFT schedule at optimizer step 807.
The post-training step `prepare_val_t4.py` exited with status 1 before
prediction generation. The notebook recorded the command failure and saved
the final adapter and complete checkpoint. The saved report did not capture
the underlying traceback.

[Verified training and failure receipt](../results/phase3_kaggle_v4_training_verified.json)

## Baseline replay checks for Phase 3

The first desktop replay read SQLite snapshots through the Windows mount. Its zero-shot count was 1,458. The repository's few-shot prediction snapshot covered 600 IDs, so the evaluator rejected that input. A replay on checksum-matched Linux copies using the full archived predictions reproduced 1,492 zero-shot and 1,458 few-shot correct answers. The saved baseline figures underpin the paired SFT comparisons.

[Phase 3 validation receipt](../results/phase3_kaggle_val_verified.json)

## Phase 4 reward coverage

The preliminary robust reward withheld execution credit from 5 valid empty reference queries in the frozen TRAIN sample. The final rule grants credit when the executed answer matches the reference query and the results agree. Different empty queries still require an alternate witness.

[Validation receipt](../results/phase4_reward_validation_20261207.json)

## Phase 4 single-snapshot false positives

The prior reward treated a computed constant as data-dependent, counted
a constant-only CTE as a table read, and failed to flag a removed outer row
cap. Each could receive full execution credit on a coincidentally matching
fixture. The hardened reward withholds execution credit for these cases.

[Reward hardening receipt](../results/phase4_reward_hardening_20261207.json)

## Phase 5 archive preflight

Selecting SQLite members by basename found duplicate names in the pinned
Spider and BIRD archives. The preflight stopped before GPU submission.
The full-run restore now requires the exact TRAIN-directory suffix and
checks every restored file against the frozen audit.

## Phase 7 diagnostic coverage

The three saved VAL runs recorded a SQL error status without detailed
SQLite diagnostic messages. Examples can be reviewed from the saved
SQL strings, while the aggregate taxonomy keeps SQL errors together.
Gold-execution availability varies between runs, so the report shows
both the full paired result and the shared-gold sensitivity analysis.

[Phase 7 analysis](WHAT_THE_MODEL_LEARNED_TO_CHEAT.md)

The initial native-Windows test run hit platform-dependent SQLite
resource controls and filesystem assumptions. The Ubuntu-24.04 WSL
rerun passed all 140 tests with the locked test dependencies. Phase 7
evidence replay also reproduced the saved audit byte for byte.

## Phase 8 missing cost evidence

The working few-shot JSONL was an intermediate 600-row snapshot. The
checksum-matched complete archive supplied timing and tokens for all
2,304 questions. Prompting cash costs were unmeasured in the saved
evaluations. The existing hosted generation timeout still leaves
Gemini cost and accuracy pending.

[Phase 8 report](PHASE8_COST_EFFICIENCY.md)

## Gemini free-tier generation recheck, 9 December 2026

Google AI Studio showed Free tier, no linked billing account and a
20-request daily limit for Gemini 3.8 Flash. The existing Colab secret
authenticated the model metadata request. A synthetic generation request
timed out after 25.03 seconds. The recheck cost USD 0 and added zero
benchmark predictions. At one request per question, the 2,304-question
VAL split requires at least 116 daily quota periods at this limit.

[Live recheck receipt](../results/phase0_8_live_recheck_20261209.json)

## Gold-query diagnostic replay on 9 December 2026

The desktop replay lacked checksum-matched snapshots for 318 saved failures
across 20 BIRD TRAIN databases. It reproduced all 352 saved SQLite error
messages. Raising the limits for diagnostics allowed 27 of 50 available
resource cases to execute. The near-100% execution target remains unmet on the
frozen audit.
[Paired replay receipt](../results/phase1_gold_diagnostic_closeout_20261209.json)

## Full resource-failure replay on 12 December 2026

The CPU diagnostic re-executed all 368 recorded resource failures against
the original TRAIN-source database snapshots. The original limits passed
40 cases in this environment. The relaxed diagnostic limits passed 243,
including those 40. The other 125 still failed under the relaxed limits.
This job tests resource sensitivity on previously failing rows. The frozen
TRAIN/VAL audit reports 15,651 of 16,371 successful executions.

[Verified diagnostic receipt](../results/phase1_full_resource_replay_20261212.json)

## Frozen Gemini VAL recheck on 9 December 2026

The first checksum-matched VAL request returned HTTP 503 `UNAVAILABLE`
in 0.72 seconds. The identical retry returned the same status in 0.55
seconds. The Free project still has a 20-request daily limit and the hosted
run still has zero predictions.
[Hosted recheck receipt](../results/phase2_gemini_val_recheck_20261209.json)

On 12 December, Gemini returned valid responses for the first 18 frozen
VAL requests. The request hashes and the private saved prefix were
verified. The free-tier daily allowance still limits the full run.
[Recovery receipt](../results/phase2_gemini_free_val_progress_20261212.json)

## Counterfactual row caps on 9 December 2026

The frozen reward awarded execution credit in eight designed cases where
added or removed finite row caps agreed on small snapshots but disagreed
on the full source database. The stricter counterfactual entry point
withheld execution credit in all eight cases. The false positives came
from audit controls, with the trained models outside this check.
[Paired reward audit](../results/phase4_train_counterfactuals_20261209.json)

## Phase 5 Colab input recovery on 9 December 2026

The first free Colab session expired before training. In the replacement
session, the approved input archive reached private Drive. The first read-only
mount returned `mount failed` and the retry returned `credential propagation
was unsuccessful`. A direct upload to the replacement session completed.
Two launch attempts stopped during setup. The first used a mistyped expected
manifest digest. The second assumed an `origin` remote was configured. The
recovery read the digest from the saved Phase 5 receipt, verified all eight
archive files, and fetched the exact runner commit by repository URL.
The runner later verified the full cache and logged seed 43 optimizer steps
under the frozen configuration. The setup failures stopped before training.

[Input recovery receipt](../results/phase5_colab_input_recovery_20261209.json)

## Colab checkpoint download preflight on 9 December 2026

Colab's file context menu and `files.download` did not produce an observable
download for the public seed 43 experiment config. The authenticated kernel
proxy displayed a blank frame for the same file. These checks used the small
published config while seed 43 trained.

The user approved writing the checkpoint and its checksum to private Drive.
Automatic approval review rejected continuing on Google's additional consent
screen because it requested access outside Drive. The prompt was cancelled.
Training and checkpoint packaging in the Colab session continued.

[Checkpoint recovery test receipt](../results/phase5_checkpoint_recovery_tests_20261209.json)

The actual step 150 archive was created and passed checksum, trainer state,
and log-prefix verification inside Colab. The official file-browser download
still yielded no observable download event. A copy outside the runtime
remains unverified.

[Step 150 archive verification](../results/phase5_seed43_checkpoint150_20261210.json)

## Phase 5 seed 43 free GPU interruption on 10 December 2026

The last saved Colab output covers 244 of 300 planned optimizer steps,
after 6,394 seconds between the first and last optimizer logs. Colab
disconnected the runtime and refused a new free GPU due to usage limits.
The step 150 checkpoint was verified inside the old session and was
unavailable for resume at the follow-up. No completed seed 43 training
manifest or VAL result was verified. The Kaggle notebook editor also
showed a low-quota warning. This attempt cost USD 0.

[Free GPU interruption receipt](../results/phase5_seed43_colab_quota_20261210.json)

## Phase 6 follow-up GPU availability on 10 December 2026

The reward ablation's saved launch receipt covers setup. No verified
training or VAL artifact was recovered for that trial. Colab refused a free
GPU on reconnect. Kaggle's last displayed quota was below the GPU time
observed for the matched reference, and its editor still showed a low-quota
warning. The lower-KL trial was deferred. These trials have no VAL scores.

[Reward launch receipt](../results/grpo_followup_colab_launch_20261209.json) · [Closeout receipt](../results/phase6_ablations_closeout_20261210.json)

## Maximum-reward duplicate-row false positive on 10 December 2026

A saved Phase 6 TRAIN completion added `DISTINCT` and earned 1.03 because
the released snapshot had matching results. A valid alternate with one
additional device exposed seven gold rows and six generated rows. The
scorer with that alternate assigned 0.03 and flagged the mismatch. This
replicates a false positive in an actual saved rollout.

[TRAIN counterfactual receipt](../results/phase7_train_shortcuts_20261210.json)

## Alternate free GPU signup check on 10 December 2026

The Saturn Cloud Hosted Free registration page returned HTTP 403 in the
cloud browser. Free GPU availability on that account could not be
verified. The existing Kaggle account showed 52 minutes of free GPU time
and displayed its next reset time.

[GPU quota and signup check](../results/grpo_followup_free_gpu_quota_20261210.json)

## Phase 8 frontier cost measurement

The seven local configuration rows reproduced from archived validation
telemetry. The hosted comparison still has zero predictions after the
two saved HTTP 503 responses. The inspected Google Gen AI SDK 3.8.0
local-tokenizer registry lacks the configured Gemini 3.8 Flash model.
The pricing scenarios therefore use matching Qwen prompt counts as a proxy.
Observed Gemini accuracy, latency and cost per 1,000 queries are unavailable.

[Phase 8 closeout](../results/phase8_closeout_20261210.json) · [Google Gen AI SDK 3.8.0](https://pypi.org/project/google-genai/3.8.0/)

## Non-GPU readiness recheck on 10 December 2026

The Gemini CPU recheck produced another HTTP 503, and the Free-tier
dashboard still showed 20 requests per day. The targeted gold replay
found 15 more successful executions under relaxed limits than under the
original limits within the same 24-case sample. The frozen benchmark
score and hosted prediction count are recorded in the readiness receipt.

[Readiness review](PHASE0_8_READINESS.md)

## Phase 9 free GPU preflight on 10 December 2026

Colab declined the T4 connection due to usage limits. Kaggle showed
52 minutes available. This falls below the estimated generation time for
the three-system comparison. No final data was opened and the GPU run
has not started. [Preflight receipt](../results/phase9_preflight_20261210.json)

## Kaggle reward ablation TRAIN input restoration on 12 December 2026

Kaggle version `381553496` stopped while restoring the frozen TRAIN SQLite
databases. A partial HTTP range response raised `OSError: Short range
response` before the first optimizer step. The private retry, version
`381555410`, retried incomplete transfers in smaller ranges and verified the
database checksums. It completed all 300 optimizer steps on a free T4 and
saved checkpoint steps 150 and 300. Both versions used only TRAIN data and
cost USD 0.

[Failed TRAIN log](https://www.kaggle.com/code/jillvekariya/sqlrl-grpo-reward-ablation-train/log?scriptVersionId=381553496) · [Successful private TRAIN version](https://www.kaggle.com/code/jillvekariya/sqlrl-grpo-reward-ablation-train?scriptVersionId=381555410)

## Kaggle reward ablation VAL cancellation on 12 December 2026

Kaggle displayed “Canceled by request” for VAL version 1, with exit code
137, zero execution seconds and no saved output. Version 2 uses the same
notebook code and the completed reward-ablation TRAIN artifact. The
original TRAIN result remains the training reference.

The replacement finished. The [independent CPU verification](../results/phase6_reward_ablation_val_verified_20261212.json)
confirmed both checkpoints on the full VAL cohort and selected step 300.

[Canceled version](https://www.kaggle.com/code/jillvekariya/sqlrl-grpo-reward-ablation-val?scriptVersionId=381638044) · [Replacement version](https://www.kaggle.com/code/jillvekariya/sqlrl-grpo-reward-ablation-val?scriptVersionId=381710082)

## Lower-KL startup attempts on 12 December 2026

Kaggle canceled TRAIN version 1 before execution. It recorded exit code 137,
zero runtime, and 0 B of output. Version 2 started on CPU. The hardware
check stopped it when `nvidia-smi` was missing, before training began.
After setting GPU T4 x2 in the notebook and reloading the saved draft,
Kaggle queued version 3 with the T4 accelerator. The quota picker showed
20 free GPU hours remaining before submission. On 13 December the
version 3 completed all 300 training steps and saved both checkpoints.
The [verified TRAIN receipt](../results/phase6_lower_kl_train_verified_20261213.json)
records the hashes and measured time. Lower-KL validation awaits completion
of the full Gemini VAL baseline.

[Canceled GPU version](https://www.kaggle.com/code/jillvekariya/sqlrl-grpo-lower-kl-train?scriptVersionId=381871204) · [CPU startup log](https://www.kaggle.com/code/jillvekariya/sqlrl-grpo-lower-kl-train?scriptVersionId=381871892) · [Corrected GPU version](https://www.kaggle.com/code/jillvekariya/sqlrl-grpo-lower-kl-train?scriptVersionId=381873179)

### Lower-KL gradient log at step 160

The saved step 300 trainer state records one `NaN` gradient norm at step
160. The export writes that field as JSON `null`. The following step and
the final step both recorded finite gradient norms. Both trainer state
files and both LoRA configurations reproduced their manifest digests.
This check establishes what the logs recorded. Whether the optimizer
applied an update at step 160 is unverified.
[Checkpoint metadata receipt](../results/phase6_lower_kl_checkpoint_metadata_20261213.json)

## Phase 9 gold-query failures on 12 December 2026

The one-time final run reached `results_saved` for all three systems. Of
2,562 gold queries, 21 hit the row limit (2 Spider and 19 BIRD), 3 BIRD
queries timed out, and 1 BIRD query hit the memory limit. The frozen primary
metric counted these 25 questions as incorrect for all three systems. The
paired analysis restricted to successful gold queries also had 95% intervals
including zero for all three comparisons.

[CPU verification receipt](../results/phase9_verified.json)
