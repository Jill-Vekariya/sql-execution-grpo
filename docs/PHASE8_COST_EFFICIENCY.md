# Phase 8 cost and efficiency

The report uses the verified runs on 2,304 frozen VAL questions across
31 databases. GPU-hours come from the run receipts. Cash and throughput
come from separately verified cost and batch records. Phase 9 costs are
reported separately in the [one-time final receipt](../results/phase9_verified.json).

## Accuracy, recorded costs, and normalization

| Configuration | VAL accuracy [95% CI] | TRAIN GPU-h | TRAIN cash (USD) | Generation USD / 1,000 queries | Gain vs. zero-shot (pp) | Cash USD / accuracy point | Gain pp / additional USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen zero-shot | 64.76% [58.68%, 70.53%] | 0.0000 | 0.00 | 0.00 | +0.00 | 0.00 | Unavailable |
| Qwen few-shot | 63.28% [57.12%, 69.03%] | 0.0000 | 0.00 | 0.00 | -1.48 | 0.00 | Unavailable |
| LoRA SFT | 67.01% [60.56%, 73.74%] | 15.5422 | 0.00 | 0.00 | +2.26 | 0.00 | Unavailable |
| Phase 5 GRPO from SFT, step 150 | 67.14% [61.27%, 73.44%] | 1.9352 | 0.00 | 0.00 | +2.39 | 0.00 | Unavailable |
| Phase 5 GRPO from SFT, step 300 (selected) | 67.23% [61.31%, 73.52%] | 1.9352 | 0.00 | 0.00 | +2.47 | 0.00 | Unavailable |
| Phase 6 GRPO from base, step 150 | 64.80% [59.26%, 70.25%] | 2.0336 | 0.00 | 0.00 | +0.04 | 0.00 | Unavailable |
| Phase 6 GRPO from base, step 300 (selected) | 64.93% [59.42%, 70.51%] | 2.0336 | 0.00 | 0.00 | +0.17 | 0.00 | Unavailable |
| Phase 6 without validity and length terms, step 150 | 66.67% [60.64%, 72.94%] | 1.8310 | 0.00 | 0.00 | +1.91 | 0.00 | Unavailable |
| Phase 6 without validity and length terms, step 300 (selected) | 66.93% [60.74%, 73.24%] | 1.8310 | 0.00 | 0.00 | +2.17 | 0.00 | Unavailable |
| Hosted gemini-3.8-flash | Pending | 0.0000 | 0.00 | Unmeasured | Pending | Unavailable | Unavailable |

TRAIN shows the measured training stage for each configuration. The two
checkpoints in a GRPO run share the same full training cost. The Phase 5
pipeline also includes 15.5422 hours of prerequisite SFT, bringing its
combined training to **17.4774 GPU-hours**.

- Generation USD per 1,000 queries scales measured VAL generation cash by
  1,000 divided by the 2,304 questions. Recorded USD 0 reflects free allocations.
- Cash per accuracy point divides pipeline training cash plus one
  checkpoint's full VAL generation cash by execution accuracy expressed
  in percentage points. The rate is USD 0 wherever full-run cash was
  measured under a free allocation.
- Gain per additional USD divides the observed accuracy improvement by
  the cash increase over zero-shot for the same workload. A zero
  incremental cash denominator is undefined. Hosted generation cash
  remains unmeasured.

As a compute-based comparison, observed pipeline TRAIN GPU-hours per
VAL point gained over zero-shot were **6.89** for SFT and
**7.06** for the selected Phase 5 checkpoint. These ratios use the
observed single-seed scores and exclude upstream pretraining.

The selected GRPO run added **1.94 TRAIN GPU-hours** over SFT for an
observed **+0.22 pp** gain, with a paired 95% interval of **−0.58 to +1.06
pp**. The point estimate is **8.92 extra TRAIN GPU-hours per observed
accuracy point gained**. The interval spans zero, so the data leave the
direction of the gain uncertain. The cash increase was USD 0, which makes
the accuracy gain per additional cash dollar undefined.
[Incremental cost and paired evidence](../results/phase8_closeout_20261210.json)

## Measured inference timing

| Configuration | Mean generation batch wall time (s) | Amortized generation (s/query) | Mean output tokens | Batches |
| --- | ---: | ---: | ---: | ---: |
| Qwen zero-shot | 11.83 | 1.48 | 44.53 | 288 |
| Qwen few-shot | 27.10 | 3.39 | 45.14 | 288 |
| LoRA SFT | 15.14 | 1.89 | 48.54 | 288 |
| Phase 5 GRPO from SFT, step 150 | 14.14 | 1.77 | 48.21 | 288 |
| Phase 5 GRPO from SFT, step 300 (selected) | 13.92 | 1.74 | 48.34 | 288 |
| Phase 6 GRPO from base, step 150 | 14.41 | 1.80 | 48.72 | 288 |
| Phase 6 GRPO from base, step 300 (selected) | 14.30 | 1.79 | 48.59 | 288 |
| Hosted gemini-3.8-flash | Unmeasured | Unmeasured | Unmeasured | Unmeasured |

The saved per-question generation latency is the wall time of its
shared batch. The amortized value counts each batch once, sums the
times, and divides by the number of queries. It describes batch
throughput. The timings reflect the recorded sessions and prompts.

The historical few-shot run averaged **3.39 s/query** versus **1.48** for zero-shot.
The selected Phase 5 checkpoint averaged **1.74 s/query** versus **1.89** for
SFT. These are descriptive differences across saved runs.

The verified generation batches sum to **0.9466 hours** for zero-shot
and **2.1681 hours** for few-shot. The recovered Colab session log records
**USD 0** for the completed zero-shot generation stage under a free
allocation. The few-shot archive lacks a full-run cash receipt.
[Batch timing evidence](../results/phase8_closeout_20261210.json) ·
[Recovered zero-shot cost](../results/phase8_zero_shot_cash_recovered_20261212.json)

The historical few-shot audit verified the ordered text of all 2,304
prompts with the three original examples. The last historical session
recorded USD 0 for 752 predictions after restoring 1,552. Earlier historical
sessions still lack cash receipts.
[Historical archive audit](../results/phase8_few_shot_archive_audit_20261213.json)

The separate free T4 cost run generated answers for all 2,304 VAL prompts.
Independent CPU verification matched the historical archive checksum and
the ordered question IDs and messages for all 2,304 prompts. The cost run
measured **USD 0 per 1,000 queries**, **3.19 amortized seconds per query**
across 288 batches, and **2.0730 generation GPU-hours**. Accuracy in the
table comes from the original scored run.
[Verified few-shot cost aggregate](../results/phase8_few_shot_val_cost_summary_20261220.json)

To reproduce the cost run, attach the verified private Phase 3 SFT notebook
output after confirming a free T4 and enough quota. The CPU preflight checked
the 2,304-question cohort, three archived examples and first 600 saved prompts.
[CPU preflight receipt](../results/phase8_few_shot_cost_preflight_20261212.json)

```sh
PYTHONPATH=src python scripts/measure_few_shot_val_cost.py \
  --work-dir /kaggle/temp/few_shot_val_cost \
  --output /kaggle/working/few_shot_val_cost --free-runtime-confirmed
```

Verify the completed cost measurement on CPU against the checksum-verified
archive of all 2,304 historical predictions. The script compares each saved
prompt, checks batch timings, and recomputes cash per 1,000 queries from the
new run's receipt. It writes only aggregates and hashes.

```sh
uv run --no-sync python scripts/verify_few_shot_val_cost.py \
  --run "$FEW_SHOT_COST_RUN" --historical-predictions "$HISTORICAL_FEW_SHOT_GZIP" \
  --output "$PRIVATE_OUTPUT/few_shot_val_cost_verified.json"
```

## Total resources used by the recorded runs

| Run | TRAIN GPU-h | All measured VAL generation GPU-h | Recorded GPU-h total | Cash (USD) |
| --- | ---: | ---: | ---: | ---: |
| Phase 3 SFT | 15.5422 | 1.2378 | 16.7800 | 0.00 |
| Phase 5 GRPO | 1.9352 | 2.2808 | 4.2160 | 0.00 |
| Phase 6 GRPO from base | 2.0336 | 2.3316 | 4.3652 | 0.00 |
| Phase 6 without validity and length terms | 1.8310 | 2.3711 | 4.2021 | 0.00 |

The reward ablation reused the SFT checkpoint. Its two VAL generations
took 1.1954 and 1.1757 GPU-hours. These are generation-stage durations.
The public receipt contains no per-batch latency or token counts.
[Reward ablation receipt](../results/phase6_reward_ablation_val_verified_20261212.json)

The totals reflect one SFT VAL pass and both checkpoint passes for
each GRPO run. The Phase 3 receipt separately records at least **1.9954 hours**
of elapsed training time from discarded attempts, outside the table totals.

The interrupted seed 43 run reached **244 of 300** logged optimizer
steps, with **at least 1.7761 hours** between its first and last verified
optimizer logs. It cost USD 0 and produced no verified VAL score. Log
span is a lower bound for the separate interrupted attempt.
[Interrupted run and accounting](../results/phase8_closeout_20261210.json)

## Hosted comparator

The 9 December Gemini generation check returned HTTP 503 twice. The
10 December recheck returned the same error. By 12 December, the free
project had saved **18 of 2,304** VAL predictions for **USD 0**.
The remaining 2,286 queries require at least 115 further quota days at
the observed 20 requests per day, assuming all requests succeed.
Full-cohort accuracy, latency and cost per 1,000 queries remain unmeasured.
[Hosted progress receipt](../results/phase2_gemini_free_val_progress_20261212.json) ·
[Hosted baseline evidence](PHASE2_BASELINES.md)

### Gemini published-rate scenarios

The Standard text list price through 31 December 2026 is **USD 0.75 per
million input tokens** and **USD 3.75 per million output tokens**, including
thinking tokens. Google publishes twice those rates from 1 January 2027.
[Gemini Developer API pricing](https://aistudio.google.com/docs/pricing#gemini-3.8-flash)

The estimate uses the **594.75-token** mean of the exact frozen zero-shot
prompts under Qwen's tokenizer as an input proxy. Gemini's tokenizer and
actual billable output lengths can differ. The scenarios assume uncached
text requests, and each output assumption includes thinking tokens.

| Assumed billable output tokens per query | Estimated USD / 1,000 through 31 Dec 2026 | Estimated USD / 1,000 from 1 Jan 2027 |
| ---: | ---: | ---: |
| 64 | 0.69 | 1.37 |
| 128 | 0.93 | 1.85 |
| 256 | 1.41 | 2.81 |
| 512 | 2.37 | 4.73 |

These scenarios were calculated offline and cash spend for the analysis
was USD 0. [Rate assumptions and calculations](../results/phase8_closeout_20261210.json)

## Reproduce

The commands below reproduce the dated 9–10 December reports. The
later linked receipts provide the zero-shot cash recovery, verified few-shot
cost run, partial Gemini results and reward ablation.

Point the script at the verified zero-shot JSONL, full few-shot gzip
archive, SFT predictions, and the two private GRPO artifact roots.
It checks prediction and manifest digests, frozen question order,
batch sizes, and the reported mean batch wall times.

```bash
uv run --no-sync python scripts/report_phase8_cost_efficiency.py \
  --zero-predictions "$ZERO_PREDICTIONS" --few-predictions "$FEW_PREDICTIONS_GZ" \
  --sft-predictions "$SFT_PREDICTIONS" --phase5-root "$PHASE5_ARTIFACT_ROOT" \
  --phase6-root "$PHASE6_ARTIFACT_ROOT" \
  --output results/phase8_cost_efficiency_20261209.json

PYTHONPATH=src uv run --no-sync python scripts/report_phase8_closeout.py \
  --output results/phase8_closeout_20261210.json
```

[Numerical evidence](../results/phase8_cost_efficiency_20261209.json) · [Phase 3 SFT](PHASE3_CLOSEOUT.md) · [Phase 5 GRPO](PHASE5_GRPO_FULL.md) · [Phase 6 ablation](PHASE6_BASE_GRPO.md)
