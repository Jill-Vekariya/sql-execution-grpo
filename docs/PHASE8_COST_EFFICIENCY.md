# Phase 8 cost and efficiency

The report uses the verified runs on 2,304 frozen VAL questions across
31 databases. GPU-hours come from the run receipts. Cash and throughput
come from separately verified cost and batch records. The final test set
is sealed for Phase 9.

## Accuracy, recorded costs, and normalization

| Configuration | VAL accuracy [95% CI] | TRAIN GPU-h | TRAIN cash (USD) | Generation USD / 1,000 queries | Gain vs. zero-shot (pp) | Cash USD / accuracy point | Gain pp / additional USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen zero-shot | 64.76% [58.68%, 70.53%] | 0.0000 | 0.00 | Unavailable | +0.00 | Unavailable | Unavailable |
| Qwen few-shot | 63.28% [57.12%, 69.03%] | 0.0000 | 0.00 | Unavailable | -1.48 | Unavailable | Unavailable |
| LoRA SFT | 67.01% [60.56%, 73.74%] | 15.5422 | 0.00 | 0.00 | +2.26 | 0.00 | Unavailable |
| Phase 5 GRPO from SFT, step 150 | 67.14% [61.27%, 73.44%] | 1.9352 | 0.00 | 0.00 | +2.39 | 0.00 | Unavailable |
| Phase 5 GRPO from SFT, step 300 (selected) | 67.23% [61.31%, 73.52%] | 1.9352 | 0.00 | 0.00 | +2.47 | 0.00 | Unavailable |
| Phase 6 GRPO from base, step 150 | 64.80% [59.26%, 70.25%] | 2.0336 | 0.00 | 0.00 | +0.04 | 0.00 | Unavailable |
| Phase 6 GRPO from base, step 300 (selected) | 64.93% [59.42%, 70.51%] | 2.0336 | 0.00 | 0.00 | +0.17 | 0.00 | Unavailable |
| Hosted gemini-3.8-flash | Pending | ? | ? | Unmeasured | Pending | Unavailable | Unavailable |

TRAIN shows the measured training stage for each configuration. The two
checkpoints in a GRPO run share the same full training cost. The Phase 5
pipeline also includes 15.5422 hours of prerequisite SFT, bringing its
combined training to **17.4774 GPU-hours**.

- Generation USD per 1,000 queries scales measured VAL generation cash by
  1,000 divided by the 2,304 questions. Recorded USD 0 reflects free allocations.
- Cash per accuracy point divides pipeline training cash plus one
  checkpoint's full VAL generation cash by execution accuracy expressed
  in percentage points. The rate is USD 0 for the trained configurations
  under the measured free allocations.
- Gain per additional USD divides the observed accuracy improvement by
  the cash increase over zero-shot for the same workload. The baseline
  generation cash field is unmeasured, so this ratio is unavailable.
  A zero incremental cash denominator is undefined.

As a compute-based comparison, observed pipeline TRAIN GPU-hours per
VAL point gained over zero-shot were **6.89** for SFT and
**7.06** for the selected Phase 5 checkpoint. These ratios use the
observed single-seed scores and exclude upstream pretraining.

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
| Hosted gemini-3.8-flash | Unmeasured | Unmeasured | Unmeasured | ? |

The saved per-question generation latency is the wall time of its
shared batch. The amortized value counts each batch once, sums the
times, and divides by the number of queries. It describes batch
throughput. The timings reflect the recorded sessions and prompts.

Few-shot averaged **3.39 s/query** versus **1.48** for zero-shot.
The selected Phase 5 checkpoint averaged **1.74 s/query** versus **1.89** for
SFT. These are descriptive differences across saved runs.

## Total resources used by the recorded runs

| Run | TRAIN GPU-h | All measured VAL generation GPU-h | Recorded GPU-h total | Cash (USD) |
| --- | ---: | ---: | ---: | ---: |
| Phase 3 SFT | 15.5422 | 1.2378 | 16.7800 | 0.00 |
| Phase 5 GRPO | 1.9352 | 2.2808 | 4.2160 | 0.00 |
| Phase 6 GRPO | 2.0336 | 2.3316 | 4.3652 | 0.00 |

The totals reflect one SFT VAL pass and both checkpoint passes for
each GRPO run. The Phase 3 receipt separately records at least **1.9954 hours**
of elapsed training time from discarded attempts, outside the table totals.

## Hosted comparator

The saved Gemini generation check timed out and the hosted run has
zero completed VAL predictions. Its accuracy, latency, and cost per
1,000 queries are pending. [Hosted baseline evidence](PHASE2_BASELINES.md)

## Reproduce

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
```

[Numerical evidence](../results/phase8_cost_efficiency_20261209.json) ? [Phase 3 SFT](PHASE3_CLOSEOUT.md) ? [Phase 5 GRPO](PHASE5_GRPO_FULL.md) ? [Phase 6 ablation](PHASE6_BASE_GRPO.md)
