# Phase 2 validation baselines

The saved Qwen baselines each cover all 2,304 project VAL questions across
31 databases. The few-shot import preserves the earlier 600,
1,552 and 1,632 answer prefixes. The verification checked the compressed
prediction bytes, evaluation inputs, ordered cohort and reproduced metrics.

| System | Execution accuracy and 95% CI | Valid SQL | Timeout | Mean output tokens |
|---|---:|---:|---:|---:|
| Zero-shot | 64.76% [58.68, 70.53] | 93.84% | 0.35% | 44.53 |
| Few-shot | 63.28% [57.12, 69.03] | 92.93% | 0.48% | 45.14 |

Zero-shot was correct where few-shot was wrong on 151 questions.
Few-shot was correct where zero-shot was wrong on 117. The
zero-shot minus few-shot difference was 1.48 percentage points,
with a paired database-bootstrap 95% interval of
[-0.23, 3.21] percentage points. The interval includes zero.

The archived Qwen summaries retain their original scores. A supplemental report
applies the pinned official Spider hardness rules to parsed gold SQL for all
1,028 Spider VAL questions. The original BIRD TRAIN annotations supply no
difficulty labels for the 1,276 BIRD VAL questions, which are reported as
unknown. Both Qwen runs retain the same cohort, prompts and comparator. The
price field in the saved Qwen evaluations is null. The archived Colab session
log separately records zero-shot generation cash at USD 0. The full few-shot
cash total remains unmeasured. [Recovered cost receipt](../results/phase8_zero_shot_cash_recovered_20261212.json)

[Aggregate result file](../results/phase2_val_aggregates_20261129.json)

The saved few-shot scores and intervals were replayed from the desktop
archive with the frozen VAL checksum verified. The paired comparison was
recomputed from the aligned zero-shot and few-shot per-question execution
records. [Replay receipt](../results/phase03_verification_20261205.json)

## Hosted baseline

On 12 December 2026, Gemini returned **18 of 2,304** frozen VAL
predictions for **USD 0**. The ordered request hashes match the
archived zero-shot prompts. No accuracy or cost per 1,000 queries
is reported for this partial sample. With 2,286 questions remaining,
the last observed limit of 20 requests per day implies at least 115
more full quota days if every request succeeds. This comparison is
limited to VAL. The three-system final test is closed.

[Verified progress](../results/phase2_gemini_free_val_progress_20261212.json) ·
[Final systems](../results/phase9_preflight_20261210.json)

### Initial attempts

The authorized Colab CPU runtime authenticated to Gemini's model metadata
endpoint with the existing secret. A synthetic generation request timed out.
The first frozen VAL payload matched its checksum and returned HTTP 503
`UNAVAILABLE`. One retry returned the same status. These attempts produced
no predictions.

The project's AI Studio dashboard lists 5 requests per minute, 250,000 input
tokens per minute and 20 requests per day for Gemini 3.8 Flash at the Free
tier. The full one-request-per-question benchmark therefore requires at least
116 quota days under uninterrupted successful use of this quota. Billing and
the fixed model, request format, output cap and validation cohort remain
as configured.

The aggregate result file records both HTTP statuses. The [provider rate-limit documentation](https://aistudio.google.com/docs/rate-limits)
explains project-level enforcement and daily resets.

On 5 December 2026, the model metadata request returned HTTP 200.
A synthetic SQL generation request timed out after 25 seconds. The hosted
run still had zero VAL predictions. Google's published Gemini 3.8 Flash
Batch pricing places batch inference outside the free tier.
[Run verification](../results/phase03_verification_20261205.json) ·
[Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-3.8-flash)

## 9 December 2026 IST recheck

AI Studio confirmed the configured project was on the Free tier with no
billing account. The active Gemini 3.8 Flash limit was 20 requests per day.
The first frozen VAL request, `bird:00854`, and one identical retry both
returned HTTP 503 `UNAVAILABLE`. Both checks used the existing private
Colab notebook on a free CPU runtime and cost USD 0.

The offline preflight verified the archived zero-shot prompts and matched
all 2,304 question IDs in order to the frozen VAL manifest. The compact JSON
fingerprint of the first prompt matched the request in both attempts. The
hosted baseline remained at zero predictions, so no hosted accuracy or
inference cost per 1,000 queries is available. At the verified quota, full
generation would need at least 116 quota periods if every request succeeded.
Gemini 3.8 Flash Batch inference requires paid access.

[Attempt and prompt preflight receipt](../results/phase2_gemini_val_recheck_20261209.json)

## 10 December 2026 IST recheck

AI Studio still showed the Free tier, no billing account, and a daily
limit of 20 requests for Gemini 3.8 Flash. One checksum-matched request
for the same frozen VAL example returned HTTP 503 `UNAVAILABLE` in
1.86 seconds. The request cost USD 0. The hosted run then had zero saved VAL
predictions. The 116-day lower bound assumes the provider can serve every
request within the daily quota.

[Recheck receipt](../results/phase2_gemini_val_recheck_20261210.json)
