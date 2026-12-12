# Phases 0–8 readiness review

This is the historical 10 December 2026 review. The figures below describe
the evidence available before the one-time final run. For later results,
see the [full resource replay](GOLD_QUERY_FAILURE_ANALYSIS.md),
[Gemini progress](PHASE2_BASELINES.md), [ablations](PHASE6_BASE_GRPO.md),
[cost report](PHASE8_COST_EFFICIENCY.md) and [completed three-system test](../results/phase9_verified.json).

| Phase | Status in this review |
| --- | --- |
| 0 | The frozen TRAIN, eligible TRAIN, and VAL manifests match their checksums. TRAIN and VAL share zero database IDs, database fingerprints, and normalized question hashes. The 57 duplicate removals are recorded. |
| 1 | The executor and verifier passed their tests. Gold SQL ran for 15,651 of 16,371 questions. The near-100% target remains unmet. |
| 2 | Both local prompting baselines cover all 2,304 VAL questions. Gemini has zero completed VAL predictions. |
| 3 | The SFT adapter, VAL score, and recorded GPU-hours are verified. |
| 4 | The original reward and its alternate-snapshot checks are verified. The suite now tests the documented duplicate-row false positive in both directions. |
| 5 | The reference smoke run, full run, logged metrics, and selected VAL checkpoint are verified. |
| 6 | The matched initialization ablation is verified on frozen VAL. |
| 7 | The reward-hacking report and failure taxonomy are backed by saved TRAIN and VAL evidence. |
| 8 | The cost table reproduced. Measured inference cash for the historical prompting baselines and hosted comparator is unavailable. |

## Remaining requirements

**Gold execution target.** The frozen score is **95.60%**. The focused
replay used three checksum-verified BIRD TRAIN snapshots to investigate
24 saved resource failures. One query executed under the original limits
and 16 under the diagnostic limits. All 352 original SQL errors were
previously reproduced. Recovering all 368 historical resource failures
alone would leave the execution rate at 97.85%. Correcting released SQL
or snapshots would require annotation review and a separately approved
benchmark revision. [Gold failure analysis](GOLD_QUERY_FAILURE_ANALYSIS.md)

**Frontier validation and inference cost.** The 10 December recheck
returned HTTP 503 for the same frozen VAL request. The Free account's
20-request daily cap requires at least 116 quota days to cover VAL if
every call succeeds. The cost report includes published-rate scenarios.
Measured Gemini accuracy, latency, and cost per 1,000 queries remain
unavailable. [Hosted recheck](../results/phase2_gemini_val_recheck_20261210.json) · [Cost report](PHASE8_COST_EFFICIENCY.md)

**Verification.** The CPU suite passed 153 tests. The analysis cost
USD 0. Final manifest checksums and overlap checks belong to the one-time
Phase 9 intake. [Readiness receipt](../results/phase0_8_readiness_20261210.json)
