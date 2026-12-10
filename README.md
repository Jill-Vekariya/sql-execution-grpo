# Execution-rewarded text-to-SQL with GRPO

Can execution rewards help a small Qwen model write more accurate SQLite queries than prompting or LoRA SFT?

## Validation

| System | Execution accuracy [95% CI] | TRAIN GPU-hours | Inference cash / 1k queries |
| --- | ---: | ---: | ---: |
| Base zero-shot | 64.76% [58.68%, 70.53%] | 0.00 | Unmeasured |
| Base few-shot | 63.28% [57.12%, 69.03%] | 0.00 | Unmeasured |
| LoRA SFT | 67.01% [60.56%, 73.74%] | 15.54 | $0.00 |
| GRPO | 67.23% [61.31%, 73.52%] | 17.48 | $0.00 |
| Gemini frontier | Pending, 0 predictions | — | Unmeasured |

All local systems use the same 2,304 VAL questions. GRPO's training time includes SFT. SFT and GRPO used free allocations. [VAL and cost receipts](results/phase8_cost_efficiency_20261209.json)

GRPO gained **+2.47 pp [+0.89, +4.52]** over zero-shot and **+0.22 pp [-0.58, +1.06]** over SFT. The SFT comparison remains inconclusive. [Paired VAL results](results/phase5_grpo_full_verified_20261207.json)

The base, SFT, and GRPO final run is frozen. The Kaggle CPU preflight passed.
The official dev sets remain sealed. [Preflight receipt](results/phase9_kaggle_cpu_preflight_20261210.json)

```mermaid
flowchart TD
  T["TRAIN questions"] --> S["LoRA SFT"]
  S --> R["GRPO"]
  R --> Q["SQLite execution reward"]
  Q --> R
  R --> V["VAL checkpoint selection"]
  V --> F["Frozen final comparison"]
  B["Base and SFT"] --> F
```

## Reproduce the evidence on CPU

```bash
uv sync --frozen --extra test --extra data
uv run --no-sync pytest -q
uv run --no-sync python scripts/build_report.py --check
```

[Training and evaluation reproduction](docs/REPRODUCE.md) · [Adapter model card](MODEL_CARD.md) · [Phase 9 protocol](docs/PHASE9_FINAL.md)

## Failures and limitations

- Gemini returned HTTP 503. The frontier comparison is open. [Attempt receipt](results/phase2_gemini_val_recheck_20261210.json)
- Gold execution fell short of the target. A saved maximum-reward query lost correctness when a valid duplicate row was added. [Gold audit](results/phase0_8_readiness_20261210.json) · [Shortcut evidence](results/phase7_train_shortcuts_20261210.json)
- The reference GRPO result uses one seed. Benchmark contamination is possible. Evaluation covers SQLite, with official dev as the project final test. [Run receipt](results/phase5_grpo_full_verified_20261207.json) · [Cohort protocol](results/phase9_preflight_20261210.json)

## How I would extend this

- Measure variability across training seeds and match the training example budgets.
- Test reward equivalence on more counterfactual database snapshots.
- Measure the hosted comparison with the same prompt.

[Failure log](docs/FAILURES.md) · [Reward-hacking analysis](docs/WHAT_THE_MODEL_LEARNED_TO_CHEAT.md) · [Cost report](docs/PHASE8_COST_EFFICIENCY.md) · [Data terms](DATA_LICENSES.md)
