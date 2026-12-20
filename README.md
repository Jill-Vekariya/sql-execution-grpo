# Execution-rewarded text-to-SQL with GRPO

Can execution rewards help a small Qwen model write more accurate SQLite queries than prompting or LoRA SFT?

[Download the GRPO adapter](https://github.com/Jill-Vekariya/sql-execution-grpo/releases/tag/grpo-seed42-step300-v1) · [Publication receipt](results/phase10_adapter_release_verified_20261212.json)

## Validation

| System | Execution accuracy [95% CI] | TRAIN GPU-hours | Inference cash / 1k queries |
| --- | ---: | ---: | ---: |
| Base zero-shot | 64.76% [58.68%, 70.53%] | 0.00 | $0.00 |
| Base few-shot | 63.28% [57.12%, 69.03%] | 0.00 | $0.00 |
| LoRA SFT | 67.01% [60.56%, 73.74%] | 15.54 | $0.00 |
| GRPO | 67.23% [61.31%, 73.52%] | 17.48 | $0.00 |
| Gemini frontier | Pending, 18 predictions | — | Unmeasured |

All local systems use the same 2,304 VAL questions. GRPO's training time includes SFT. SFT and GRPO used free allocations. [VAL and cost receipts](results/phase8_cost_efficiency_20261209.json)
[Recovered zero-shot cost receipt](results/phase8_zero_shot_cash_recovered_20261212.json)
[Verified few-shot cost summary](results/phase8_few_shot_val_cost_summary_20261220.json)

GRPO gained **+2.47 pp [+0.89, +4.52]** over zero-shot and **+0.22 pp [-0.58, +1.06]** over SFT. The SFT comparison remains inconclusive. [Paired VAL results](results/phase5_grpo_full_verified_20261207.json)

Removing the validity bonus and length penalty gave **66.93%** at step 300. The paired difference from full GRPO was **-0.30 pp [-0.94, +0.19]**. [Reward ablation](results/phase6_reward_ablation_val_verified_20261212.json)

The selected seed 44 checkpoint scored **67.27%**. The matched-example SFT continuation scored **66.75%**. Strict counterfactual reward scored **66.93%**, a paired difference of **-0.30 pp [-0.95, +0.29]** versus Phase 5 GRPO. [Verified follow-up aggregates](results/grpo_followup_summary_20261220.json)

## One-time final test

| System | Final execution accuracy [95% CI] | Generation GPU-hours | Generation cash |
| --- | ---: | ---: | ---: |
| Base zero-shot | 55.74% [48.92%, 64.11%] | 1.13 | $0.00 |
| LoRA SFT | 56.99% [50.30%, 65.37%] | 1.41 | $0.00 |
| GRPO | 57.46% [50.75%, 65.72%] | 1.41 | $0.00 |
| Gemini frontier | Outside the approved three-system test | — | — |

On 2,562 official-dev questions, GRPO gained **+1.72 pp [-1.30, +4.42]** over base and **+0.47 pp [-0.20, +1.31]** over SFT. The primary metric counts 25 gold-query failures for every system as incorrect. All paired 95% intervals include zero. [Final results and paired comparisons](results/phase9_verified.json)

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

- The initial Gemini requests returned HTTP 503. Gemini recovered and saved 18 of 2,304 VAL predictions for $0.00. Full-cohort accuracy and costs are pending. [Progress receipt](results/phase2_gemini_free_val_progress_20261212.json) [Attempt receipt](results/phase2_gemini_val_recheck_20261210.json)
- Gold SQL executed for 15,651 of 16,371 TRAIN and VAL questions (95.60%). [Frozen score and diagnostic replay](results/phase1_full_resource_replay_20261212.json)
- A saved maximum-reward query lost correctness when a valid duplicate row was added. [Shortcut evidence](results/phase7_train_shortcuts_20261210.json)
- The reference GRPO result uses one seed. Benchmark contamination is possible. Evaluation covers SQLite, with official dev as the project final test. [Run receipt](results/phase5_grpo_full_verified_20261207.json) · [Cohort protocol](results/phase9_preflight_20261210.json)

## How I would extend this

- Repeat the matched-example SFT comparison across more seeds.
- Test reward equivalence on more counterfactual database snapshots.
- Measure the hosted comparison with the same prompt.

[Failure log](docs/FAILURES.md) · [Reward-hacking analysis](docs/WHAT_THE_MODEL_LEARNED_TO_CHEAT.md) · [Cost report](docs/PHASE8_COST_EFFICIENCY.md) · [Follow-up runs](docs/GRPO_FOLLOWUPS.md) · [Data terms](DATA_LICENSES.md)
