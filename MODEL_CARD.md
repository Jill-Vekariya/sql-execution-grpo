---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
pipeline_tag: text-generation
tags:
  - text-to-sql
  - sqlite
  - grpo
---

# Qwen3-4B SQLite GRPO LoRA adapter

This card describes the Phase 5 adapter frozen for the final comparison.
The verified release bundle contains the LoRA weights and PEFT configuration.
[Download the adapter](https://github.com/Jill-Vekariya/sql-execution-grpo/releases/tag/grpo-seed42-step300-v1) ·
[Freeze receipt](results/phase9_preflight_20261210.json) ·
[Publication receipt](results/phase10_adapter_release_verified_20261212.json)

## Checkpoint and training

| Field | Value |
| --- | --- |
| Base model | Qwen/Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Initialization | LoRA SFT at optimizer step 807 |
| Selected checkpoint | GRPO seed 42, optimizer step 300 |
| Adapter weights SHA-256 | `a79a290ddcca1dd42eea81d7963a76ae17ba0d596475ac43836e9f6187c8140b` |
| Adapter configuration SHA-256 | `60a98224ba8ca1532f8762373519a6d3a4136d701bc232a1eeca30a040fed892` |

The project uses Spider and BIRD training data with database-disjoint
TRAIN and VAL splits. The run started from a 480-question TRAIN sample.
Filtering for executable gold SQL and prompt length left 460 candidates.
Training used 300 questions, with four sampled completions per GRPO group
and a KL coefficient of 0.04. The reward prioritizes result agreement
with validity, format, and length terms. [Training receipt](results/phase5_grpo_full_verified_20261207.json) ·
[Run configuration](configs/phase5_grpo_full.json) · [Reward design](docs/PHASE4_REWARD.md)

## Evaluation

On 2,304 VAL questions, the adapter scored **67.23%** execution accuracy,
with a **95% database-cluster bootstrap interval of 61.31%–73.52%**.
The paired difference over SFT was **+0.22 percentage points**
with a **95% interval of −0.58 to +1.06**.
[Validation and paired receipt](results/phase5_grpo_full_verified_20261207.json)

On the one-time final test of 2,562 Spider and BIRD dev questions, the
adapter scored **57.46%** execution accuracy (95% CI **50.75%–65.72%**).
Its paired change over SFT was **+0.47 percentage points** (95% CI
**−0.20 to +1.31**, 35 wins and 23 losses). The interval includes zero.
The frozen metric counted 25 gold-query failures as incorrect for all systems.
[Verified final-test receipt](results/phase9_verified.json)

## Intended use and limitations

The input is a SQLite schema, a natural-language question, and optional
evidence. The output is one fenced SQL query. Use the pinned base revision
and load the adapter with PEFT. The comparison uses greedy decoding in the
frozen evaluation profile. Review generated queries and use the project’s
bounded read-only executor for database execution. [Prompt template](src/sqlrl/eval/prompts.py) ·
[Evaluation configuration](configs/phase9_final.json)

The reference training result uses one seed. The benchmark may appear in
base-model pretraining. Result agreement on a single snapshot can conceal
semantically different SQL. The report describes a duplicate-row failure
seen in a saved GRPO output. The project covers SQLite, and official dev
serves as the held-out final set. [Failure analysis](docs/WHAT_THE_MODEL_LEARNED_TO_CHEAT.md) ·
[Final protocol](docs/PHASE9_FINAL.md)

The upstream base model carries Apache-2.0 terms. The benchmark attribution
and dataset terms are recorded separately. [Pinned base model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) ·
[Data terms](DATA_LICENSES.md)
