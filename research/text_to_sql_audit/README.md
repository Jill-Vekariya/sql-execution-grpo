# Verifying Reinforcement Learning Gains in Text-to-SQL

This folder supports an audit of published text-to-SQL comparisons. It asks whether an advantage over supervised fine-tuning (SFT) was evaluated again for the same systems on the same questions. The source snapshot is dated 21 December 2026.

## Reproduce the reported counts

From the repository root, run the following command with Python 3.10 or later.

```sh
python research/text_to_sql_audit/reproduce.py
```

The default run uses only Python's standard library, reads local CSV files, checks their SHA-256 digests, recalculates the outputs and compares them with the saved results. It requires no network connection, model, GPU, credentials or database files. To save a copy, append `--output audit-run` with a new directory name. Run the regression checks with `python research/text_to_sql_audit/test_audit.py`.

| Question | Recorded result |
|---|---:|
| Proceedings records screened | 10,440 |
| Records containing “sql” in title or indexed abstract | 98 |
| Eligible generator studies | 13 |
| Studies with an eligible comparison | 9 |
| Qualifying second assessments among positive focal pairs | 0/9 |
| Giving Spider development priority | 1/9 |
| Same five studies and sizes on BIRD and Spider | 0/5 and 1/5 |
| ReEx-SQL lead on Spider under ordinary execution and test-suite evaluation | 3.0 and 2.1 percentage points |
| Selections of one extracted comparison per study | 2,304 |
| Maximum coverage across these selections | 1/8 |

An unreported second assessment leaves the outcome unknown. The counts describe the sampled literature. They cannot show how often RL improves semantic correctness.

The 2,304 selections are combinations of literature rows. The GRPO training project's validation set happens to contain 2,304 questions. Those questions contribute no observations to this analysis. The [duplicate-carrier example](https://github.com/Jill-Vekariya/sql-execution-grpo/blob/31fcd77c70d5f122f79b051f6c30865c0ef8199c/results/phase7_train_shortcuts_20261210.json) illustrates the evaluation problem and is excluded from both study samples.

## Trace the evidence

- [Protocol and definitions](METHODS.md) describe screening, eligibility, comparisons and sensitivity analyses.
- [Screen](inputs/screen.csv) records the ID and match flags for each proceedings entry. [Decisions](inputs/decisions.csv) gives the full-text disposition, source link and PDF digest for each hit.
- [Study notes](inputs/studies.csv) summarize the training setup and comparator for the eligible papers. [Pair scores](inputs/pairs.csv) link the extracted rows to the corresponding PDF pages.
- [Other comparisons](inputs/sensitivity.csv) and [supplementary search](inputs/supplementary_search.csv) are kept separate from the primary comparisons.
- [Summary](expected/summary.json), [focal pairs](expected/focal_results.csv) and [other differences](expected/sensitivity_results.csv) are machine-readable outputs.

## Optional replay of the title and abstract screen

The saved flags let readers verify the accounting offline. To rerun the text filter, save the original HTML source of the [EACL](https://aclanthology.org/events/eacl-2026/), [ACL](https://aclanthology.org/events/acl-2026/) and [EMNLP](https://aclanthology.org/events/emnlp-2026/) event pages outside the repository as `eacl.html`, `acl.html` and `emnlp.html`. With lxml installed (tested with 6.1.1), run the command below from the repository root.

```sh
python research/text_to_sql_audit/rescreen.py /path/to/event-pages
```

The script reports changes to IDs or match flags. Later metadata edits or HTML layout changes may cause differences. Original pages, abstracts and third-party PDFs are omitted. Links point to their publishers.

## Scope of verification

OpenAI Codex assisted with the search, eligibility coding, table extraction, calculations, documentation and software. The checks reproduce the arithmetic conditional on the supplied coding. They cannot independently decide whether a paper qualifies, whether two checkpoints are comparable, or whether a paper omitted a qualifying assessment. A PDF digest identifies the bytes examined. A changed digest warrants checking the version and relevant tables.
