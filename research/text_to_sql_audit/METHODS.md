# Study selection and coding guide

This is a retrospective description of the internal protocol dated 21 December 2026 and subsequent analyses. The protocol was not preregistered.

## Proceedings sample

Search the 2026 EACL, ACL and EMNLP main research volumes and their Findings volumes in the ACL Anthology. Include positive article numbers only. Match the case-insensitive substring `sql` in the title or indexed abstract. When no abstract is indexed, search the title alone. No RL or verification term is required.

Include a newly trained policy that uses reward feedback to produce final SQL from a natural-language request. Include repair and tool use when the system sees the request and returns SQL. Keep eligible studies without a supervised comparator or without a positive difference. Exclude selection, retrieval and schema-only policies, SQL as an intermediate output for another task, offline distillation alone and direct preference fitting alone. Prefer the proceedings version. Count a reused experiment once.

The pilot examined Zhong et al., Progress-SQL, FINER-SQL and the survey by Dave et al. Only Progress-SQL entered the proceedings sample. It lacked a supervised arm in its reproduced comparison. The external supervised systems are retained as sensitivity examples.

## Extracted pairs

A pair requires numerical single-database execution accuracy (EX) on the same split at the same nominal parameter count. A final vote is eligible. An oracle that credits any correct candidate is excluded. Split labels provide evidence of common questions without establishing identity of individual predictions.

Prefer a matched SFT continuation, then a supervised checkpoint in the training history, then an experimental SFT arm at the same scale and backbone. Generic instruction tuning is insufficient. The recorded categories are within-experiment stages (`within`), released supervised predecessors (`ancestor`) and parallel SFT arms (`parallel`). An SFT checkpoint may precede additional adaptation. These categories do not imply matched training budgets.

Within a comparator tier, prioritize BIRD development, Spider development, then the first remaining eligible split. Use the first eligible numbered table, full method, smallest available scale, single output over voting and printed order. Use the final supervised round for sequential SFT. The input already resolves method, comparator and decoder choices within a size and split. The script checks the split, table and size priorities against the recorded focal flag. Each study contributes one focal comparison. Other rows retain one eligible pair per development split and model size. CoSQL contributes its focal row only.

- `source_table` is the table number in the original study. `pdf_page` is the 1-based PDF page, which can differ from the printed proceedings page. Size is in billions of parameters.
- EX and secondary scores are percentages as printed. A difference is candidate minus baseline in percentage points. The threshold for tying an RL lead is 100 times the EX difference divided by RL EX, conditional on SFT losing no credit and the second assessment only removing passes.
- `NR` means unreported, `U` unclear, `NA` inapplicable and `EA` explicitly absent. An empty secondary score is missing, never zero. `TS` is test-suite accuracy, `EM` exact match and `5DB` agreement on the original and four additional databases. `SR` in study notes means success rate.
- The denominator counts positive focal EX differences. The numerator requires both systems to have been assessed on the same split by multi-instance execution or a question-aware human assessment. Only TS appears as a qualifying metric in the proceedings pair file. A common defined subset can count for coverage. Evaluating direction requires both metrics on comparable examples.
- A stricter definition requires full coverage and a check independent of the reward beyond the shared reference, with blinding for human review. No focal pair met the primary definition, so the stricter count is also zero. The broad sensitivity permits model semantic judgments or exact match, which adds only MTSQL-R1. Its exact match was also part of the reward.
- Comparing coverage within studies at fixed size across both benchmarks and enumerating all choices of one row per study were exploratory additions. The frequencies are combinatorial counts, not probabilities or independent experiments.

## Separate sensitivity analyses

The supplementary ranked web query on 21 December 2026 was `site:arxiv.org "text-to-sql" "reinforcement learning" "controlled" sft RLVR spurious comparative training analysis -site:github.com`. The limit was eight with no date filter. Three results were returned. Only two trained eligible generators. The preprint records are version 1 and never enter the main denominator.

Rows in sensitivity.csv illustrate alternative comparators, decoding, benchmark variants, another endpoint and the two preprint arms. SCOPE-SQL uses repair success. The standard-reasoning baseline for ReEx-SQL is itself an RL model. For the retail preprint, both arms use the same supervised comparator. The counterfactual arm is the focal choice. The single-database arm is an alternative. Keep only one at a time.

## Source checks requiring judgment

Check Ada-SQL Tables 3 and 6 for decoding comparability across starting, supervised and final stages. SQL-Trail Tables 1, 6 and 7 differ in the details they report about decoding and scores. Verify how the direct-output supervised comparator in ReEx-SQL Table 4 relates to the RL model, and check CORES Table 8 and Appendix E.1 for training exposure. For Progress-SQL, compare Table 1 with Table 13 before treating any external baseline as a matched SFT arm.
