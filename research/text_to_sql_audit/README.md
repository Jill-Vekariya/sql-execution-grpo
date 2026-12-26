# How Often Are Reported Reinforcement Learning Gains in Text-to-SQL Checked? A Proceedings Audit

This directory contains the audit data and code for the revised paper. No observations come from the separate model-training project. The 2,304 original selections are combinations of published comparisons.

## Reproduce the analysis

Use Python 3.10 or newer in this directory. The following commands use only the standard library, require no network access and never run a model.

```sh
python -B reproduce.py
python -B reproduce.py --output replay
python -B -m unittest test_audit test_revision
```

Choose a fresh output directory. The first two commands check the input digests in SHA256SUMS, reproduce the historical results in expected/ and call recalculate.py to build the revised tables from the row records. They compare all generated table files with tables/. With --output, read replay/audit.json for the revised abstract counts, replay/tables/ for every table, and replay/summary.json for the original results. The legacy summary describes only the original row set. To generate the revised tables separately, run `python -B recalculate.py new_tables`.

## What was checked by people

The authors report that they independently checked the original screening decisions, extracted scores and table locators against the proceedings PDFs and jointly adjudicated comparator classifications. Both also manually checked the 61 additional PDFs, 12 Spider test pairs and all comparator classifications against the sources. The records give the resulting classifications. They do not document individual agreement rates, timestamps or a blinded assessment. OpenAI Codex (GPT-6) assisted with framing, searches, initial extraction and coding, software, analysis and writing.

## What the software checks

The scripts test identifiers, group membership, transcription consistency, counts, arithmetic, seeded selection and output agreement. They cannot establish whether training met the eligibility rule, whether two systems share a starting checkpoint or whether a source omitted an evaluation. The script uses the supplied assessments. In particular, ReEx-SQL's supervised scale and lineage are inferred. Omitting that study leaves 0/8 under either priority. For source and rule details see METHODS.md and DATA_GUIDE.txt.

## Files and results

| Manuscript location | Inputs or procedure | Expected result |
|---|---|---|
| Appendix A | inputs/screen.csv, inputs/decisions.csv, inputs/studies.csv, screening_review.csv | 10,440 records, 98 matches, 13 eligible. The 85 exclusions split into 40, 4 and 41. The last group combines the original 2 and 39 without changing eligibility. |
| Additional PDF check | nonhit_check.csv, additional_check_plan.txt, diagnostic_terms.txt | 16 title-only, 5 targeted and 40 seeded records. The only text-layer SQL match was a decoding-speed evaluation. This diagnostic cannot estimate recall. |
| Tables 1–3 and B.1 | inputs/pairs.csv, criteria.csv, candidate_decisions.csv, source_pages.csv, inputs/sensitivity.csv | 26 original pairs. Primary coverage 0/9. Any positive comparison by study 1/9. Spider-first 1/9. |
| Table 4 | recalculate.py, criteria.csv, spider_test_extension.csv | 2,304 original selections, 384 omitting SQL-Trail Table 7, 3,456 adding the two EXPO-SQL test rows, 46,656 adding all 12 test rows including those two. |
| Preprint analysis | inputs/supplementary_search.csv, seed_differences.csv, historical_searches.csv | Separate preprint scenarios. The two retail arms share a baseline and are alternatives. |

See tables/T1.csv through tables/T4.csv, tables/A1.csv, tables/B1.csv, tables/Spider_test.csv, tables/coverage.csv, tables/other_scores.csv and tables/summary.json. Import fractions as text. Article IDs and PDF links locate the primary evidence. Third-party PDFs and private author records are excluded.

## Optional search replay

Save the original ACL Anthology 2026 event HTML pages as eacl.html, acl.html and emnlp.html in one directory. With lxml installed, run `python -B rescreen.py /path/to/event-pages`. Later page or metadata changes may affect flags. This replay tests the title and abstract filter. It does not repeat human full-text assessment.
