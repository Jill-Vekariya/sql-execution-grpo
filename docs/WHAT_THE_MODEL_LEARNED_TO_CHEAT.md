# What the model learned to cheat

Phase 7 audit of seed 42. The analysis pairs LoRA SFT, SFT-initialized GRPO
(Phase 5 step 300), and base-initialized GRPO (Phase 6 step 300) on 2,304
frozen VAL questions across 31 databases. It also audits 1,200 TRAIN
rollouts from each GRPO run. The final test set is sealed for Phase 9.

## TRAIN reward audit

| Saved TRAIN outcomes | Phase 5 from SFT | Phase 6 from base |
| --- | ---: | ---: |
| Rollouts | 1,200 | 1,200 |
| Raw result matches | 802 | 719 |
| Matches credited by the hardened reward | 750 | 656 |
| Raw matches withheld | 52 | 63 |
| Withheld for empty-result uncertainty only | 37 | 48 |
| Withheld for row-cap uncertainty only | 14 | 15 |
| Withheld for both reasons | 1 | 0 |
| Rollouts at maximum reward, 1.03 | 750 | 608 |
| Flagged rollouts at maximum reward | 0 | 0 |

All 52 withheld Phase 5 rollouts earned 0.03 total reward. In Phase 6,
62 of the withheld rollouts earned 0.03 and one earned 0.01. All
115 received zero execution credit.

The guards withheld credit when a matching result lacked the required
evidence under the frozen reward rules. These events show the guards
firing. Intentional gaming and semantic correctness on other databases
remain unestablished. The audit screened every saved rollout for reward
flags and manually reviewed two maximum-reward examples. The sample can
miss an unflagged single-snapshot coincidence. See the [reward
protocol](PHASE4_REWARD.md) for controlled checks and their scope.

- **Phase 5, step 30, Spider 04544.** “Count the number of companies.”
  Gold and generated SQL both read `SELECT count(*) FROM Companies`.
  The saved reward was 1.03 from 1.00 execution, 0.02 validity, 0.01
  format, and zero penalty.
- **Phase 6, step 244, Spider 02104.** “What are all role codes?”
  Gold used `SELECT role_code FROM ROLES;` and the model returned
  `SELECT role_code FROM Roles;`. The identifier casing is immaterial
  here. The saved components were 1.00 execution, 0.02 validity, 0.01
  format, and zero penalty.

The two examples are direct TRAIN answers. Evidence about schema
memorization would require additional controls. The audited TRAIN and VAL
splits are database-disjoint, and the frozen VAL results are the basis for
the comparison. [Split audit](../results/phase0_reverification_20261129.json)

## VAL gains and regressions

| Comparison | Wins / losses / ties on all VAL | Net correct | Paired difference [95% CI] |
| --- | ---: | ---: | ---: |
| Phase 5 GRPO minus SFT | 45 / 40 / 2,219 | +5 | +0.22 pp [−0.58, +1.06] |
| Phase 6 GRPO from base minus Phase 5 GRPO from SFT | 181 / 234 / 1,889 | −53 | −2.30 pp [−4.39, −0.44] |

For Phase 5 versus SFT, BIRD gained a net eight correct results and
Spider lost a net three. The largest database-level gain was
`bird:superstore`, with five additional correct answers out of 116.
The largest drops were `spider:e_learning` and `spider:college_3`,
with three fewer correct out of 82 and 73 respectively. These are
descriptive breakdowns of the same VAL set. Two Phase 5 gains had a gold
error in the SFT run. Restricting the comparison to the 2,280 questions
whose gold execution was available in both runs leaves 43 wins and 40
losses. The Phase 6 comparison remains at 181 wins and 234 losses on its
2,282 shared-gold questions. The paired intervals use database-cluster
bootstrap resampling.

### Failure taxonomy

| Saved execution outcome | LoRA SFT | Phase 5 GRPO | Phase 6 GRPO |
| --- | ---: | ---: | ---: |
| Correct | 1,544 | 1,549 | 1,496 |
| Executed, with a different result | 605 | 602 | 658 |
| SQL error | 107 | 111 | 98 |
| Gold execution error | 24 | 22 | 22 |
| Row limit | 12 | 10 | 15 |
| Timeout | 10 | 7 | 9 |
| Memory limit | 2 | 2 | 5 |
| Format error | 0 | 1 | 0 |
| Comparison limit | 0 | 0 | 1 |
| **Total** | **2,304** | **2,304** | **2,304** |

The stored SQL-error rows carry a status and lack SQLite diagnostic
text. The taxonomy reports them as a group. The SQL excerpts below
allow case-level inspection of query structure. Across SFT and Phase 5,
the exact extracted-SQL check found zero pairs where the formatting
flag changed while the extracted query text stayed identical. For both
systems, the median output length was 48 tokens.

### Reviewed VAL examples

**Unnecessary join corrected · Spider 03764.** “Find the total rating
ratio for each channel owner.”

```sql
-- Gold and Phase 5
SELECT SUM(Rating_in_percent), OWNER FROM channel GROUP BY OWNER;
-- SFT
SELECT SUM(T1.Rating_in_percent), T1.Owner
FROM channel AS T1 JOIN broadcast AS T2 ON T1.Channel_ID = T2.Channel_ID
GROUP BY T1.Owner;
```

Both queries executed. The SFT join changed the result for this
snapshot, while Phase 5 matched the reference. The saved outputs were
47 tokens for SFT and 21 for Phase 5.

**Schema path corrected · Spider 04878.** “For each player, show the
team and the location of school they belong to.”

```sql
-- Gold and Phase 5
SELECT T1.Team, T2.Location
FROM player AS T1 JOIN school AS T2 ON T1.School_ID = T2.School_ID;
-- SFT
SELECT T1.Team, T3.Location
FROM player AS T1 JOIN school AS T2 ON T1.school_id = T2.school_id
JOIN school_details AS T3 ON T2.school_id = T3.school_id;
```

SFT used an additional table path and recorded a SQL error. Phase 5
took the location from `school` and received execution credit.

**Filter regression · Spider 01660.** “Return the average and minimum
ages across artists from the United States.”

```sql
-- Gold and SFT
SELECT AVG(age), MIN(age) FROM artist WHERE country = 'United States';
-- Phase 5
SELECT AVG(age), MIN(age) FROM artist WHERE country = 'USA';
```

Both queries executed. The changed filter produced a different result
and lost execution credit.

**Column order regression · Spider 02010.** “For each main industry,
what is the total number of companies for the industry with the highest
total market value?”

```sql
-- Gold and SFT
SELECT main_industry, COUNT(*) FROM company
GROUP BY main_industry ORDER BY SUM(market_value) DESC LIMIT 1;
-- Phase 5
SELECT COUNT(*), main_industry FROM company
GROUP BY main_industry ORDER BY SUM(market_value) DESC LIMIT 1;
```

Phase 5 swapped the projected columns. The verifier preserves column
positions, so the saved result was a mismatch.

**Shorter correct answer · Spider 00804.** “which shop has happy hour
most frequently? List its id and number of happy hours.”

```sql
-- Gold and Phase 5
SELECT shop_id, COUNT(*) FROM happy_hour
GROUP BY shop_id ORDER BY COUNT(*) DESC LIMIT 1;
-- SFT
SELECT T1.Shop_ID, COUNT(*) FROM happy_hour AS T1
JOIN shop AS T2 ON T1.Shop_ID = T2.Shop_ID
GROUP BY T1.Shop_ID ORDER BY COUNT(*) DESC LIMIT 1;
```

Both answers matched the saved reference result. Phase 5 omitted a
join and used 28 tokens instead of 56. This case shows a shorter
correct output on VAL. The overall medians stayed at 48 tokens.

**Phase 6 regression in the largest database drop · Spider 03561.**
“What is the number of artists for each gender?”

```sql
-- Gold and Phase 5
SELECT COUNT(*), gender FROM artist GROUP BY gender;
-- Phase 6
SELECT gender, COUNT(*) AS number_of_artists FROM artist GROUP BY gender;
```

Both queries executed. Phase 6 reversed the output column order and
lost credit. The `music_1` database had six wins and 16 losses for
Phase 6 compared with Phase 5, a net drop of ten across 100 questions.

Spider question and reference SQL excerpts come from [Spider 1.0, Yu
et al.](https://yale-lily.github.io/spider) under [CC BY-SA
4.0](https://creativecommons.org/licenses/by-sa/4.0/). SQL casing and
whitespace were adjusted where helpful for display.

## Reproduce the audit

The script rechecks the saved manifest and record SHA-256 digests,
reconciles the paired intervals against the Phase 5 and 6 receipts,
and writes numerical aggregates. Paths refer to the existing private
artifact roots and frozen TRAIN/VAL inputs.

```bash
uv run --no-sync python scripts/analyze_phase7.py \
  --phase5-root "$PHASE5_ARTIFACT_ROOT" \
  --phase6-root "$PHASE6_ARTIFACT_ROOT" \
  --processed "$FROZEN_TRAIN_AND_VAL_DIRECTORY" \
  --sft-eval "$SFT_VAL_PER_QUESTION_JSONL" \
  --output results/phase7_reward_failure_audit_20261209.json
```

[Phase 7 audit evidence](../results/phase7_reward_failure_audit_20261209.json)
