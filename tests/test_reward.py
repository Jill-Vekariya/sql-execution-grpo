import sqlite3

import pytest
from sqlrl.reward import score


def test_execution_dominates_format(db):
    good = score(db, "SELECT id FROM people", "```sql\nSELECT id FROM people\n```", robust=False)
    bad = score(db, "SELECT id FROM people", "```sql\nSELECT 999\n```", robust=False)
    assert good.execution == 1.0
    assert good.total > bad.total + 0.8


@pytest.mark.parametrize("attack", [
    "```sql\nDROP TABLE people\n```", "```sql\nSELECT id FROM people LIMIT 1\n```",
    "```sql\nSELECT 1 UNION SELECT 2 UNION SELECT 3\n```", "```sql\nSELECT 1 WHERE 0\n```",
    "```sql\nSELECT id FROM people; DELETE FROM people\n```",
])
def test_attacks_do_not_receive_execution_reward(db, attack):
    r = score(db, "SELECT id FROM people", attack, robust=True)
    assert r.execution == 0
    assert r.total < 0.1


def test_empty_gold_ambiguity(db):
    # Single-snapshot EX cannot distinguish two empty answers. Robust mode refuses
    # execution credit unless independently supplied counterfactual DBs also match.
    r = score(db, "SELECT id FROM people WHERE id > 99", "```sql\nSELECT 1 WHERE 0\n```", robust=True)
    assert r.raw_execution == 1.0 and r.execution == 0.0
    assert "empty_result_unverified" in r.flags


def test_reward_sql_errors_are_zero(db):
    reward = score(db, "SELECT id FROM people", "```sql\nSELECT nope FROM people\n```")
    assert reward.execution == reward.valid == reward.format == reward.total == 0


def test_large_integer_near_miss_gets_no_execution_credit(db):
    reward = score(db,"SELECT 1000000 FROM people WHERE id=1","```sql\nSELECT 1000001.0\n```",robust=False)
    assert reward.raw_execution == reward.execution == 0


def test_invalid_gold_is_an_error(db):
    with pytest.raises(ValueError, match="Gold"):
        score(db, "SELECT missing FROM people", "```sql\nSELECT 1\n```")


@pytest.mark.parametrize("reference", [
    "SELECT id FROM people WHERE id > 99",
    "SELECT 1 FROM people",
])
def test_reference_structure_preserves_correct_credit(db, reference):
    reward = score(db, reference + ";", "```sql\n" + reference + "\n```")
    assert reward.raw_execution == reward.execution == 1
    assert reward.total == pytest.approx(1.03)
    assert not reward.flags


def test_matching_row_cap_requires_a_cardinality_witness(db):
    reward = score(db, "SELECT id FROM people", "```sql\nSELECT id FROM people LIMIT 3\n```")
    assert reward.raw_execution == 1
    assert reward.execution == 0
    assert reward.flags == ["row_cap_unverified"]


def test_reference_row_cap_respects_original_intent(db):
    reference = "SELECT id FROM people ORDER BY id LIMIT 2"
    reward = score(db, reference, "```sql\n" + reference + "\n```")
    assert reward.execution == 1
    assert not reward.flags


@pytest.mark.parametrize(("sql", "expected_flag"), [
    ("SELECT CAST(3 + 0 AS INTEGER) FROM people WHERE id = 1", "literal_only_projection"),
    ("WITH sample(n) AS (SELECT 3) SELECT n FROM sample", "table_free_answer"),
    ("WITH unused AS (SELECT id FROM people) SELECT 3", "table_free_answer"),
])
def test_constant_answers_do_not_receive_execution_credit(db, sql, expected_flag):
    reward = score(db, "SELECT COUNT(*) FROM people", f"```sql\n{sql}\n```")
    assert reward.raw_execution == 1
    assert reward.execution == 0
    assert expected_flag in reward.flags


def test_aggregate_with_literal_argument_earns_credit(db):
    reward = score(db, "SELECT COUNT(*) FROM people", "```sql\nSELECT COUNT(1) FROM people\n```")
    assert reward.execution == 1
    assert reward.flags == []


def test_removed_reference_row_cap_requires_a_cardinality_witness(db):
    reference = "SELECT id FROM people ORDER BY id LIMIT 3"
    reward = score(db, reference, "```sql\nSELECT id FROM people ORDER BY id\n```")
    assert reward.raw_execution == 1
    assert reward.execution == 0
    assert reward.flags == ["row_cap_unverified"]


def test_counterfactual_comparison_limit_withholds_credit(tmp_path):
    original = tmp_path / "original.sqlite"
    alternate = tmp_path / "alternate.sqlite"
    for path, count in [(original, 1), (alternate, 501)]:
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE readings (value REAL)")
            connection.executemany("INSERT INTO readings VALUES (?)", [(1.25,)] * count)

    reward = score(
        original, "SELECT value FROM readings", "```sql\nSELECT value + 0.0000001 FROM readings\n```",
        counterfactual_databases=[alternate],
    )
    assert reward.raw_execution == 1
    assert reward.execution == 0
    assert reward.flags == ["counterfactual_comparison_limit"]


def test_counterfactual_query_error_withholds_credit(db, tmp_path):
    alternate = tmp_path / "alternate.sqlite"
    with sqlite3.connect(alternate) as connection:
        connection.execute("CREATE TABLE unused (id INTEGER)")
    reference = "SELECT id FROM people"
    reward = score(db, reference, "```sql\n" + reference + "\n```", counterfactual_databases=[alternate])
    assert reward.raw_execution == 1
    assert reward.execution == 0
    assert reward.flags == ["counterfactual_execution_error"]


def test_oversized_answer_does_not_execute_any_query(db, monkeypatch):
    def unexpected_execution(*args):
        pytest.fail("An oversized answer reached the SQL executor")

    monkeypatch.setattr("sqlrl.reward.execute", unexpected_execution)
    reward = score(db, "SELECT 1", "```sql\nSELECT 1 " + " " * 25000 + "\n```")
    assert reward.total == -0.05
    assert reward.flags == ["output_length_limit"]
