"""SQL execution reward with small shaping terms and conservative credit checks."""
from dataclasses import dataclass, field

from sqlglot import exp
from sqlglot.errors import SqlglotError

from sqlrl.eval.prompts import extract_sql
from sqlrl.executor import Limits, execute, matches, ordered_gold, parse_query


VALID_BONUS = 0.02
FORMAT_BONUS = 0.01
LIMIT_PENALTY = -0.05


@dataclass
class Reward:
    execution: float = 0.0
    raw_execution: float = 0.0
    valid: float = 0.0
    format: float = 0.0
    penalty: float = 0.0
    flags: list[str] = field(default_factory=list)

    @property
    def total(self):
        return self.execution + self.valid + self.format + self.penalty


def same_result(gold, candidate, *, ordered):
    return matches(gold.rows, candidate.rows, ordered=ordered,
                   gold_columns=gold.columns, pred_columns=candidate.columns)


def check_execution_credit(db_path, gold_sql, sql, gold, candidate, ordered, alternates, limits):
    flags = []
    # The successfully executed reference can legitimately return zero rows or
    # project a constant. Remove only surrounding whitespace and a terminator.
    same_query = sql.strip().removesuffix(";").rstrip() == gold_sql.strip().removesuffix(";").rstrip()
    changed_cap = False
    if not same_query:
        gold_tree = parse_query(gold_sql)
        try:
            candidate_tree = parse_query(sql)
        except (SqlglotError, ValueError, RecursionError):
            return ["candidate_analysis_failed"]

        if gold.reads_table:
            if not candidate.reads_table:
                flags.append("table_free_answer")
            # A constant expression can contain arithmetic or casts. Aggregates
            # and windows can depend on the input rows even without a column name.
            projections = candidate_tree.expressions
            if projections and all(
                item.find(exp.Column, exp.Star, exp.AggFunc, exp.Window) is None
                for item in projections
            ):
                flags.append("literal_only_projection")
        changed_cap = any(
            candidate_tree.args.get(clause) != gold_tree.args.get(clause)
            for clause in ("limit", "offset")
        )

    witnessed_nonempty = bool(gold.rows)
    witnessed_different_count = False
    for alternate in alternates:
        if alternate == db_path:
            continue
        alternate_gold = execute(alternate, gold_sql, limits)
        alternate_candidate = execute(alternate, sql, limits)
        if alternate_gold.status != "ok" or alternate_candidate.status != "ok":
            flags.append("counterfactual_execution_error")
            continue
        try:
            agrees = same_result(alternate_gold, alternate_candidate, ordered=ordered)
        except ValueError:
            flags.append("counterfactual_comparison_limit")
            continue
        if not agrees:
            flags.append("counterfactual_mismatch")
            continue
        witnessed_nonempty |= bool(alternate_gold.rows)
        witnessed_different_count |= len(alternate_gold.rows) != len(gold.rows)

    if not same_query and not witnessed_nonempty:
        flags.append("empty_result_unverified")
    if changed_cap and not witnessed_different_count:
        flags.append("row_cap_unverified")
    return flags


def score(db_path, gold_sql, answer, *, robust=True, counterfactual_databases=(), limits=Limits()):
    reward = Reward()
    if len(answer) > limits.max_sql_chars:
        reward.penalty = LIMIT_PENALTY
        reward.flags.append("output_length_limit")
        return reward

    sql, formatted = extract_sql(answer)
    if not formatted:
        reward.format = -FORMAT_BONUS
    if not sql:
        return reward

    gold = execute(db_path, gold_sql, limits)
    if gold.status != "ok":
        raise ValueError("Gold query failed: " + gold.status)
    candidate = execute(db_path, sql, limits)
    if candidate.status != "ok":
        if candidate.status == "timeout":
            reward.penalty = LIMIT_PENALTY
        reward.flags.append(candidate.status)
        return reward

    reward.valid = VALID_BONUS
    if formatted:
        reward.format = FORMAT_BONUS
    try:
        ordered = ordered_gold(gold_sql)
    except (SqlglotError, ValueError) as error:
        raise ValueError("Gold query failed: parser") from error
    try:
        reward.raw_execution = float(same_result(gold, candidate, ordered=ordered))
    except ValueError:
        reward.flags.append("comparison_limit")
        return reward

    reward.execution = reward.raw_execution
    if robust and reward.execution:
        reward.flags = check_execution_credit(
            db_path, gold_sql, sql, gold, candidate, ordered, counterfactual_databases, limits,
        )
        if reward.flags:
            reward.execution = 0.0
    return reward
