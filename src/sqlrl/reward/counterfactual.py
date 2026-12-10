"""Conservative row-cap checks for new evaluations with alternate databases."""
from sqlglot import exp

from sqlrl.eval.prompts import extract_sql
from sqlrl.executor import Limits, parse_query
from sqlrl.reward import score


def literal_integer(expression):
    sign = 1
    if isinstance(expression, exp.Neg):
        sign, expression = -1, expression.this
    if isinstance(expression, exp.Literal) and expression.is_int:
        return sign * int(expression.this)
    return None


def effective_row_cap(sql):
    query = parse_query(sql)
    limit = query.args.get("limit")
    offset = query.args.get("offset")
    if isinstance(limit, exp.Limit):
        value = literal_integer(limit.expression)
        if value is not None:
            limit = None if value < 0 else value
    if isinstance(offset, exp.Offset):
        value = literal_integer(offset.expression)
        if value is not None:
            offset = None if value <= 0 else value
    return limit, offset


def score_with_counterfactuals(db_path, gold_sql, answer, *, counterfactual_databases, limits=Limits()):
    """Require the same effective outer row cap before granting execution credit."""
    reward = score(
        db_path, gold_sql, answer,
        counterfactual_databases=counterfactual_databases, limits=limits,
    )
    if reward.execution:
        sql, _ = extract_sql(answer)
        # Extra databases can disprove a row cap. Agreement on smaller tables
        # cannot establish that a new finite cap is harmless on larger tables.
        if effective_row_cap(gold_sql) != effective_row_cap(sql):
            reward.execution = 0.0
            reward.flags.append("row_cap_unverified")
    return reward
