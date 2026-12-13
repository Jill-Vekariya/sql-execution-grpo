import runpy
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
audit = runpy.run_path(str(ROOT / "scripts/compare_lower_kl_train.py"))


def test_reference_summary_reproduces_from_the_saved_log():
    reference = audit["read"](ROOT / audit["REFERENCE"])
    steps = audit["load_steps"](ROOT / audit["REFERENCE_STEPS"], reference["steps_sha256"])
    saved = audit["read"](ROOT / audit["RECEIPT"])["comparison"]
    assert audit["summarize"](steps) == saved["all_steps"]["reference"]
    assert sum(saved["paired_question_groups"].values()) == 294


def test_pairing_excludes_missing_gold_from_both_runs():
    template = {metric: 0.0 for metric in audit["METRICS"].values()}
    template["reward_std"] = 0.0

    def step(number, credit, unavailable=0):
        return dict(template, step=number, **{"sql/execution": credit,
                                             "sql/gold_unavailable_fraction": unavailable})

    reference = [step(1, 1), step(2, 0.5), step(151, 1), step(152, 1)]
    lower = [step(1, 0, 1), step(2, 1), step(151, 0.75), step(152, 1)]
    result = audit["compare"](reference, lower)
    matched = result["matched_steps"]["all_matched"]
    assert result["groups_excluded_from_both"] == 1
    assert result["paired_question_groups"] == {"lower_kl_higher": 1, "reference_higher": 1, "tied": 1}
    assert matched["reference"]["groups"] == matched["lower_kl"]["groups"] == 3
    assert matched["reference"]["execution_points"] == 10
    assert matched["lower_kl"]["execution_points"] == 11


def test_changed_log_is_rejected_before_parsing(tmp_path):
    path = tmp_path / "steps.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        audit["load_steps"](path, "0" * 64)
