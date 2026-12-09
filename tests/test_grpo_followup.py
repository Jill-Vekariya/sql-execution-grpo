from types import SimpleNamespace

from sqlrl.reward import Reward
from sqlrl.train_grpo import run


def test_grpo_ablation_retains_timeout_penalty_and_validity_metric(monkeypatch, tmp_path):
    results = iter([
        Reward(execution=1, valid=0.02, format=0.01),
        Reward(penalty=-0.05, flags=["output_length_limit"]),
        Reward(penalty=-0.05, flags=["timeout"]),
    ])
    monkeypatch.setattr(run, "score", lambda *_: next(results))
    metrics = {}
    reward = run.make_reward(tmp_path, ["q"], profile="without_valid_and_length")
    totals = reward(
        ["correct", "too long", "timeout"], ["q"] * 3, ["gold"] * 3, ["db"] * 3, [[1]] * 3,
        SimpleNamespace(global_step=0), metrics.__setitem__,
    )
    assert totals == [1.01, 0, -0.05]
    assert metrics["sql/invalid_fraction"] == 2 / 3
    assert metrics["sql/valid"] == 0
