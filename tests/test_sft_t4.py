from types import SimpleNamespace

import pytest

from sqlrl.common import sha256
from sqlrl.train_sft.run import prepare_fp16_trainables, verify_frozen_data


class Parameter:
    def __init__(self, dtype, trainable):
        self.data = self
        self.dtype = dtype
        self.requires_grad = trainable

    def to(self, dtype):
        return Parameter(dtype, self.requires_grad)


def test_mixed_precision_promotes_only_trainable_adapter_weights():
    adapter = Parameter("bf16", True)
    base = Parameter("nf4", False)
    model = SimpleNamespace(named_parameters=lambda: [("adapter", adapter), ("base", base)])

    assert prepare_fp16_trainables(model, "fp32") == [("adapter", adapter)]
    assert adapter.data.dtype == "fp32"
    assert base.data.dtype == "nf4"


def test_frozen_sft_input_must_match_both_checksums(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    train.write_text("train")
    val.write_text("val")
    config = {"train_data": train, "val_data": val,
              "frozen_data_sha256": {"train_data": sha256(train), "val_data": sha256(val)}}

    assert verify_frozen_data(config)
    val.write_text("different")
    with pytest.raises(ValueError, match="frozen SFT inputs"):
        verify_frozen_data(config)
