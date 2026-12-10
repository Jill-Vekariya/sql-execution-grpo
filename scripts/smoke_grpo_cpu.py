"""Exercise the pinned GRPO API on a random tiny model and fixed toy completions."""
import argparse
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from sqlrl.common import seed_everything, write_json
from sqlrl.train_grpo.run import create_trainer, summarize_run


def smoke(output, group_size, beta):
    output.mkdir()
    torch.set_num_threads(2)
    seed_everything(42)
    words = "[UNK] [PAD] [EOS] Question people SELECT id FROM WHERE = 1".split()
    vocab = {token: index for index, token in enumerate(words)}
    raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                        pad_token="[PAD]", eos_token="[EOS]")
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocab), hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=128, pad_token_id=1, eos_token_id=2, tie_word_embeddings=True,
    ))

    def fixture_generate(input_ids, **kwargs):
        correct = [vocab[token] for token in "SELECT id FROM people [EOS]".split()]
        incorrect = [vocab[token] for token in "SELECT id FROM people WHERE id = 1 [EOS]".split()]
        padded = correct + [tokenizer.pad_token_id] * (len(incorrect) - len(correct))
        suffixes = [padded if index % 2 == 0 else incorrect for index in range(len(input_ids))]
        return torch.cat((input_ids, input_ids.new_tensor(suffixes)), dim=1)

    base.generate = fixture_generate
    model = get_peft_model(base, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]
    ))
    database = output / "fixture.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE people(id INTEGER)")
        connection.executemany("INSERT INTO people VALUES (?)", [(1,), (2,), (3,)])
    rows = [{"prompt": "Question people", "question_id": str(i), "database_path": str(database),
             "gold_sql": "SELECT id FROM people"} for i in range(4)]
    config = {"max_steps": 2, "save_steps": 2, "seed": 42, "accumulation_steps": group_size,
              "num_generations": group_size, "max_completion_length": 12, "temperature": 0.8,
              "beta": beta, "learning_rate": 0.001}
    trainer, before = create_trainer(model, tokenizer, rows, output, config, cpu=True)
    trainer.train()
    receipt = summarize_run(output, 2, group_size)
    expected = 0.5
    if abs(receipt["mean_adjusted_execution"] - expected) > 1e-6:
        raise AssertionError("Fixture produced unexpected SQL execution rewards")
    if not any(not torch.equal(model.get_parameter(name).detach(), value) for name, value in before.items()):
        raise AssertionError("CPU fixture did not change the LoRA adapter")
    if any(not torch.equal(model.get_parameter(name.replace(".default.", ".ref.")).detach(), value)
           for name, value in before.items()):
        raise AssertionError("CPU fixture changed the frozen KL reference")
    checkpoint = output / "checkpoints" / "checkpoint-2" / "adapter_model.safetensors"
    if not checkpoint.is_file():
        raise AssertionError("CPU fixture did not save its adapter")
    return {"config": config, "metrics": receipt, "adapter_updated": True,
            "reference_unchanged": True, "checkpoint_saved": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        root = Path(folder)
        variants = [smoke(root / f"group-{group}", group, beta)
                    for group, beta in [(2, 0.02), (4, 0.04)]]
    write_json(args.output, {
        "device": "cpu", "model": "random_tiny_qwen3", "forced_fixture_completions": True,
        "benchmark_result": False, "final_test_accessed": False, "variants": variants,
    })
    print(json.dumps({"cpu_variants_passed": len(variants)}))


if __name__ == "__main__":
    main()
