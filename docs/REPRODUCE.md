# Reproduce the experiments

Run under Linux with Python 3.12 and uv 0.13.7. WSL2 works for CPU verifier tests.
The core/test/data extras do not install the large training/generation stack.

```bash
uv sync --frozen --extra test --extra data
uv run --no-sync pytest --junitxml=results/tests-reproduction.xml
uv run --no-sync python scripts/fetch_train.py --dataset spider --database-budget-mb 512
uv run --no-sync python scripts/fetch_train.py --dataset bird --database-budget-mb 12000
uv run --no-sync python -m sqlrl.data.prepare
uv run --no-sync python -m sqlrl.data.audit_gold --output results/gold-audit-reproduction
```

The BIRD archive is several GB; downloading all its TRAIN databases is deliberate.
Source reports list omitted databases when a lower download cap is chosen.
The fetcher never opens an official dev/test member. Train annotation members
and database hashes are saved; compare checksums against the committed manifest
before reproducing a research result. Upstream datasets can change.

On a CUDA machine, use the exact pinned training environment:

```bash
uv sync --frozen --extra train --extra data
uv run --no-sync python scripts/freeze_training_corpus.py
uv run --no-sync python -m sqlrl.eval.generate --config configs/base_zero.json
uv run --no-sync python -m sqlrl.eval.run --predictions results/runs/base_zero_seed42/predictions.jsonl --output results/evaluations/base_zero_seed42
uv run --no-sync python -m sqlrl.eval.generate --config configs/base_few.json
uv run --no-sync python -m sqlrl.train_sft.run --config configs/sft.json
uv run --no-sync python -m sqlrl.eval.generate --config configs/sft_eval.json
uv run --no-sync python -m sqlrl.eval.run --predictions results/runs/sft_eval_seed42/predictions.jsonl --output results/evaluations/sft_seed42
```

Before research reproduction, use the model revision already committed rather
than rerunning pin_model.py against a moving main branch. The pinning command
is for setting up a newly declared experiment. Adapt run output directories to
new unique names; existing evidence directories are never overwritten.

The [hosted baseline](PHASE2_BASELINES.md) uses the frozen
[Gemini free profile](../configs/free_batch8_v2/gemini.json). The CPU suite
checks the saved request hashes against archived zero-shot prompts offline.
Continuing generation requires the verified private prefix, the same model
version, confirmed free quota and disabled billing. Preserve the existing
answers and use only the remainder of the daily allowance. Keep credentials
and raw responses private.

vLLM 0.32.0 is locked as an optional generation extra. A separately hosted vLLM
endpoint can be used with the HTTP generator after explicitly configuring it.
The verified Phase 5 reference uses Transformers generation on a Tesla T4.

The independent CPU API integration uses a random tiny Qwen3 fixture, two LoRA
optimizer steps and adapter saving. It produces no benchmark accuracy:

```bash
uv venv /tmp/sqlrl-cpu-smoke
uv pip sync --python /tmp/sqlrl-cpu-smoke/bin/python requirements-cpu-smoke.lock --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
/tmp/sqlrl-cpu-smoke/bin/python scripts/smoke_sft_cpu.py
```

The CPU-specific Torch build has its own hash-pinned lockfile; it does not replace
the GPU experiment environment. Existing smoke-result directories are preserved.

Preserve original gold labels and record proposed corrections in the failure
log. Official dev access follows the tagged, single-use [Phase 9 protocol](PHASE9_FINAL.md).

## Verify saved Phase 9 results on CPU

The one-time final evaluation is complete. To check the public report
without private data, run `uv run --no-sync python scripts/build_report.py --check`.
An authorized holder of the saved bundle can independently verify the
existing outputs offline. Use a fresh output file and compare it to the
[published receipt](../results/phase9_verified.json).

```bash
uv run --no-sync python scripts/verify_saved_final.py --run /path/to/sqlrl_phase9_final --output /tmp/sqlrl-phase9-replay.json
cmp /tmp/sqlrl-phase9-replay.json results/phase9_verified.json
```

The first command checks the frozen commit, manifest, prediction and score
checksums and replays aggregation and paired bootstrap from saved rows. It
uses no GPU, model endpoint, database connection, or source split download.
Keep raw outputs private. Do not rerun generation or reopen the official
dev data. See the [Phase 9 protocol](PHASE9_FINAL.md).
