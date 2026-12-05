"""Build a self-contained private Kaggle notebook without GitHub credentials."""
import ast
import base64
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

REV = "5a0daf148d3803cd5d26411d33783fca9b32fc6f"
paths = [
    "src", "requirements-free.lock", "pyproject.toml",
    "configs/free_batch8_v2/sft_t4_resume.json",
    "configs/free_batch8_v2/sft_eval.json",
    "scripts/colab_restore_private.py", "scripts/restore_t4_checkpoint.py",
    "scripts/restore_t4_bundle.py", "scripts/fetch_train.py",
    "scripts/run_batched_generation.py", "scripts/verify_saved_run.py",
    "data/manifests/val.jsonl", "data/manifests/checksums.json",
    "results/data_audit.json",
]
raw = subprocess.check_output(["git", "archive", "--format=zip", REV, *paths])
buffer = io.BytesIO()
with zipfile.ZipFile(io.BytesIO(raw)) as source, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
    for member in source.infolist():
        if not member.is_dir():
            target.writestr(zipfile.ZipInfo(member.filename), source.read(member), compress_type=zipfile.ZIP_DEFLATED)
    for name in ("scripts/restore_t4_extracted.py", "scripts/prepare_val_t4.py"):
        target.writestr(zipfile.ZipInfo(name), Path(name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
payload = buffer.getvalue()
digest = hashlib.sha256(payload).hexdigest()
original = json.loads(Path("notebooks/Phase03_Kaggle_SFT_Resume.ipynb").read_bytes())
cells = [c for c in original["cells"] if c["cell_type"] == "code"]
config, setup, training = ["".join(c["source"]) for c in cells]
config = config.replace('RECOVERY_NAME = "sqlrl-phase3-recovery-step-90.zip"', 'RECOVERY_NAME = "sqlrl-phase3-recovery-step-20.zip"').replace(
    'c5e7edcec3c0aafa926a6b96054278bf44a65d6e242ebb48fadd4ad34d96736a',
    'ec1a40143f116169ebb4e375b39551224c556bf3199aaaa36eb0422697640cf4')
config += '\nimport time\nNOTEBOOK_STARTED = time.monotonic()\nNOTEBOOK_SECONDS = 36000\n'
config += 'SOURCE_SHA256 = ' + repr(digest) + '\nSOURCE_B64 = ' + repr(base64.b64encode(payload).decode()) + '\n'
setup = setup.replace('import json\n', 'import json\nimport base64\nimport hashlib\nimport io\nimport zipfile\n')
start = setup.index('if not (project / ".git").is_dir():')
end = setup.index('for relative, target in (', start)
setup = setup[:start] + '''source_bytes = base64.b64decode(SOURCE_B64)
if hashlib.sha256(source_bytes).hexdigest() != SOURCE_SHA256:
    raise ValueError("Pinned source bundle digest differs")
with zipfile.ZipFile(io.BytesIO(source_bytes)) as archive:
    for member in archive.infolist():
        destination = project / member.filename
        if not destination.resolve().is_relative_to(project.resolve()):
            raise ValueError("Unsafe source archive path")
        if destination.exists() and destination.read_bytes() != archive.read(member):
            raise ValueError("Preserving different source")
    archive.extractall(project)
print("Verified pinned source bundle", SOURCE_SHA256, flush=True)

''' + setup[end:]
setup = setup.replace('if PRIOR_OUTPUT:', '''if PRIOR_OUTPUT:
        import hashlib
        prior_manifest = Path(PRIOR_OUTPUT) / "phase3_output_manifest.json"
        saved = json.loads(prior_manifest.read_bytes())
        if saved["final_test_accessed"] is not False or saved["source_sha256"] != SOURCE_SHA256:
            raise ValueError("Prior output does not match this experiment")
        for relative, expected in saved["files"].items():
            p = Path(PRIOR_OUTPUT) / relative
            if not p.resolve().is_relative_to(Path(PRIOR_OUTPUT).resolve()):
                raise ValueError("Unsafe prior output path")
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError("Prior output hash mismatch: " + relative)''',1)
setup = setup.replace('def run(*args, output=False):','def run(*args, output=False, timeout=None):').replace('capture_output=output','capture_output=output, timeout=timeout')
start = training.index('    archives = list(KAGGLE_INPUT.rglob(RECOVERY_NAME))')
end = training.index('\nstate =', start)
training = training[:start] + '''    archives = list(KAGGLE_INPUT.rglob(RECOVERY_NAME))
    if len(archives) == 1:
        restored = json.loads(run(python, "scripts/restore_t4_bundle.py",
                                  str(archives[0]), "--sha256", RECOVERY_SHA256, output=True))
    elif not archives:
        restored = json.loads(run(python, "scripts/restore_t4_extracted.py",
                                  str(KAGGLE_INPUT), output=True))
    else:
        raise ValueError("Ambiguous recovery ZIP inputs")
    if restored["step"] != 20:
        raise ValueError("Expected the approved step-20 recovery")
    (WORKING / "recovery_receipt.json").write_text(json.dumps(restored, indent=2))
    print(json.dumps(restored, indent=2), flush=True)
''' + training[end:]
# Validate the selected checkpoint's schedule before invoking the unchanged trainer.
training = training.replace('    print(f"Resuming at optimizer step {step}", flush=True)', '''    checkpoint_state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    if checkpoint_state.get("max_steps") != 807 or not 20 <= step <= 807:
        raise ValueError("Original optimizer schedule differs")
    print(f"Resuming at optimizer step {step} of 807", flush=True)''')
evaluation = '''# Only the final epoch adapter may be evaluated.
import hashlib
from pathlib import Path
report = {"phase": 3, "final_test_accessed": False, "phase3_sft_complete": False}
def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def remaining():
    return max(0, int(NOTEBOOK_SECONDS - (time.monotonic() - NOTEBOOK_STARTED)))

def complete_validation():
    if state.get("status") != "trained":
        report.update({"status":"training_paused" if state.get("status")=="paused" else "training_or_restore_blocked", "training_status":state})
        return
    checkpoints = sorted((trainer_run / "checkpoints").glob("checkpoint-*"),
                         key=lambda p:int(p.name.split("-")[-1]))
    final_state = json.loads((checkpoints[-1] / "trainer_state.json").read_bytes())
    if final_state["global_step"] != 807 or final_state["max_steps"] != 807:
        raise ValueError("Full SFT epoch not verified")
    adapter = trainer_run / "adapter" / "adapter_model.safetensors"
    if not adapter.is_file() or not adapter.stat().st_size:
        raise ValueError("Missing final adapter")
    report.update({"training_status":state,"adapter_sha256":digest(adapter),
                   "optimizer_steps":807})
    if remaining() < 1800:
        report["status"] = "trained_validation_deferred"
        return
    db_receipt = run(python, "scripts/prepare_val_t4.py", output=True,
                     timeout=max(1, remaining()-300))
    (WORKING / "val_database_verification.json").write_text(db_receipt)
    val_config = json.loads((project / "configs/free_batch8_v2/sft_eval.json").read_bytes())
    val_config.update(output="results/phase3_t4_sft/sft_eval",
                      adapter="results/phase3_t4_sft/sft/adapter")
    val_config_path = WORKING / "sft_eval_config.json"
    val_config_path.write_text(json.dumps(val_config, indent=2))
    gen = WORKING / "run" / "sft_eval"
    val_eval = WORKING / "run" / "sft_eval_evaluation"
    timing = WORKING / "evaluation_sessions.jsonl"
    if not (gen / "status.json").exists() or json.loads((gen / "status.json").read_bytes()).get("status") != "completed":
        started = time.monotonic()
        try:
            args = [python, "scripts/run_batched_generation.py", "--config", str(val_config_path)]
            if gen.exists():
                args.append("--resume")
            run(*args, timeout=max(1, remaining()-300))
        finally:
            with timing.open("a") as f:
                f.write(json.dumps({"generation_elapsed_s":time.monotonic()-started})+"\\n")
    if not (val_eval / "summary.json").is_file():
        if val_eval.exists():
            val_eval.rename(val_eval.with_name("sft_eval_interrupted_"+str(int(time.time()))))
        run(python,"-m","sqlrl.eval.run","--predictions",str(gen/"predictions.jsonl"),
            "--output",str(val_eval),"--seed","42",timeout=max(1,remaining()-180))
    run(python, "scripts/verify_saved_run.py", "--help")
    # Replay the exact saved VAL metrics and all ordered question IDs.
    replay = run(python, "-c", "import sys,json; sys.path.insert(0,'scripts'); from verify_saved_run import verify; print(json.dumps(verify(sys.argv[1],sys.argv[2],verify_val_bytes=True)))",
                 str(gen),str(val_eval),output=True,timeout=max(1,remaining()-120))
    receipt = json.loads(replay)
    if receipt["questions"] != 2304 or not receipt["passed"]:
        raise ValueError("Incomplete VAL evaluation")
    eval_hours = sum(json.loads(line)["generation_elapsed_s"] for line in timing.read_text().splitlines()) / 3600 if timing.exists() else None
    report.update({"status":"sft_and_val_verified","phase3_sft_complete":True,
                   "val_receipt":receipt,"validation_summary":json.loads((val_eval/"summary.json").read_bytes()),
                   "recorded_training_gpu_hours":state["gpu_hours"],"recorded_generation_gpu_hours":eval_hours,
                   "training_cost_usd":state["training_cost_usd"],"generation_cost_usd":0,
                   "prior_discarded_training_elapsed_lower_bound_s":7183.327400129,
                   "cost_scope":"Free Kaggle allocation; recorded compute time, not full provider quota usage"})
try:
    complete_validation()
except Exception as exc:
    report.update({"status":"validation_pending_or_failed","reason":type(exc).__name__+": "+str(exc)[:500]})
    print(report["reason"],flush=True)
finally:
    (WORKING / "phase3_report.json").write_text(json.dumps(report,indent=2))
    # Hash the persisted private output so a later session can verify it before using it.
    manifest_path = WORKING / "phase3_output_manifest.json"
    files = {p.relative_to(WORKING).as_posix():digest(p) for p in sorted(WORKING.rglob("*"))
             if p.is_file() and p != manifest_path}
    manifest_path.write_text(json.dumps({"source_sha256":SOURCE_SHA256,"files":files,
                                       "final_test_accessed":False},indent=2))
    print(json.dumps(report,indent=2),flush=True)
'''
# Preserve the report and private checkpoint state even when training fails.
training = 'try:\n' + '\n'.join('    '+line if line else '' for line in training.splitlines()) + '''
except Exception as exc:
    print("Training/restore blocked:", type(exc).__name__, str(exc)[:500], flush=True)
    state = {"status":"blocked_or_failed","reason":type(exc).__name__+": "+str(exc)[:500]}
'''
def cell(source):
    ast.parse(source)
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":source.splitlines(keepends=True)}
notebook = dict(original)
notebook["cells"] = [{"cell_type":"markdown","metadata":{},"source":["# Private Phase 3 — verified step-20 Kaggle recovery\n","Only SFT and project VAL. No final test or GRPO.\n"]}, *map(cell,[config,setup,training,evaluation])]
out = Path("notebooks/Phase03_Kaggle_SFT_Step20.ipynb")
out.write_text(json.dumps(notebook,indent=1),encoding="utf-8")
print(json.dumps({"notebook":str(out),"bytes":out.stat().st_size,"source_sha256":digest,"source_revision":REV,"code_cells":4}))
