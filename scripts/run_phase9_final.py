"""Run the frozen final comparison once in a private GPU session."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256 as hash_bytes
import io
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time
import zipfile

from fetch_train import RangeReader
from run_batched_generation import generate_rows
from sqlrl.common import seed_everything, sha256, start_run, write_json, write_jsonl
from sqlrl.data import question_digest
from sqlrl.data.prepare import read_schema
from sqlrl.eval import paired_comparison, summarize
from sqlrl.eval.run import evaluate
from sqlrl.executor import Limits, execute


CONFIG = Path("configs/phase9_final.json")
ADAPTER_FILES = {"weights_sha256": "adapter_model.safetensors", "config_sha256": "adapter_config.json"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def verify_adapters(config, input_root):
    adapters = {}
    for name, adapter in config["systems"].items():
        if adapter is None:
            continue
        manifests = list(input_root.rglob(adapter["manifest"]))
        if len(manifests) != 1 or sha256(manifests[0]) != adapter["manifest_sha256"]:
            raise ValueError(f"Attach the verified private {name} artifact")
        manifest = manifests[0]
        files = json.loads(manifest.read_bytes())["files"]
        directory = Path(adapter["directory"])
        for field, filename in ADAPTER_FILES.items():
            relative = (directory / filename).as_posix()
            if files.get(relative) != adapter[field] or sha256(manifest.parent / relative) != adapter[field]:
                raise ValueError(f"Frozen {name} file differs: {filename}")
        adapters[name] = manifest.parent / directory
    return adapters


def verify_freeze(config):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tag = subprocess.check_output(
        ["git", "rev-parse", f"refs/tags/{config['freeze_tag']}^{{commit}}"], text=True
    ).strip()
    if commit != tag or subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("Check out the clean Phase 9 tag before opening the official dev sets")
    return commit


def verify_generation_environment(config):
    import torch
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("The frozen profile requires one visible Tesla T4")
    generation = config["generation"]
    snapshot_download(generation["model"], revision=generation["revision"],
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])
    return torch.cuda.get_device_name()


def training_index():
    manifests = json.loads(Path("data/manifests/checksums.json").read_bytes())
    audit = json.loads(Path("results/data_audit.json").read_bytes())
    db_ids, db_hashes, questions = set(), set(), set()
    for split in ("train", "val"):
        manifest = manifests[split]
        path = Path(manifest["path"])
        if sha256(path) != manifest["sha256"]:
            raise ValueError(f"Frozen {split} manifest changed")
        for row in read_jsonl(path):
            db_ids.add((row["dataset"], row["db_id"]))
            questions.add(row["question_sha256"])
            db_hashes.add(audit["sources"][row["dataset"]]["database_sha256"][row["db_id"]])
    return db_ids, db_hashes, questions


def unique_member(archive, filename, tail=None):
    nodes = [entry for entry in archive.infolist()
             if PurePosixPath(entry.filename).name == filename
             and "__MACOSX" not in PurePosixPath(entry.filename).parts
             and (tail is None or PurePosixPath(entry.filename).parts[-len(tail):] == tail)]
    if len(nodes) != 1:
        raise ValueError(f"Expected exactly one {filename} in the official archive")
    return nodes[0]


def official_rows(dataset, archive, source, work, train_db_ids, train_db_hashes):
    annotation = archive.read(unique_member(archive, "dev.json"))
    questions = json.loads(annotation)
    databases = sorted({row["db_id"] for row in questions})
    if len(questions) != source["questions"] or len(databases) != source["databases"]:
        raise ValueError(f"Unexpected upstream {dataset} official dev cohort")
    for db in databases:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", db) or (dataset, db) in train_db_ids:
            raise ValueError(f"Invalid or overlapping {dataset} database ID: {db}")

    archive_folder = "database" if dataset == "spider" else "dev_databases"
    with ExitStack() as stack:
        if dataset == "bird" and any(
            PurePosixPath(entry.filename).name == "dev_databases.zip"
            and "__MACOSX" not in PurePosixPath(entry.filename).parts for entry in archive.infolist()
        ):
            inner = work / "bird_dev_databases.zip"
            with archive.open(unique_member(archive, "dev_databases.zip")) as reader, inner.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=8 * 1024**2)
            archive = stack.enter_context(zipfile.ZipFile(inner))

        paths, schemas, hashes = {}, {}, {}
        for db in databases:
            filename = f"{db}.sqlite"
            member = unique_member(archive, filename, (archive_folder, db, filename))
            target = work / "databases" / dataset / db / filename
            target.parent.mkdir(parents=True)
            with archive.open(member) as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=8 * 1024**2)
            hashes[db] = sha256(target)
            if hashes[db] in train_db_hashes:
                raise ValueError(f"{dataset} official dev database hash overlaps TRAIN or VAL: {db}")
            paths[db], schemas[db] = target, read_schema(target)
            if not schemas[db]:
                raise ValueError(f"Missing schema for {dataset} official dev database: {db}")

    rows = []
    for index, row in enumerate(questions):
        db = row["db_id"]
        sql = row.get("SQL", row.get("query"))
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError(f"Missing gold SQL for {dataset} official dev row {index}")
        rows.append({
            "id": f"{dataset}:dev:{index:05d}", "dataset": dataset, "db_id": db,
            "split": "final", "source_split": "dev", "db_path": str(paths[db]),
            "question": row["question"], "sql": sql, "schema": schemas[db],
            "difficulty": row.get("difficulty", "unknown"), "evidence": row.get("evidence", ""),
        })
    return rows, {"databases": hashes, "annotation_sha256": hash_bytes(annotation).hexdigest()}


def final_intake(config, work, output, archives, train_index):
    train_db_ids, train_db_hashes, train_questions = train_index
    sources, retained, removed, manifest = {}, [], [], []
    for dataset, source in config["sources"].items():
        with ExitStack() as stack:
            if archives:
                filename = archives / f"{dataset}.zip"
                if source.get("archive_bytes", filename.stat().st_size) != filename.stat().st_size:
                    raise ValueError(f"Frozen {dataset} archive size differs")
                archive = stack.enter_context(zipfile.ZipFile(filename))
                provenance = {"archive_sha256": sha256(filename)}
            else:
                remote = stack.enter_context(RangeReader(source["url"]))
                if remote.size != source["archive_bytes"] or (source.get("etag") and remote.etag != source["etag"]):
                    raise ValueError(f"Frozen {dataset} archive metadata differs")
                reader = stack.enter_context(io.BufferedReader(remote, buffer_size=8 * 1024**2))
                archive = stack.enter_context(zipfile.ZipFile(reader))
                provenance = {"etag": remote.etag, "last_modified": remote.modified, "archive_bytes": remote.size}
            rows, evidence = official_rows(dataset, archive, source, work, train_db_ids, train_db_hashes)
        for row in rows:
            digest = question_digest(row["question"])
            entry = {key: row[key] for key in ("id", "dataset", "db_id", "split", "source_split")}
            entry["question_sha256"] = digest
            if digest in train_questions:
                removed.append(entry)
            else:
                retained.append(row)
                manifest.append(entry)
        sources[dataset] = {**provenance, **evidence, "url": source["url"], "upstream_questions": len(rows)}
    if not retained:
        raise ValueError("No eligible final questions")
    manifest_path = output / "final_manifest.jsonl"
    write_jsonl(manifest_path, manifest)
    write_jsonl(output / "cross_split_duplicates.jsonl", removed)
    write_json(output / "intake.json", {
        "sources": sources, "manifest_sha256": sha256(manifest_path),
        "questions": dict(Counter(row["dataset"] for row in retained)),
        "duplicates_removed": {dataset: sum(row["dataset"] == dataset for row in removed) for dataset in sources},
        "database_id_overlap": 0, "database_hash_overlap": 0, "question_hash_overlap": 0,
        "cross_split_duplicates_sha256": sha256(output / "cross_split_duplicates.jsonl"),
    })
    return retained


def paired_results(a, b, bootstrap):
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Prediction results do not align on the frozen final questions")
    if [r["id"] for r in a if r["status"] == "gold_error"] != [r["id"] for r in b if r["status"] == "gold_error"]:
        raise ValueError("Systems must share the same gold failures")
    return paired_comparison(
        [int(row["correct"]) for row in a], [int(row["correct"]) for row in b],
        [f"{row['dataset']}:{row['db_id']}" for row in a], **bootstrap
    )


def comparison_report(results, bootstrap):
    comparisons = {}
    for first, second in combinations(results, 2):
        a, b = results[first], results[second]
        comparisons[f"{second}_minus_{first}"] = {
            "all": paired_results(a, b, bootstrap),
            "gold_success_only": paired_results(
                [r for r in a if r["status"] != "gold_error"],
                [r for r in b if r["status"] != "gold_error"], bootstrap
            ),
        }
    return comparisons


def verify_predictions(config, rows, predictions, output, timings):
    limits = Limits(**config["executor"])
    gold = {row["id"]: execute(row["db_path"], row["sql"], limits) for row in rows}
    write_jsonl(output / "gold_status.jsonl", (
        {"id": key, "status": item.status, "elapsed_s": item.elapsed_s, "error": item.error}
        for key, item in gold.items()
    ))
    results, metrics = {}, {}
    for system, guesses in predictions.items():
        evaluated = evaluate(rows, guesses, limits, gold_results=gold)
        results[system] = evaluated
        per_question = output / system / "per_question.jsonl"
        write_jsonl(per_question, evaluated)
        metrics[system] = {
            "all": summarize(evaluated, **config["bootstrap"]),
            "by_dataset": {
                dataset: summarize([r for r in evaluated if r["dataset"] == dataset], **config["bootstrap"])
                for dataset in sorted({r["dataset"] for r in evaluated})
            },
            "generation_gpu_hours": timings[system],
            "generation_cash_cost_usd": 0,
            "predictions_sha256": sha256(output / system / "predictions.jsonl"),
            "per_question_sha256": sha256(per_question),
        }
    return metrics, comparison_report(results, config["bootstrap"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--archives", type=Path, help="Optional local official spider.zip and bird.zip")
    parser.add_argument("--verify-inputs", action="store_true", help="Check adapters and TRAIN/VAL only")
    parser.add_argument("--free-runtime-confirmed", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_bytes())
    adapters = verify_adapters(config, args.inputs)
    train_index = training_index()
    if args.verify_inputs:
        print(json.dumps({"verified_adapters": sorted(adapters), "final_test_accessed": False}), flush=True)
        return
    if not (args.free_runtime_confirmed and args.output and args.work):
        parser.error("Final evaluation requires a verified free runtime, output directory and temporary work directory")
    commit = verify_freeze(config)
    device = verify_generation_environment(config)
    import torch

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    output = start_run(args.output, {
        **config, "git_commit": commit, "frozen_config_sha256": sha256(CONFIG),
        "generation_script_sha256": sha256(Path(__file__).with_name("run_batched_generation.py")),
        "runner_sha256": sha256(__file__), "lock_sha256": sha256("requirements-free.lock"),
    })
    status = {"status": "running", "stage": "final_intake", "final_test_accessed": True,
              "completed_systems": [], "cuda_device": device, "cash_cost_usd": 0}
    write_json(output / "status.json", status)
    try:
        rows = final_intake(config, work, output, args.archives, train_index)
        timings, predictions = {}, {}
        for system in config["systems"]:
            status["stage"] = f"generation_{system}"
            write_json(output / "status.json", status)
            parameters = config["generation"].copy()
            if system in adapters:
                parameters["adapter"] = str(adapters[system])
            system_dir = start_run(output / system, parameters)
            seed_everything(parameters["seed"])
            began = time.monotonic()
            generate_rows(parameters, system_dir, rows)
            timings[system] = (time.monotonic() - began) / 3600
            torch.cuda.empty_cache()
            predictions[system] = read_jsonl(system_dir / "predictions.jsonl")
            status["completed_systems"].append(system)
            write_json(output / "status.json", status)

        status["stage"] = "verification"
        write_json(output / "status.json", status)
        metrics, comparisons = verify_predictions(config, rows, predictions, output, timings)
        write_json(output / "summary.json", {
            "phase": 9, "git_commit": commit, "manifest_sha256": sha256(output / "final_manifest.jsonl"),
            "metrics": metrics, "comparisons": comparisons,
        })
        status.update(status="complete", stage="results_saved")
    except BaseException as error:
        status.update(status="failed", error_type=type(error).__name__, error=str(error)[:500])
        raise
    finally:
        write_json(output / "status.json", status)


if __name__ == "__main__":
    main()
