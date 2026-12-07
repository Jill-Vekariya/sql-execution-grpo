"""Restore only project VAL SQLite snapshots from official TRAIN sources."""
import argparse
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from fetch_train import RangeReader, SOURCES
from sqlrl.common import sha256
from sqlrl.data.guard import load_records

def extract(archive, required, hashes, *, member_matches=None):
    selected = {}
    for member in archive.infolist():
        db = Path(member.filename).stem
        if (member.filename.endswith(".sqlite") and db in required
                and "__MACOSX" not in member.filename
                and (member_matches is None or member_matches(member, db))):
            if db in selected:
                raise ValueError(f"Ambiguous TRAIN database: {db}")
            selected[db] = member
    if set(selected) != set(required):
        raise ValueError("Required TRAIN database members missing")
    for db, member in selected.items():
        target = required[db]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or sha256(target) != hashes[db]:
            temp = target.with_suffix(".part")
            with archive.open(member) as source, temp.open("wb") as dest:
                shutil.copyfileobj(source, dest, length=8*1024**2)
            if sha256(temp) != hashes[db]:
                raise ValueError(f"Frozen database hash mismatch: {db}")
            temp.replace(target)
        print(f"{db}: SHA-256 verified", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-only", action="store_true", help="Check existing snapshots without downloading")
    args = parser.parse_args()
    config = json.loads(Path("configs/free_batch8_v2/sft_t4_resume.json").read_bytes())
    if sha256(config["val_data"]) != config["frozen_data_sha256"]["val_data"]:
        raise ValueError("VAL input bytes changed")
    rows = load_records(config["val_data"], expected_split="val")
    if len(rows) != 2304:
        raise ValueError("Expected 2304 frozen VAL questions")
    audit = json.loads(Path("results/data_audit.json").read_bytes())
    verified = {}
    for dataset, count in (("spider", 21), ("bird", 10)):
        paths = {r["db_id"]: Path(r["db_path"]) for r in rows if r["dataset"] == dataset}
        if len(paths) != count or any(p != Path("data/databases")/dataset/db/(db+".sqlite") for db,p in paths.items()):
            raise ValueError("Unexpected VAL database paths")
        hashes = {db: audit["sources"][dataset]["database_sha256"][db] for db in paths}
        needed = {db:p for db,p in paths.items() if not p.is_file() or sha256(p) != hashes[db]}
        if needed:
            if args.local_only:
                raise ValueError(f"Missing or changed local {dataset} snapshots: {sorted(needed)}")
            if dataset == "spider":
                with zipfile.ZipFile(RangeReader(SOURCES[dataset])) as archive:
                    extract(archive, needed, hashes)
            else:
                with tempfile.TemporaryDirectory(prefix="bird-train-") as tmp:
                    outer = Path(tmp)/"official_train.zip"
                    with urllib.request.urlopen(SOURCES[dataset], timeout=180) as src, outer.open("wb") as dest:
                        shutil.copyfileobj(src, dest, length=16*1024**2)
                    with zipfile.ZipFile(outer) as archive:
                        members = [m for m in archive.infolist() if Path(m.filename).name == "train_databases.zip"]
                        if len(members) != 1:
                            raise ValueError("Expected exactly one official TRAIN database archive")
                        inner = Path(tmp)/"train_databases.zip"
                        with archive.open(members[0]) as src, inner.open("wb") as dest:
                            shutil.copyfileobj(src, dest, length=16*1024**2)
                    with zipfile.ZipFile(inner) as archive:
                        extract(archive, needed, hashes)
        if any(not p.is_file() or sha256(p) != hashes[db] for db,p in paths.items()):
            raise ValueError("VAL database verification failed")
        verified[dataset] = hashes
    print(json.dumps({"questions":2304,"databases":31,"verified":verified,"final_test_accessed":False}), flush=True)

if __name__ == "__main__":
    main()
