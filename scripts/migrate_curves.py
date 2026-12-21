"""Convert stopped Experiments 2 and 3. Never remove source files during conversion."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.curve_store import DATABASE, _digest, database, insert_fit, verify_database


def groups(root):
    for number, protocol, task in (
        (2, "fixed_context", "pd"),
        (2, "fixed_context", "lgd"),
        (3, "fixed_prevalence", "pd"),
    ):
        folder = root / f"experiment{number}" / "results" / protocol / task
        for group in sorted(folder.glob("*/*")):
            if group.is_dir() and (group.joinpath(DATABASE).exists() or any(group.glob("*.npz"))):
                if group.resolve() != group:
                    raise ValueError(f"Redirected result folder: {group}")
                yield group


def source_rows(folder):
    for path in sorted(folder.glob("*.npz")):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid source: {path}")
        with ZipFile(path) as old:
            if sorted(old.namelist()) != ["metadata.npy", "predictions.npy"]:
                raise ValueError(f"Unexpected arrays in {path}")
            with old.open("metadata.npy") as file:
                meta = np.load(file, allow_pickle=False).item()
            raw = old.read("predictions.npy")
        point = json.loads(meta)
        labels = (point["protocol"], point["task"], point["dataset"], point["method"])
        setting = (
            f"context-{point['context_rows']}"
            if point["protocol"] == "fixed_context"
            else f"prevalence-bps-{round(10000 * point['default_prevalence'])}"
        )
        if (
            labels != folder.parts[-4:]
            or point["validation_rows"] != 0
            or path.stem != f"{setting}-fold-{point['outer_fold']}-draw-{point['draw']}"
        ):
            raise ValueError(f"Misidentified source: {path}")
        yield path.stem, meta, raw


def summary(checks):
    if not checks:
        raise ValueError("No curve fits found.")
    data = json.dumps(checks, sort_keys=True, separators=(",", ":")).encode()
    return {"count": len(checks), "sha256": hashlib.sha256(data).hexdigest()}


def convert_group(folder):
    target = folder / DATABASE
    if target.exists():
        checks = verify_database(target)
        for key, meta, raw in source_rows(folder):
            if checks.get(key) != _digest(meta, raw):
                raise ValueError(f"Conflicting source: {folder / key}")
        return summary(checks)
    # A worker or competing migration must never overwrite a database.
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".partial", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with database(tmp, write=True) as db:
            checks = {
                name: insert_fit(db, name, meta, raw) for name, meta, raw in source_rows(folder)
            }
        if not checks or checks != verify_database(tmp):
            raise ValueError(f"Migration verification failed for {folder}")
        os.link(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return summary(checks)


def inventory(root, mode, workers=1):
    root = root.resolve(strict=True)

    def visit(folder):
        if mode == "convert":
            record = convert_group(folder)
        elif mode == "verify":
            record = summary(verify_database(folder / DATABASE))
        elif mode == "source":
            record = summary({key: _digest(meta, raw) for key, meta, raw in source_rows(folder)})
        else:
            raise ValueError(mode)
        return folder.relative_to(root).as_posix(), record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        report = dict(pool.map(visit, groups(root)))
    if not report:
        raise ValueError("Expected a curve output root.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["source", "convert", "verify"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(inventory(args.root, args.mode, args.workers), indent=2, sort_keys=True))
