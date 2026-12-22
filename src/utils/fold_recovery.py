"""Recover an Experiment 1 fit one original outer fold at a time."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import numpy as np
from filelock import FileLock

from src.utils.cli import _fit_point
from src.utils.config_reader import load_config
from src.utils.paths import experiment_results_dir, writable_results
from src.utils.releases import published
from src.utils.result_io import load_method, save_method
from src.utils.run_identity import verify_revision_inputs


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _validate(folds, expected, task):
    if set(folds) != set(expected):
        raise ValueError(f"Expected folds {list(expected)}, found {sorted(folds)}")
    for number, result in folds.items():
        labels = result["y_true"]
        predictions = [result["y_pred"]]
        if task == "pd":
            predictions.append(result["y_prob"])
        if (len(labels) == 0 or not np.isfinite(labels).all()
                or not np.isfinite(result["metrics"]["AUC" if task == "pd" else "R2"])
                or any(p is None or len(p) != len(labels) or not np.isfinite(p).all()
                       for p in predictions)):
            raise ValueError(f"Invalid held-out predictions or score for fold {number}")


def _check_worker_root(base):
    if published(base):
        raise ValueError("Released results are immutable. Use a separate worker output root.")


def _publish(folds, base, cell, names):
    _check_worker_root(base)
    directory = experiment_results_dir(base, "experiment1") / cell["task"] / cell["dataset"]
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix=".fold-publication-") as temp:
        files = []
        for name in names:
            scalar, arrays = save_method(folds, base=Path(temp), **{**cell, "method": name})
            # Older frozen workers call the identical fit measurement train_time.
            data = json.loads(scalar.read_bytes())
            for fold in data["folds"].values():
                if "train_time" in fold:
                    previous = fold.pop("train_time")
                    if "fit_time" in fold and fold["fit_time"] != previous:
                        raise ValueError("Conflicting fit measurements")
                    fold["fit_time"] = previous
            scalar.write_text(json.dumps(data, indent=2), encoding="utf-8")
            files.extend((arrays, scalar))
        with FileLock(directory / ".publish.lock"):
            _check_worker_root(base)
            # Compare every existing alias before publishing even one new file.
            for path in files:
                dest = directory / path.name
                if dest.exists() and _digest(dest.read_bytes()) != _digest(path.read_bytes()):
                    raise FileExistsError(f"Conflicting published result: {dest}")
            for path in files:
                dest = directory / path.name
                if not dest.exists():
                    os.replace(path, dest)  # Predictions first, then the JSON completion marker.


def recover(plan_file, slot_index, fold, base, source_commit):
    """Persist one fold and publish the normal result when every fold is present."""
    if not re.fullmatch(r"[a-f0-9]{40}", source_commit):
        raise ValueError("Supply the frozen checkout's full Git revision")
    if type(slot_index) is not int or slot_index < 0:
        raise ValueError("Slot numbers start at zero")
    plan_bytes = plan_file.read_bytes()
    slot = json.loads(plan_bytes)["slots"][slot_index]
    fits = [p for p in slot if not p.get("copy_from")]
    if len(fits) != 1:
        raise ValueError("Choose a slot containing one fit and its optional result aliases")
    point = fits[0]
    task, dataset, method = (point[k] for k in ("task", "dataset", "method"))
    names = [p["name"] for p in slot]
    if (task not in ("pd", "lgd") or len(names) != len(set(names))
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", v)
                   for v in (dataset, method, *names))
            or any((p["task"], p["dataset"], p["method"]) != (task, dataset, method)
                   or (p is not point and p.get("copy_from") != point["name"]) for p in slot)):
        raise ValueError("The frozen slot must describe a single dataset and method")
    base = writable_results(base.resolve())
    _check_worker_root(base)
    if base.name != "output":
        raise ValueError("Supply the original campaign's output directory")
    config = load_config("Experiment1")
    expected = range(1, config["split"]["cv_splits"] + 1)
    if type(fold) is not int or fold not in expected:
        raise ValueError(f"Choose an outer fold in {list(expected)}")
    marker = base / "experiment1" / "manifests" / "inputs" / task / (dataset + ".json")
    input_bytes = marker.read_bytes()
    verify_revision_inputs(base, "Experiment1", task, dataset, config, record=False)
    identity = {"plan_sha256": _digest(plan_bytes), "slot": slot_index,
                "inputs_sha256": _digest(input_bytes), "source_commit": source_commit}
    key = _digest(json.dumps(identity, sort_keys=True).encode())
    work = base / "experiment1" / "recovery" / key
    work.mkdir(parents=True, exist_ok=True)
    dest = work / f"fold-{fold}"
    fit_cell = {"task": task, "dataset": dataset, "method": method}
    cell = {"experiment": "experiment1", "task": task, "dataset": dataset, "method": point["name"]}
    with FileLock(work / f"fold-{fold}.lock"):
        if not dest.is_dir():
            results = _fit_point(config, fit_cell, point, only_fold=fold)
            _validate(results, [fold], task)
            verify_revision_inputs(base, "Experiment1", task, dataset, config, record=False)
            with TemporaryDirectory(dir=work) as temp:
                staged = Path(temp) / "fold"
                paths = save_method(results, base=staged, **cell)
                _validate(load_method(base=staged, **cell), [fold], task)
                proof = {**identity, "fold": fold, "files": {
                    p.relative_to(staged).as_posix(): _digest(p.read_bytes()) for p in paths}}
                (staged / "receipt.json").write_text(json.dumps(proof), encoding="utf-8")
                staged.rename(dest)

    def read_fold(number):
        folder = work / f"fold-{number}"
        proof = json.loads((folder / "receipt.json").read_bytes())
        if proof["fold"] != number or any(proof[k] != v for k, v in identity.items()):
            raise ValueError(f"Different source or inputs for fold {number}")
        paths = {f"experiment1/{task}/{dataset}/{point['name']}{ext}" for ext in (".json", ".npz")}
        if set(proof["files"]) != paths or any(
                _digest((folder / p).read_bytes()) != proof["files"][p] for p in paths):
            raise ValueError(f"Fold {number} failed its checksum check")
        values = load_method(base=folder, **cell)
        _validate(values, [number], task)
        return values

    read_fold(fold)
    with FileLock(work / "merge.lock"):
        complete = all((work / f"fold-{i}" / "receipt.json").is_file() for i in expected)
        if complete:
            combined = {}
            for i in expected:
                combined.update(read_fold(i))
            _publish(combined, base, cell, names)
    return {**identity, "fold": fold, "fold_receipt": str(dest / "receipt.json"),
            "complete": complete, "methods": names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    record = recover(args.plan, args.slot, args.fold, Path(os.environ["TABPFN_RESULTS_ROOT"]),
                     args.source_commit)
    temporary = os.environ.get("TMPDIR") or gettempdir()
    record.update(status="fold_published", workspace=str(Path(temporary).parent))
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.receipt.parent) as temp:
        staged = Path(temp) / "receipt.json"
        staged.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(staged, args.receipt)
    print(f"Published fold {args.fold}. All folds published: {record['complete']}", flush=True)


if __name__ == "__main__":
    main()
