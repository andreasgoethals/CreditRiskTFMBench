"""Private Experiment 1 releases. Each manifest selects one immutable pair per cell."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from zipfile import BadZipFile

from src.utils.file_hash import file_hash
from src.utils.release_store import Member, array_input, check_partition, partition

PAPER_RELEASE = "v1"
_VERSION = re.compile(r"v[1-9][0-9]*(?:\.[0-9]+)*")


@dataclass(frozen=True)
class Result:
    metrics: Path | Member
    predictions: Path | Member
    metrics_sha256: str
    predictions_sha256: str
    timed: bool


def _version_key(version: str) -> tuple[int, ...]:
    if not _VERSION.fullmatch(version):
        raise ValueError(f"Invalid release name: {version}")
    return tuple(map(int, version[1:].split(".")))


def _resolve_version(base: Path, version: str) -> str:
    folder = Path(base) / "experiment1" / "releases"
    if version == "latest":
        version = max((p.stem for p in folder.glob("v*.json") if _VERSION.fullmatch(p.stem)),
                      key=_version_key, default=PAPER_RELEASE)
    _version_key(version)
    return version


def release(base: Path, version: str = PAPER_RELEASE):
    """Select a complete snapshot. A newer evaluation never silently replaces a paper result."""
    version = _resolve_version(base, version)
    # A cluster allocation may expose its output root through a project alias.
    # Resolve only the base. Links within the sealed store remain disallowed.
    root = Path(base).resolve() / "experiment1"
    manifest = root / "releases" / f"{version}.json"
    # Offline conversion replaces the results directory and keeps the selector intact.
    store = root / "results"
    return _read(manifest, manifest.stat().st_mtime_ns, store.stat().st_ino if store.is_dir() else None)


@lru_cache(maxsize=8)
def _read(manifest: Path, modified_ns: int, store_id: int | None):
    return _index(manifest, json.loads(manifest.read_bytes()))


def _index(manifest: Path, data: dict, *, compact: bool | None = None):
    version = manifest.stem
    if data["version"] != version or data["folds"] != 5 or not data["records"]:
        raise ValueError(f"Invalid release: {manifest}")
    root = manifest.parent.parent / "results"
    index, seen = {}, set()
    aliases, identities = {}, {}
    for row in data["records"]:
        key = row["task"], row["dataset"], row["method"]
        relative = PurePosixPath(row["path"])
        if (len(relative.parts) != 4 or relative.parts[0] != key[0] or key[0] not in ("pd", "lgd")
                or relative.as_posix() != row["path"]
                or any(part.endswith(".") or PureWindowsPath(part).is_reserved() for part in relative.parts)
                or not all(re.fullmatch(r"[a-z0-9][a-z0-9._-]*", part) for part in relative.parts)
                or _version_key(relative.name) > _version_key(version)
                or type(row["native_fit_predict_timing"]) is not bool
                or key in index or relative in seen):
            raise ValueError(f"Invalid or duplicate release entry: {key}, {relative}")
        seen.add(relative)
        # Public slugs can differ from private IDs. Each mapping must be
        # reversible across the panel, including inherited result pairs.
        for scope, name, alias in (
            (key[0], key[1], relative.parts[1]),
            ("method", key[2], relative.parts[2]),
        ):
            if (aliases.setdefault((scope, name), alias) != alias
                    or identities.setdefault((scope, alias), name) != name):
                raise ValueError(f"Inconsistent public alias in {manifest}: {relative}")
        folder = root / relative
        metrics, predictions = folder / "metrics.json", folder / "predictions.npz"
        use_partition = partition(metrics).exists() if compact is None else compact
        if use_partition:
            metrics = Member(metrics, row["metrics_sha256"])
            predictions = Member(predictions, row["predictions_sha256"])
        index[key] = Result(metrics, predictions, row["metrics_sha256"],
                            row["predictions_sha256"], row["native_fit_predict_timing"])
    return MappingProxyType(index)


def published(base: Path, experiment: str = "experiment1") -> bool:
    if experiment.lower() != "experiment1":
        return False
    root = Path(base) / "experiment1"
    return ((root / "releases").is_dir()
            or any((root / "results").glob("*/*/v*.sqlite3"))
            or any((root / "results").glob("*/*/*/v*/metrics.json")))


def result_paths(base: Path, experiment: str, task: str, dataset: str, method: str):
    """Read published results by ID, keeping in-progress worker filenames separate."""
    from src.utils.paths import experiment_results_dir

    if published(base, experiment):
        key = task.lower(), dataset, method.removesuffix("__HPO")
        try:
            result = release(base)[key]
        except KeyError as exc:
            raise FileNotFoundError(f"{key} is absent from {PAPER_RELEASE}") from exc
        return result.metrics, result.predictions
    directory = experiment_results_dir(base, experiment) / task.lower() / dataset
    return directory / f"{method}.json", directory / f"{method}.npz"


def verify_release(base: Path, version: str = PAPER_RELEASE) -> int:
    """Check both files in every pair, including held-out predictions."""
    version = _resolve_version(base, version)
    return _verify(release(base, version), version=version)


def _check_predictions(path, key, test_sets):
    """Apply the same held-out panel checks to builds, transfers and local verification."""
    import numpy as np

    task, dataset, _ = key
    try:
        with np.load(array_input(path), allow_pickle=False) as arrays:
            for i in range(1, 6):
                prefix = f"fold_{i}_"
                y = arrays[prefix + "y_true"].ravel()
                reference = test_sets.setdefault((task, dataset, i), y)
                if not len(y) or not np.isfinite(y).all() or not np.array_equal(reference, y):
                    raise ValueError(f"Inconsistent test targets: {path}, fold {i}")
                for field in (("y_pred", "y_prob") if task == "pd" else ("y_pred",)):
                    values = arrays[prefix + field]
                    if not values.size or len(values) != len(y) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {field}: {path}, fold {i}")
    except (BadZipFile, EOFError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid prediction archive: {path}") from exc


def _verify(index, *, version=None):
    test_sets = {}
    groups = {}
    for key, result in index.items():
        if isinstance(result.metrics, Member) and result.metrics.parent.name == version:
            groups.setdefault(result.metrics.database, set()).add(result.metrics.key)
        for path, digest in ((result.metrics, result.metrics_sha256),
                             (result.predictions, result.predictions_sha256)):
            # Members validate the original SHA-256 on every read. Avoid opening
            # each partition twice for the same payload.
            if (path.digest if isinstance(path, Member) else file_hash(path)) != digest:
                raise ValueError(f"Checksum mismatch: {path}")
        payload = json.loads(result.metrics.read_bytes())
        identity = payload["task"], payload["dataset"], payload["method"].removesuffix("__HPO")
        if identity != key or set(payload["folds"]) != set("12345"):
            raise ValueError(f"Wrong identity or fold coverage: {result.metrics}")
        for fold in payload["folds"].values():
            bias = fold.get("metrics", {}).get("CalibrationBias")
            if type(bias) not in (int, float) or not math.isfinite(bias):
                raise ValueError(f"Missing or invalid bias: {result.metrics}")
            times = (fold.get("fit_time"), fold.get("predict_time"))
            if any((value is not None) != result.timed for value in times):
                raise ValueError(f"Inconsistent timing coverage: {result.metrics}")
            if result.timed and any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in times):
                raise ValueError(f"Invalid timing: {result.metrics}")
        _check_predictions(result.predictions, key, test_sets)
    for db, keys in groups.items():
        check_partition(db, keys)
    return len(index)


def build_release(base: Path, plan_path: Path, *, compact: bool | None = None):
    """Import reviewed worker pairs and carry forward explicitly selected prior results.

    New stores use SQLite. Existing stores keep their layout unless explicitly
    overridden. The plan lists the complete roster. Existing cells keep their
    original path. New cells also name a source JSON relative to the plan file.
    """
    import contextlib

    from filelock import FileLock

    plan = json.loads(plan_path.read_bytes())
    version = plan["version"]
    _version_key(version)
    base = Path(base).resolve()
    root = base / "experiment1"
    folder = root / "releases"
    # Keep a stable lock outside the directory whose presence seals the worker tree.
    # Unlinking the lock after a rejected plan can strand a second builder on an old inode.
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".build.lock")):
        if compact is None:
            results = root / "results"
            compact = any(results.glob("*/*/v*.sqlite3")) or not any(
                results.glob("*/*/*/v*/metrics.json")
            )
        created = not folder.exists()
        folder.mkdir(exist_ok=True)
        try:
            return _build_release(base, plan_path, plan, version, folder, compact=compact)
        finally:
            if created:
                # Only an empty directory from a failed first publication may disappear.
                with contextlib.suppress(OSError):
                    folder.rmdir()


def _build_release(base: Path, plan_path: Path, plan: dict, version: str, folder: Path, *, compact=False):
    """Validate, stage and seal one release inside the existing ``folder``."""
    import os
    import shutil
    import tempfile

    root = folder.parent
    target = folder / f"{version}.json"
    with tempfile.TemporaryDirectory(dir=root) as work:
        if target.exists():
            raise FileExistsError(target)
        staging = Path(work)
        staged = staging / target.name
        # Validate all destination paths and uniqueness before copying anything.
        for row in plan["records"]:
            row.setdefault("metrics_sha256", "")
            row.setdefault("predictions_sha256", "")
            row.setdefault("native_fit_predict_timing", False)
        _index(staged, plan)
        pending_pairs = []
        workers = {}
        previous = {}
        for row in plan["records"]:
            relative = Path(row["path"])
            destination = root / "results" / relative
            source = row.pop("source", None)
            if source is not None:
                if relative.name != version:
                    raise ValueError(f"New evaluations must use {version}: {relative}")
                metrics = (plan_path.parent / source).resolve(strict=True)
                if metrics.suffix != ".json":
                    raise ValueError(f"Expected a worker JSON: {metrics}")
                predictions = metrics.with_suffix(".npz")
                payload = json.loads(metrics.read_bytes())
                row["native_fit_predict_timing"] = all(
                    f.get("fit_time") is not None for f in payload["folds"].values())
                if compact:
                    row["metrics_sha256"] = file_hash(metrics)
                    row["predictions_sha256"] = file_hash(predictions)
                    workers[row["task"], row["dataset"], row["method"]] = Result(
                        metrics, predictions, row["metrics_sha256"], row["predictions_sha256"],
                        row["native_fit_predict_timing"])
                    continue
                if partition(destination / "metrics.json").exists():
                    raise ValueError(f"Existing compact release: {relative}")
                incoming = staging / "incoming" / relative
                incoming.mkdir(parents=True)
                for name, path in (("metrics", metrics), ("predictions", predictions)):
                    digest = file_hash(path)
                    out = incoming / (name + path.suffix)
                    shutil.copyfile(path, out)
                    if file_hash(out) != digest:
                        raise ValueError(f"Conflicting result: {out}")
                    row[name + "_sha256"] = digest
                if destination.exists():
                    if any(file_hash(destination / f.name) != file_hash(f) for f in incoming.iterdir()):
                        raise ValueError(f"Conflicting result: {destination}")
                else:
                    pending_pairs.append((incoming, destination))
            else:
                if relative.name == version:
                    raise ValueError(f"A new result needs a source: {relative}")
                if relative.name not in previous:
                    previous[relative.name] = release(base, relative.name)
                inherited = previous[relative.name][row["task"], row["dataset"], row["method"]]
                if inherited.metrics.parent != destination:
                    raise ValueError(f"Invalid carry-forward: {relative}")
                row.update(metrics_sha256=inherited.metrics_sha256,
                           predictions_sha256=inherited.predictions_sha256,
                           native_fit_predict_timing=inherited.timed)
        # A partial import is never selectable. Exact copies can be reused after interruption.
        staged.write_bytes((json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())
        selected = _index(staged, plan)
        working = dict(selected)
        for key, entry in selected.items():
            src = staging / "incoming" / entry.metrics.parent.relative_to(root / "results")
            if src.is_dir():
                working[key] = Result(src / "metrics.json", src / "predictions.npz",
                                      entry.metrics_sha256, entry.predictions_sha256, entry.timed)
        working.update(workers)
        _verify(working)
        if workers:
            from src.utils.release_store import write_partitions

            fresh = [(row, workers[row["task"], row["dataset"], row["method"]])
                     for row in plan["records"] if row["path"].endswith("/" + version)]
            write_partitions(root / "results", fresh)
            _verify(_index(staged, plan), version=version)
        for incoming, destination in pending_pairs:
            destination.parent.mkdir(parents=True, exist_ok=True)
            incoming.rename(destination)
        # A concurrent downloader does not take the builder's lock. Never
        # replace a manifest that appeared after the initial existence check.
        os.link(staged, target)
    return target


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify a private CreditArena release.")
    parser.add_argument("base", type=Path, help="Output directory containing experiment1/")
    parser.add_argument("--version", default=PAPER_RELEASE)
    parser.add_argument("--partitions", action="store_true", help="Use SQLite for new entries even in a legacy loose store")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--build", type=Path, help="Reviewed private plan for a new release")
    action.add_argument("--compact", type=Path, help="Copy into a separate private output tree, one database per dataset and origin version")
    action.add_argument("--restore", type=Path, help="Restore the original files into a separate private output tree")
    args = parser.parse_args()
    if args.partitions and not args.build:
        parser.error("--partitions requires --build")
    if args.build:
        print(f"Created {build_release(args.base, args.build, compact=args.partitions or None)}")
    elif args.compact or args.restore:
        from src.utils.release_store import copy_release

        destination = args.compact or args.restore
        copy_release(args.base, destination, args.version, unpack=bool(args.restore))
        print(f"Verified {verify_release(destination, args.version)} pairs in {args.version}.")
    else:
        print(f"Verified {verify_release(args.base, args.version)} pairs in {args.version}.")
