"""Read completed train-only curve measurements separately from the original sweeps."""

import fnmatch
import hashlib
import json
import math
import os
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from src.utils.curve_store import DATABASE, metadata_rows
from src.utils.file_hash import file_hash
from src.utils.paths import (
    analysis_results_root,
    cache_root,
    experiment_results_dir,
)

_PROTOCOLS = {
    "fixed_context": ("experiment2", "context_rows"),
    "fixed_prevalence": ("experiment3", "default_prevalence"),
}
_COLUMNS = ["dataset", "method", "setting", "score"]


def _source(root):
    if root is not None:
        return Path(root)
    return analysis_results_root()


def curve_plans(protocol, task, *, root=None):
    """Read the predeclared settings, repeat counts and test-panel sizes."""
    experiment, _ = _PROTOCOLS[protocol]
    name = "context" if protocol == "fixed_context" else "prevalence"
    folder = _source(root) / experiment / "manifests" / name / task
    plans = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(arrays["metadata"].item())
            if (meta["protocol"], meta["task"], meta["dataset"]) != (protocol, task, path.stem):
                raise ValueError(f"Misidentified row plan: {path.name}")
            if name == "context":
                settings = arrays["context_sizes"]
                repeats = arrays["draws_per_size"]
                panels = [len(arrays[f"test_{f}"]) for f in range(1, meta["folds"] + 1)]
                if len(set(panels)) != 1:
                    raise ValueError(f"Inconsistent test-panel sizes in {path.name}")
                counts = None
            else:
                settings = arrays["target_bps"] / 10000
                repeats = np.ones(len(settings), dtype=int)
                counts = arrays["default_counts"]
                panels = None
        plans[path.stem] = dict(settings=settings, repeats=repeats, panels=panels,
                                defaults=counts, folds=meta["folds"], fingerprint=file_hash(path))
    if plans:
        first = next(iter(plans.values()))
        if any(not np.array_equal(p["settings"], first["settings"]) or
               not np.array_equal(p["repeats"], first["repeats"]) or p["folds"] != first["folds"]
               for p in plans.values()):
            raise ValueError("The datasets do not share the planned grid and repeat schedule.")
    return plans


def _read_point(path, protocol, task, axis, metric):
    with np.load(path, allow_pickle=False) as archive:
        if "predictions" not in archive.files:
            raise ValueError("Missing test predictions.")
        point = json.loads(archive["metadata"].item())
    return _validate_row(path, point, protocol, task, axis, metric)


def _validate_row(path, point, protocol, task, axis, metric):
    dataset, method = path.parent.parent.name, path.parent.name
    if point["validation_rows"] != 0:
        raise ValueError("A curve receipt must have zero validation rows.")
    if (point["protocol"], point["task"], point["dataset"], point["method"]) != (protocol, task, dataset, method):
        raise ValueError("Result identity disagrees with its directory.")
    manifest = point["manifest_sha256"]
    if not isinstance(manifest, str) or not manifest.strip():
        raise ValueError("Missing row-plan fingerprint.")
    setting = point[axis]
    if protocol == "fixed_context":
        if type(setting) is not int or setting < 1:
            raise ValueError("Invalid labelled-context size.")
        name = f"context-{setting}"
    elif type(setting) not in (int, float) or not 0 < setting < 1:
        raise ValueError("Invalid default prevalence.")
    else:
        bps = round(setting * 10000)
        if setting != bps / 10000:
            raise ValueError("Prevalence must match the saved basis-point setting.")
        name = f"prevalence-bps-{bps}"
    fold, draw, folds, draws = (point[key] for key in ("outer_fold", "draw", "n_folds", "planned_draws"))
    if not all(type(v) is int for v in (fold, draw, folds, draws)) or not (1 <= fold <= folds and 1 <= draw <= draws):
        raise ValueError("Invalid fold or draw index.")
    if path.stem != f"{name}-fold-{fold}-draw-{draw}":
        raise ValueError("Result identity disagrees with its filename.")
    score = point["metrics"].get(metric)
    if type(score) not in (int, float) or not math.isfinite(score):
        score = np.nan
    return dataset, method, setting, score, fold, draw, folds, draws, manifest, point["model_signature"]


_POINT_ERRORS = (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError, AttributeError)
_CACHE_VERSION = 1
_READ_THREADS = min(16, max(1, int(os.environ.get("CREDITRISK_READ_THREADS", "16"))), (os.cpu_count() or 4) * 2)


def _cache_file(folder, protocol, task):
    """Per-source cache of parsed receipts, outside the result tree (``/.cache`` is untracked)."""
    tag = hashlib.sha256(str(Path(folder).resolve()).encode("utf-8")).hexdigest()[:16]
    return cache_root() / "curve_points" / f"{protocol}-{task}-{tag}.pkl"


def _load_cache(path):
    try:
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        return payload["entries"] if payload.get("version") == _CACHE_VERSION else {}
    except (OSError, EOFError, pickle.UnpicklingError, KeyError, AttributeError, TypeError):
        return {}


def _save_cache(path, entries):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent, prefix=".curve-") as work:
            tmp = Path(work) / path.name
            with open(tmp, "wb") as handle:
                pickle.dump({"version": _CACHE_VERSION, "entries": entries}, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
    except OSError:
        pass  # the cache is an accelerator only


def _scan(folder):
    try:
        with os.scandir(folder) as entries:
            return list(entries)
    except OSError:
        return []


def _stored_rows(store, protocol, task, axis, metric, fingerprint):
    rows = []
    for name, metadata in metadata_rows(store):
        logical = store.parent / (name + ".npz")
        row = _validate_row(logical, json.loads(metadata), protocol, task, axis, metric)
        rows.append((str(logical), row))
    return tuple(rows)


# A notebook can request the same selection for its audit, fold and summary tables.
# Keep only validated scalar observations in memory, never the predictions.
_cached_rows = lru_cache(maxsize=100)(_stored_rows)


def curve_observations(protocol, task, *, root=None, methods=None, use_cache=True):
    """Read fit metadata without decompressing the prediction arrays.

    Cache scalar observations per unchanged database for the current process.
    Older NPZ-only snapshots retain their per-file cache in the local cache folder.
    """
    experiment, axis = _PROTOCOLS[protocol]
    if task not in ("pd", "lgd") or (protocol == "fixed_prevalence" and task != "pd"):
        raise ValueError(f"Unknown track for {protocol}: {task!r}")
    folder = experiment_results_dir(_source(root), experiment) / protocol / task
    pattern = "context" if protocol == "fixed_context" else "prevalence-bps"
    selected = None if methods is None else set(methods)
    metric = "AUC" if task == "pd" else "R2"
    # os.scandir yields each file's size and mtime from the directory listing
    # itself on Windows, so the warm path costs no extra system calls per file.
    file_pattern = f"{pattern}-*-fold-*-draw-*.npz"
    listed, stored = [], []
    for level1 in _scan(folder):
        if not level1.is_dir():
            continue
        for level2 in _scan(level1.path):
            if not level2.is_dir() or (selected is not None and level2.name not in selected):
                continue
            store = Path(level2.path) / DATABASE
            if store.exists():
                stat = store.stat()
                key = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                read_rows = _cached_rows if use_cache else _stored_rows
                stored.extend(read_rows(store, protocol, task, axis, metric, key))
                if any(store.parent.glob("*.npz")):
                    raise ValueError(f"Mixed curve storage in {store.parent}. Finish migration before analysis.")
                continue
            for entry in _scan(level2.path):
                if fnmatch.fnmatchcase(entry.name, file_pattern) and entry.is_file():
                    try:
                        stat = entry.stat()
                        key = (f"{level1.name}/{level2.name}/{entry.name}", stat.st_size, stat.st_mtime_ns)
                    except OSError:
                        key = None
                    listed.append((Path(entry.path), key))
    listed.sort(key=lambda item: str(item[0]))
    paths = [path for path, _ in listed]
    keys = [key for _, key in listed]

    cache_path = _cache_file(folder, protocol, task) if use_cache and listed else None
    cache = _load_cache(cache_path) if cache_path else {}
    # A failed read can be temporary (a file lock, for example), so it is retried
    # on the next call and never saved.
    missing = [(path, key) for path, key in listed if key is None or cache.get(key) is None]

    def _parse(item):
        path, _ = item
        try:
            return _read_point(path, protocol, task, axis, metric)
        except _POINT_ERRORS:
            return None

    if missing:
        with ThreadPoolExecutor(max_workers=_READ_THREADS) as pool:
            parsed = list(pool.map(_parse, missing))
        for (path, key), row in zip(missing, parsed, strict=False):
            if key is not None:
                cache[key] = row
            else:
                cache[("__unstattable__", path.as_posix())] = row
        if cache_path:
            _save_cache(cache_path, {key: row for key, row in cache.items() if row is not None})

    rows, unreadable = stored, []
    for path, key in zip(paths, keys, strict=False):
        row = cache.get(key if key is not None else ("__unstattable__", path.as_posix()))
        if row is None:
            unreadable.append(path)
        else:
            rows.append((str(path), row))
    columns = [*_COLUMNS, "fold", "draw", "folds", "draws", "manifest", "model_signature"]
    rows.sort(key=lambda item: item[0])
    return pd.DataFrame([row for _, row in rows], columns=columns), unreadable


def curve_fold_scores(protocol, task, *, root=None, plans=None, methods=None):
    """Keep complete method/setting means from a single row plan per dataset."""
    plans = curve_plans(protocol, task, root=root) if plans is None else plans
    points, unreadable = curve_observations(protocol, task, root=root, methods=methods)
    if unreadable:
        warnings.warn(f"Skipped {len(unreadable)} unreadable or misidentified point files.", stacklevel=2)
    if points.empty:
        return pd.DataFrame(columns=[*_COLUMNS, "fold", "draws"])
    if points.groupby("method").model_signature.nunique().gt(1).any():
        raise ValueError("Method settings or software differ across curve points. Select a single campaign.")
    mixed = points.groupby("dataset").manifest.transform("nunique").gt(1)
    if mixed.any():
        warnings.warn("Omitted datasets with conflicting revision row plans.", stacklevel=2)

    complete = []
    for key, group in points.loc[~mixed].groupby(["dataset", "method", "setting"]):
        dataset, _, setting = key
        plan = plans.get(dataset)
        if plan is None or group.manifest.iloc[0] != plan["fingerprint"]:
            raise ValueError(f"Missing or different row plan for {dataset}")
        index = np.flatnonzero(plan["settings"] == setting)
        if (len(index) != 1 or not group.folds.eq(plan["folds"]).all()
                or not group.draws.eq(plan["repeats"][index[0]]).all()):
            raise ValueError(f"Receipt schedule disagrees with the row plan for {dataset}")
        if (len(group) != group.folds.iloc[0] * group.draws.iloc[0]
                or group.duplicated(["fold", "draw"]).any() or group.score.isna().any()):
            continue
        for fold, score in group.groupby("fold").score.mean().items():
            complete.append((*key, score, fold, int(plan["repeats"][index[0]])))
    return pd.DataFrame(complete, columns=[*_COLUMNS, "fold", "draws"])


def load_revision_scores(protocol, task, *, root=None, plans=None, methods=None):
    """Average equally across outer folds after averaging the draws within each fold."""
    folds = curve_fold_scores(protocol, task, root=root, plans=plans, methods=methods)
    return folds.groupby(["dataset", "method", "setting"], as_index=False).score.mean()


def selected_curve_protocol(base, experiment):
    exp = experiment.lower()
    if exp not in ("experiment2", "experiment3"):
        return None
    protocol, name = ("fixed_context", "context") if exp == "experiment2" else ("fixed_prevalence", "prevalence")
    if (base / exp / "manifests" / name).is_dir() and (
        experiment_results_dir(base, exp) / protocol
    ).is_dir():
        return protocol
    return None
