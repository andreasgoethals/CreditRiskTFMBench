"""Merge legacy Experiment 2/3 JSON shards. This does not touch SQLite curve stores.

What the shards are
-------------------
Experiment 2/3 parallelise a single ``(dataset, method)`` cell's sweep points
across MANY SLURM array tasks (so e.g. HackerEarth's class-imbalance sweep is
not run serially). Each task writes its OWN
``<method>__shard_<jobid>_<task>.json`` -- it is the sole writer of that file,
so no locks are needed. The summariser and the resubmit gap-scan read the
**union** across a cell's shards, so the results are already complete and
correct. The only downside is cosmetic: the shards accumulate as many small
files (one per task per resubmission).

This tool consolidates them: for every cell it unions all shard points into the
canonical ``<method>.json`` and deletes only verified shards. Conflicting
observations require review. Stop writers before consolidating.

    python -m src.utils.consolidate_shards --dry-run
    python -m src.utils.consolidate_shards
    python -m src.utils.consolidate_shards --experiment experiment3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.paths import results_root as _default_results_root  # noqa: E402


def _read_packed(path: Path) -> dict:
    """Do not replace or retire a file whose contents could not be merged."""
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read packed results: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("points"), dict):
        raise ValueError(f"Expected packed results: {path}")
    return payload


def _compatible_point(name, first, second):
    """Only prefer a larger fold set when it contains the other observations exactly."""
    if first == second:
        return first
    small, large = sorted((first, second), key=lambda p: len(p.get("folds") or {}))
    folds = small.get("folds") or {}
    other = large.get("folds") or {}
    if (
        folds
        and folds.keys() < other.keys()
        and all(value == other[key] for key, value in folds.items())
        and all(
            key in {"folds", "n_folds", "aggregates"} or (key in large and value == large[key])
            for key, value in small.items()
        )
    ):
        return large
    raise ValueError(f"Conflicting results for {name}. Preserve both sources for review.")


def consolidate_shards(
    results_root: Path | str | None = None,
    experiments: Sequence[str] | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Merge ``<method>__shard_*.json`` into ``<method>.json`` per cell, deleting
    the shards. Returns ``{cells, shards_merged, shards_deleted}``."""
    from src.utils.paths import writable_results
    root = writable_results(Path(results_root or _default_results_root()))
    exps = {e.strip().lower() for e in experiments} if experiments is not None else None
    if exps is not None and (not exps or "" in exps):
        raise ValueError("An experiment filter must contain a name")
    report = {"cells": 0, "shards_merged": 0, "shards_deleted": 0}
    if not root.exists():
        return report

    cells: dict[tuple, list[Path]] = {}
    for sp in root.rglob("*__shard_*.json"):
        parts = sp.relative_to(root).parts
        if len(parts) == 5 and parts[1] == "results":
            parts = (parts[0], *parts[2:])
        if len(parts) != 4 or parts[1] not in ("pd", "lgd"):
            continue
        if parts[0].lower() not in ("experiment2", "experiment3"):
            continue
        if exps and parts[0].lower() not in exps:
            continue
        base = parts[3][:-5].split("__shard_")[0]
        cells.setdefault((sp.parent, base, parts[0], parts[1], parts[2]), []).append(sp)

    for (cell_dir, base, exp, task, dataset), shards in sorted(cells.items(), key=lambda kv: str(kv[0])):
        canon = cell_dir / f"{base}.json"
        writable_results(canon)
        originals = {p: hashlib.sha256(p.read_bytes()).digest() for p in shards}
        expected = hashlib.sha256(canon.read_bytes()).digest() if canon.exists() else None
        if canon.exists():
            merged = _read_packed(canon)
        else:
            merged = {"experiment": exp.lower(), "task": task, "dataset": dataset,
                      "method": base, "packed": True, "points": {}}
        for sp in sorted(shards):
            payload = _read_packed(sp)
            for key, value in payload.items():
                if key in {"points", "n_points"}:
                    continue
                if key in merged and merged[key] != value:
                    raise ValueError(f"Conflicting metadata for {key} in {sp}")
                merged[key] = value
            for name, entry in payload["points"].items():
                if not isinstance(entry, dict):
                    raise ValueError(f"Invalid point in {sp}")
                kept = merged["points"].get(name)
                merged["points"][name] = (
                    entry if kept is None else _compatible_point(name, kept, entry)
                )
            report["shards_merged"] += 1
        merged["n_points"] = len(merged["points"])
        report["cells"] += 1
        if dry_run:
            continue
        tmp = cell_dir / f".{base}.json.{uuid4().hex}.tmp"
        content = json.dumps(merged, indent=2).encode("utf-8")
        with tmp.open("xb") as handle:
            handle.write(content)
        current = hashlib.sha256(canon.read_bytes()).digest() if canon.exists() else None
        if current != expected:
            raise ValueError(f"Canonical result changed during consolidation: {canon}")
        os.replace(tmp, canon)
        if canon.read_bytes() != content:
            raise ValueError(f"Published result changed: {canon}")
        for sp in shards:
            if hashlib.sha256(sp.read_bytes()).digest() != originals[sp]:
                raise ValueError(f"Shard changed during consolidation: {sp}")
        for sp in shards:
            sp.unlink()
            report["shards_deleted"] += 1
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", nargs="+", action="extend", help="limit to these experiments (default: all)")
    ap.add_argument("--results-root", type=Path, default=None,
                    help="results root (default: auto-resolved; project storage on the VSC)")
    ap.add_argument("--dry-run", action="store_true", help="report only, change nothing")
    args = ap.parse_args(argv)
    root = Path(args.results_root or _default_results_root())
    print(f"Results root : {root}")
    print(f"Mode         : {'DRY RUN' if args.dry_run else 'APPLY'}")
    rep = consolidate_shards(results_root=root, experiments=args.experiment, dry_run=args.dry_run)
    verb = "would merge" if args.dry_run else "merged"
    print(f"\n{verb} {rep['shards_merged']} shard file(s) into {rep['cells']} cell file(s); "
          f"{'would delete' if args.dry_run else 'deleted'} "
          f"{rep['shards_merged'] if args.dry_run else rep['shards_deleted']} shard(s).")
    if rep["cells"] == 0:
        print("   (no shard files found)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
