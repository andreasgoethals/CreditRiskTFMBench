"""Public CreditArena release. Only approved names and scalar fold measures cross this boundary."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.utils.arena_snapshot import (
    ALIAS,
    HUB,
    PARTITION,
    PUBLIC_ASSETS,
    VERSION,
    dataset_tag,
    public_snapshot,
    same_contents,
)
from src.utils.releases import release, verify_release

ROOT = Path(__file__).resolve().parents[2] / "creditarena"
ASSETS = (
    "index.html",
    "style.css",
    "app.js",
    "analysis.js",
    "releases.js",
    "stats.js",
    "frontier.js",
    "datasets-v1.json",
    "brand.svg",
    "cover.svg",
)
SCORES = {
    "pd": (
        "AUC",
        "Accuracy",
        "Balanced_Accuracy",
        "F1",
        "Precision",
        "Recall",
        "MCC",
        "LogLoss",
        "Brier",
        "ECE",
        "Gini",
        "KS",
        "AP",
        "AP_minus_baseline",
        "AP_adjusted",
        "H_Measure",
        "Expected_Loss_Normalized",
        "Optimal_Profit",
        "CalibrationBias",
    ),
    "lgd": (
        "R2",
        "RMSE",
        "MAE",
        "MedAE",
        "MSE",
        "MaxError",
        "Explained_Variance",
        "MAPE",
        "Pearson_Corr",
        "Spearman_Corr",
        "CalibrationBias",
    ),
}
TIMES = ("fit_time", "predict_time", "hpo_time", "total_time")
# Raw counts, per-row latency, thresholds and target means are deliberately excluded.


def scalar(value):
    if value is None:
        return None
    if type(value) not in (float, int):
        raise ValueError("A public measurement must be numeric")
    return value if math.isfinite(value) else None


def measures(task, fold, timed):
    scores = [scalar(fold["metrics"].get(key)) for key in SCORES[task]]
    if scores[0] is None or scores[-1] is None:
        raise ValueError("Missing primary score or signed bias")
    if not timed:
        return scores + [None] * len(TIMES)
    from src.utils.result_summary import _native_timing

    times = _native_timing(fold)
    fit, predict, search = (times[name] for name in TIMES[:3])
    if fit is None or predict is None or type(fold.get("used_hpo")) is not bool:
        raise ValueError("Missing native timing metadata")
    if not fold["used_hpo"]:
        search = 0.0
    return scores + [fit, predict, search, fit + predict + search if search is not None else None]


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode()


def reviewed_catalog(version="v1"):
    """Only registered, display-safe aliases and labels may cross the release boundary."""
    # Keep the original catalog usable even after a later release changes the roster.
    path = ROOT / f"catalog-{dataset_tag(version)}.json"
    if version == "v1" or not path.is_file():
        path = ROOT / "catalog.json"
    catalog = json.loads(path.read_bytes())
    if set(catalog) != {"datasets", "methods"} or set(catalog["datasets"]) != set(SCORES):
        raise ValueError("Unexpected catalog fields")
    for task in SCORES:
        for key, name in catalog["datasets"][task].items():
            if not ALIAS.fullmatch(key) or not valid_label(name):
                raise ValueError("Invalid public dataset label")
    for key, item in catalog["methods"].items():
        if (
            not ALIAS.fullmatch(key)
            or set(item) != {"name", "family"}
            or item["family"] not in {"TFM", "Classical ML", "Deep tabular", "Gradient boosting"}
            or not valid_label(item["name"])
        ):
            raise ValueError("Invalid public method label")
    return catalog


def valid_label(value):
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .()+_-]*", value) is not None
    )


def check_panel(coverage, version):
    for task in SCORES:
        groups = [set(methods) for (t, _), methods in coverage.items() if t == task]
        if not groups or any(methods != groups[0] for methods in groups):
            raise ValueError(f"Incomplete {task} panel")
        if (
            version == "v1"
            and (len(groups), len(groups[0])) != {"pd": (14, 46), "lgd": (7, 40)}[task]
        ):
            raise ValueError("Incomplete v1 release")


def fold_schema(task):
    """The two Hub configurations share identifiers, fold numbers and timing fields."""
    return pa.schema(
        [
            ("task", pa.string()),
            ("dataset", pa.string()),
            ("method", pa.string()),
            ("fold", pa.int64()),
            *((key, pa.float64()) for key in (*SCORES[task], *TIMES)),
        ]
    )


def _partition(task, dataset, methods):
    """Write a deterministic, typed table without a pandas index or private metadata."""
    schema = fold_schema(task)
    rows = [
        dict(zip(schema.names, (task, dataset, method, fold, *fields), strict=True))
        for method in sorted(methods)
        for fold, fields in enumerate(methods[method], 1)
    ]
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), buf, compression="zstd")
    return buf.getvalue()


def export(base, version):
    """Build the exact upload in memory. Never traverse a user-supplied upload folder."""
    verify_release(base, version)
    catalog = reviewed_catalog(version)
    groups = defaultdict(dict)
    for (task, _, _), result in release(base, version).items():
        dataset, method = result.metrics.parts[-4:-2]
        if dataset not in catalog["datasets"][task] or method not in catalog["methods"]:
            raise ValueError("Review and register the public dataset and method aliases")
        payload = result.metrics.read_bytes()
        if hashlib.sha256(payload).hexdigest() != result.metrics_sha256:
            raise ValueError("Metrics changed during release")
        folds = json.loads(payload)["folds"]
        methods = groups[task, dataset]
        if method in methods:
            raise ValueError("Duplicate public cell")
        methods[method] = [measures(task, folds[str(i)], result.timed) for i in range(1, 6)]
    check_panel(groups, version)
    files = {
        f"{task}/{dataset}.parquet": _partition(task, dataset, methods)
        for (task, dataset), methods in sorted(groups.items())
    }
    files["catalog.json"] = encode(catalog)
    files["README.md"] = (ROOT / "dataset.md").read_bytes()
    files["cover.svg"] = (ROOT / "cover.svg").read_bytes()
    return files


def _validate_measures(fields, path):
    if (
        fields[0] is None
        or fields[-5] is None
        or any(x is not None and not math.isfinite(x) for x in fields)
    ):
        raise ValueError(f"Missing primary score, bias or nonfinite value in {path}")
    fit, predict, search, total = fields[-4:]
    if any(x is not None and x < 0 for x in fields[-4:]):
        raise ValueError(f"Negative timing in {path}")
    if (fit is None) != (predict is None) or (fit is None and search is not None):
        raise ValueError(f"Incomplete timing in {path}")
    if fit is None or search is None:
        if total is not None:
            raise ValueError(f"Unmeasured total time in {path}")
    elif total is None or not math.isclose(fit + predict + search, total):
        raise ValueError(f"Inconsistent total time in {path}")


def _read_partition(path, content, task, dataset, catalog):
    """Group by explicit method and fold keys, independent of physical row order."""
    schema = fold_schema(task)
    try:
        table = pq.read_table(pa.BufferReader(content), use_threads=False)
    except (pa.ArrowInvalid, OSError) as exc:
        raise ValueError(f"Invalid Parquet file: {path}") from exc
    if not table.schema.equals(schema, check_metadata=True):
        raise ValueError(f"Unrecognized schema in {path}")
    methods = {}
    keys = schema.names[4:]
    for row in table.to_pylist():
        method, fold = row["method"], row["fold"]
        if (
            row["task"] != task
            or row["dataset"] != dataset
            or method not in catalog["methods"]
            or fold not in range(1, 6)
        ):
            raise ValueError(f"Invalid record in {path}")
        values = methods.setdefault(method, [None] * 5)
        if values[fold - 1] is not None:
            raise ValueError(f"Duplicate fold in {path}")
        fields = [row[key] for key in keys]
        _validate_measures(fields, path)
        values[fold - 1] = fields
    if not methods or any(None in values for values in methods.values()):
        raise ValueError(f"Expected five folds per method in {path}")
    return methods


def _mask_partial_times(part):
    """Keep fold measurements in Parquet, but compare costs only on the full task."""
    for method in part["methods"]:
        rows = [row for dataset in part["folds"].values() for row in dataset[method]]
        if any(None in row[-len(TIMES):] for row in rows):
            for row in rows:
                row[-len(TIMES):] = [None] * len(TIMES)


def bundle(files, version):
    """Build both browser payloads from the public Parquet files alone."""
    catalog = reviewed_catalog(version)
    if files["catalog.json"] != encode(catalog):
        raise ValueError("Dataset catalog differs from the reviewed public catalog")
    data = {
        task: {"keys": [*keys, *TIMES], "methods": {}, "datasets": {}, "folds": {}}
        for task, keys in SCORES.items()
    }
    coverage = {}
    for path in sorted(files.keys() - PUBLIC_ASSETS):
        match = PARTITION.fullmatch(path)
        if not match:
            raise ValueError(f"Unexpected Dataset file: {path}")
        task, dataset = match.groups()
        if dataset not in catalog["datasets"][task]:
            raise ValueError("Unregistered public dataset")
        methods = _read_partition(path, files[path], task, dataset, catalog)
        coverage[task, dataset] = methods
        part = data[task]
        part["folds"][dataset] = methods
        part["datasets"][dataset] = catalog["datasets"][task][dataset]
        for method in methods:
            part["methods"][method] = catalog["methods"][method]
    check_panel(coverage, version)
    # Apply before visitors filter datasets, including the single-dataset view.
    for part in data.values():
        _mask_partial_times(part)
    return {f"{version}/{task}.json": encode(part) for task, part in data.items()}


def validate_assets(space, version="v1"):
    """Reject extra fields or values outside the public dataset profile schema."""
    catalog = reviewed_catalog(version)
    profiles = json.loads(space[f"datasets-{version}.json"])
    if set(profiles) != set(SCORES):
        raise ValueError("Invalid public asset tasks")
    for task, entries in profiles.items():
        if version == "v1" and len(entries) != {"pd": 14, "lgd": 7}[task]:
            raise ValueError("Incomplete v1 dataset profiles")
        payload = space.get(f"{version}/{task}.json")
        if payload and entries.keys() != json.loads(payload)["datasets"].keys():
            raise ValueError("Dataset profiles do not match the released panel")
        if len({row["paper"] for row in entries.values()}) != len(entries):
            raise ValueError("Duplicate dataset reference")
        for key, row in entries.items():
            if (
                key not in catalog["datasets"][task]
                or set(row) != {"paper", "rows", "numeric", "categorical", "rate", "missing"}
                or not re.fullmatch(task.upper() + r"[1-9][0-9]*", row["paper"])
                or any(
                    type(row[k]) is not int or row[k] < 0
                    for k in ("rows", "numeric", "categorical", "missing")
                )
                or row["rows"] < 5
                or scalar(row["rate"]) is None
                or not 0 <= row["rate"] <= 100
                or row["missing"] > row["rows"] * (row["numeric"] + row["categorical"])
            ):
                raise ValueError("Invalid public dataset profile")


# Apply the display names to the Space and Figure S35 without changing the frozen v1 catalog.
SPACE_LABELS = {("pd", "ptarl"): "PTaRL", ("lgd", "ptarl"): "PTaRL", ("lgd", "svm"): "SVR"}


def relabel(space, version):
    """Apply the paper labels to the browser payloads."""
    for (task, method), name in SPACE_LABELS.items():
        path = f"{version}/{task}.json"
        part = json.loads(space[path])
        if method in part["methods"]:
            part["methods"][method]["name"] = name
            space[path] = encode(part)


def display_bundle(files, version):
    """Build the same labelled fold data for the live Space and the paper capture."""
    payload = bundle(files, version)
    relabel(payload, version)
    return payload


def release_notes(versions, *, preview=False):
    """Include reviewed descriptions only for the releases actually in the Space."""
    notes = json.loads((ROOT / "releases.json").read_bytes())
    selected = {}
    for version in versions:
        entry = notes.get(version)
        if entry is None and preview:
            entry = {"title": "Local preview", "summary": "Unpublished benchmark release."}
        if (
            not isinstance(entry, dict)
            or set(entry) != {"title", "summary"}
            or not all(isinstance(s, str) and s.strip() and s.isprintable() for s in entry.values())
        ):
            raise ValueError(f"Provide a title and summary for {version} in releases.json")
        selected[version] = entry
    return selected


def _include_profiles(space, version):
    """Only enable profiles and per-row costs for releases with reviewed test sizes."""
    profile = f"datasets-{dataset_tag(version)}.json"
    if (ROOT / profile).is_file():
        space[profile] = (ROOT / profile).read_bytes()
        validate_assets(space, version)


def build(files, version, revision):
    space = {asset: (ROOT / asset).read_bytes() for asset in ASSETS}
    space.update(display_bundle(files, version))
    validate_assets(space)
    if version != "v1":
        _include_profiles(space, version)
    space["README.md"] = (ROOT / "space.md").read_bytes()
    manifest = json.loads(release_manifest(version, revision))
    manifest["notes"] = release_notes([version], preview=revision == "preview")
    manifest["profiles"] = [version] if f"datasets-{version}.json" in space else []
    space["release.json"] = encode(manifest)
    return space


def release_manifest(version, revision):
    """Identify the exact Dataset commit behind a browser bundle."""
    return encode(
        {
            "version": version,
            "revision": revision,
            "dataset": HUB,
            "tag": dataset_tag(version),
            "format": "parquet",
            "versions": {version: revision},
        }
    )


def space_history(api, space, version):
    """Rebuild earlier releases from their verified Dataset tags, never from browser JSON."""
    from huggingface_hub import hf_hub_download

    info = api.repo_info(HUB, repo_type="space")
    paths = {f.rfilename for f in info.siblings}
    current = json.loads(space["release.json"])
    versions = {version: current["revision"]}

    if "release.json" in paths:
        path = hf_hub_download(HUB, "release.json", repo_type="space", revision=info.sha, token=False)
        previous = json.loads(Path(path).read_bytes())
        history = previous["versions"]
        if previous["dataset"] != HUB or history.get(previous["version"]) != previous["revision"]:
            raise ValueError("Invalid Space release history")
        for tag, sha in history.items():
            if not VERSION.fullmatch(tag) or not re.fullmatch("[a-f0-9]{40}", sha):
                raise ValueError("Invalid previous release reference")
            if tag == version:
                if sha != current["revision"]:
                    raise ValueError("A published version cannot be repointed")
                continue
            if tuple(map(int, tag[1:].split("."))) > tuple(map(int, version[1:].split("."))):
                raise ValueError("Publish the newest release as the default")
            revision, files = public_snapshot(tag)
            if revision != sha:
                raise ValueError(f"Published Dataset tag {tag} has changed")
            space.update(display_bundle(files, tag))
            _include_profiles(space, tag)
            versions[tag] = sha
    current.update(
        versions=versions,
        notes=release_notes(versions),
        profiles=[tag for tag in versions if f"datasets-{tag}.json" in space],
    )
    space["release.json"] = encode(current)


def matches(info, files, *, ignore_card=False):
    remote = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    return set(files) == set(remote) and all(
        same_contents(remote[name], content)
        for name, content in files.items() if not (ignore_card and name == "README.md")
    )


def publish(api, kind, files, version):
    """Commit only generated files. Never overwrite an existing dataset release tag."""
    from huggingface_hub import CommitOperationAdd

    def inspect(revision):
        return api.repo_info(HUB, repo_type=kind, revision=revision, files_metadata=True)

    tag_name = dataset_tag(version)
    tagged = kind == "dataset" and tag_name in {
        tag.name for tag in api.list_repo_refs(HUB, repo_type=kind).tags
    }
    if kind == "dataset" and version == "v1" and not tagged:
        raise ValueError("Missing immutable v1 tag")
    if tagged:
        pinned = inspect(tag_name)
        if not matches(pinned, files, ignore_card=True):
            raise ValueError(f"{version} already exists with different contents")
    info = inspect("main")
    if tagged and not matches(info, files, ignore_card=True):
        # A rebuild of an older tag must never roll back a newer Dataset.
        raise ValueError("Dataset main differs from this release. Refusing a card update.")
    if not matches(info, files):
        extra = {f.rfilename for f in info.siblings} - set(files) - {".gitattributes"}
        if extra:
            raise ValueError(f"Unexpected files on the Hub: {sorted(extra)}")
        previous = {f.rfilename: f for f in info.siblings}
        commit = api.create_commit(
            repo_id=HUB,
            repo_type=kind,
            parent_commit=info.sha,
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=data)
                for name, data in files.items()
                if name not in previous or not same_contents(previous[name], data)
            ],
            commit_message=f"Publish CreditArena {version} {kind}",
        )
        info = inspect(commit.oid)
        if not matches(info, files):
            raise ValueError("Remote file verification failed")
    if kind == "dataset" and not tagged:
        api.create_tag(HUB, repo_type=kind, tag=tag_name, revision=info.sha)
    return pinned.sha if tagged else info.sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("output"), help="Private benchmark output"
    )
    parser.add_argument(
        "--version", required=True, help="Dataset release tag, e.g. v1"
    )
    parser.add_argument("--preview", type=Path, help="New directory for an offline review")
    parser.add_argument(
        "--publish", action="store_true", help="Update the named Hub Dataset and Space"
    )
    parser.add_argument(
        "--from-hub",
        action="store_true",
        help="Read the public Dataset tag only. With --publish, update only the Space.",
    )
    args = parser.parse_args()
    if not VERSION.fullmatch(args.version):
        parser.error("Use an explicit benchmark version")
    if args.preview and args.preview.exists():
        parser.error("Choose a new preview directory")
    if args.publish:
        from huggingface_hub import HfApi

        release_notes([args.version])
        api = HfApi()
    if args.from_hub:
        revision, files = public_snapshot(args.version)
    else:
        files = export(args.output, args.version)
        revision = "preview"
        if args.publish:
            build(files, args.version, "preview")  # Check all public fields before any upload.
            published = publish(api, "dataset", files, args.version)
            revision, files = public_snapshot(args.version)
            if revision != published:
                raise ValueError("Dataset tag changed after publication")
    space = build(files, args.version, revision)
    if args.publish:
        space_history(api, space, args.version)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=False)
        for folder, items in (("dataset", files), ("space", space)):
            for name, data in items.items():
                target = args.preview / folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    print(
        f"{args.version}: {sum(path.endswith('.parquet') for path in files)} Parquet files, "
        f"dataset {dataset_tag(args.version)} at {revision}"
    )
    if args.publish:
        print("Space", publish(api, "space", space, args.version))


if __name__ == "__main__":
    main()
