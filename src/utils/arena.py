"""Public CreditArena release. Only approved names and scalar fold measures cross this boundary."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from src.utils.arena_snapshot import ALIAS, HUB, VERSION, public_snapshot
from src.utils.releases import release, verify_release

ROOT = Path(__file__).resolve().parents[2] / "creditarena"
ASSETS = (
    "index.html",
    "style.css",
    "app.js",
    "analysis.js",
    "stats.js",
    "frontier.js",
    "inference-v1.json",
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


def reviewed_catalog():
    """Only registered, display-safe aliases and labels may cross the release boundary."""
    catalog = json.loads((ROOT / "catalog.json").read_bytes())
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
        groups = [methods for (t, _), methods in coverage.items() if t == task]
        if not groups or any(methods != groups[0] for methods in groups):
            raise ValueError(f"Incomplete {task} panel")
        if (
            version == "v1"
            and (len(groups), len(groups[0])) != {"pd": (14, 46), "lgd": (7, 40)}[task]
        ):
            raise ValueError("Incomplete v1 release")


def export(base, version):
    """Build the exact upload in memory. Never traverse a user-supplied upload folder."""
    verify_release(base, version)
    catalog = reviewed_catalog()
    files, coverage = {}, defaultdict(set)
    for (task, _, _), result in release(base, version).items():
        dataset, method = result.metrics.parts[-4:-2]
        if dataset not in catalog["datasets"][task] or method not in catalog["methods"]:
            raise ValueError("Review and register the public dataset and method aliases")
        payload = result.metrics.read_bytes()
        if hashlib.sha256(payload).hexdigest() != result.metrics_sha256:
            raise ValueError("Metrics changed during release")
        folds = json.loads(payload)["folds"]
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(("task", "dataset", "method", "fold", *SCORES[task], *TIMES))
        for i in range(1, 6):
            writer.writerow(
                (task, dataset, method, i, *measures(task, folds[str(i)], result.timed))
            )
        path = f"{task}/{dataset}/{method}/folds.csv"
        if path in files:
            raise ValueError("Duplicate public cell")
        files[path] = buf.getvalue().encode()
        coverage[task, dataset].add(method)
    check_panel(coverage, version)
    files["catalog.json"] = encode(catalog)
    files["README.md"] = (ROOT / "dataset.md").read_bytes()
    files["cover.svg"] = (ROOT / "cover.svg").read_bytes()
    return files


def bundle(files, version):
    """Read the same CSV bytes exposed through the Dataset viewer."""
    catalog = reviewed_catalog()
    if files["catalog.json"] != encode(catalog):
        raise ValueError("Dataset catalog differs from the reviewed public catalog")
    coverage = defaultdict(set)
    data = {}
    for task, keys in SCORES.items():
        data[task] = {"keys": [*keys, *TIMES], "methods": {}, "datasets": {}, "folds": {}}
    for path, content in sorted(files.items()):
        if not path.endswith("/folds.csv"):
            continue
        task, dataset, method, _ = path.split("/")
        if dataset not in catalog["datasets"].get(task, {}) or method not in catalog["methods"]:
            raise ValueError("Unregistered public alias")
        coverage[task, dataset].add(method)
        part = data[task]
        rows = csv.reader(io.StringIO(content.decode()))
        if next(rows, None) != ["task", "dataset", "method", "fold", *part["keys"]]:
            raise ValueError(f"Unrecognized schema in {path}")
        values = []
        for i, row in enumerate(rows, 1):
            if row[:4] != [task, dataset, method, str(i)] or len(row) != 4 + len(part["keys"]):
                raise ValueError(f"Invalid record in {path}")
            fields = [float(v) if v else None for v in row[4:]]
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
            values.append(fields)
        if len(values) != 5:
            raise ValueError(f"Expected five folds in {path}")
        part["folds"].setdefault(dataset, {})[method] = values
        part["datasets"][dataset] = catalog["datasets"][task][dataset]
        part["methods"][method] = catalog["methods"][method]
    check_panel(coverage, version)
    return {f"{version}/{task}.json": encode(part) for task, part in data.items()}


def validate_assets(space):
    """Reject extra fields or values outside the public profile and timing schemas."""
    catalog = reviewed_catalog()
    profiles = json.loads(space["datasets-v1.json"])
    timings = json.loads(space["inference-v1.json"])
    if set(profiles) != set(SCORES) or set(timings) != set(SCORES):
        raise ValueError("Invalid public asset tasks")
    for task, entries in profiles.items():
        if len(entries) != {"pd": 14, "lgd": 7}[task]:
            raise ValueError("Incomplete v1 dataset profiles")
        for key, row in entries.items():
            if (
                key not in catalog["datasets"][task]
                or set(row) != {"paper", "rows", "numeric", "categorical", "rate", "missing"}
                or not re.fullmatch(task.upper() + r"[1-9][0-9]*", row["paper"])
                or any(
                    type(row[k]) is not int or row[k] < 0
                    for k in ("rows", "numeric", "categorical", "missing")
                )
                or scalar(row["rate"]) is None
                or not 0 <= row["rate"] <= 100
                or row["missing"] > row["rows"] * (row["numeric"] + row["categorical"])
            ):
                raise ValueError("Invalid public dataset profile")
        for key, value in timings[task].items():
            if key not in catalog["methods"] or scalar(value) is None or value < 0:
                raise ValueError("Invalid public inference summary")


def build(files, version, revision):
    space = {asset: (ROOT / asset).read_bytes() for asset in ASSETS}
    space.update(bundle(files, version))
    validate_assets(space)
    space["README.md"] = (ROOT / "space.md").read_bytes()
    space["release.json"] = encode({"version": version, "revision": revision, "dataset": HUB})
    return space


def git_id(content):
    """Compare local bytes to Hub metadata without downloading hundreds of CSVs again."""
    return hashlib.sha1(
        f"blob {len(content)}\0".encode() + content, usedforsecurity=False
    ).hexdigest()


def space_history(api, space, version):
    """Retain the public bundles of earlier, pinned releases in the version picker."""
    from huggingface_hub import hf_hub_download

    info = api.repo_info(HUB, repo_type="space")
    paths = {f.rfilename for f in info.siblings}
    current = json.loads(space["release.json"])
    versions = {version: current["revision"]}

    def download(path):
        return Path(hf_hub_download(HUB, path, repo_type="space", revision=info.sha)).read_bytes()

    if "release.json" in paths:
        previous = json.loads(download("release.json"))
        for tag, sha in previous.get(
            "versions", {previous["version"]: previous["revision"]}
        ).items():
            if not re.fullmatch(r"v[1-9][0-9]*(?:\.[0-9]+)*", tag) or not re.fullmatch(
                "[a-f0-9]{40}", sha
            ):
                raise ValueError("Invalid previous release reference")
            if tag == version:
                if sha != current["revision"]:
                    raise ValueError("A published version cannot be repointed")
                continue
            if tuple(map(int, tag[1:].split("."))) > tuple(map(int, version[1:].split("."))):
                raise ValueError("Publish the newest release as the default")
            for task in SCORES:
                path = f"{tag}/{task}.json"
                space[path] = download(path)
            versions[tag] = sha
    space["release.json"] = encode({**current, "versions": versions})


def matches(info, files):
    remote = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    return set(files) == set(remote) and all(
        (
            hashlib.sha256(content).hexdigest() == remote[name].lfs.sha256
            if remote[name].lfs
            else git_id(content) == remote[name].blob_id
        )
        for name, content in files.items()
    )


def publish(api, kind, files, version):
    """Commit only generated files. Never overwrite an existing dataset release tag."""
    from huggingface_hub import CommitOperationAdd

    def inspect(revision):
        return api.repo_info(HUB, repo_type=kind, revision=revision, files_metadata=True)

    tagged = kind == "dataset" and version in {
        tag.name for tag in api.list_repo_refs(HUB, repo_type=kind).tags
    }
    info = inspect(version if tagged else "main")
    if tagged:
        # The card on main can evolve without moving a historical results tag.
        pinned = {f.rfilename: f for f in info.siblings}
        if set(pinned) - {".gitattributes"} != set(files) or any(
            pinned[k].blob_id != git_id(b) for k, b in files.items() if k != "README.md"
        ):
            raise ValueError(f"{version} already exists with different contents")
        return info.sha
    if not matches(info, files):
        extra = {f.rfilename for f in info.siblings} - set(files) - {".gitattributes"}
        if extra:
            raise ValueError(f"Unexpected files on the Hub: {sorted(extra)}")
        previous = {f.rfilename: f.blob_id for f in info.siblings}
        commit = api.create_commit(
            repo_id=HUB,
            repo_type=kind,
            parent_commit=info.sha,
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=data)
                for name, data in files.items()
                if previous.get(name) != git_id(data)
            ],
            commit_message=f"Publish CreditArena {version} {kind}",
        )
        info = inspect(commit.oid)
        if not matches(info, files):
            raise ValueError("Remote file verification failed")
    if kind == "dataset" and not tagged:
        api.create_tag(HUB, repo_type=kind, tag=version, revision=info.sha)
    return info.sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("output"), help="Private benchmark output"
    )
    parser.add_argument("--version", required=True, help="Explicit immutable release, e.g. v1")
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
        parser.error("Use an explicit release tag")
    if args.preview and args.preview.exists():
        parser.error("Choose a new preview directory")
    if args.publish:
        from huggingface_hub import HfApi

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
        f"{args.version}: {sum(path.endswith('.csv') for path in files)} cells, dataset {revision}"
    )
    if args.publish:
        print("Space", publish(api, "space", space, args.version))


if __name__ == "__main__":
    main()
