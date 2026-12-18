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

from src.utils.releases import release, verify_release

ROOT = Path(__file__).resolve().parents[2] / "creditarena"
HUB = "AndreasG2001/CreditArena"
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


def export(base, version):
    """Build the exact upload in memory. Never traverse a user-supplied upload folder."""
    verify_release(base, version)
    catalog = json.loads((ROOT / "catalog.json").read_bytes())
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
    for task in SCORES:
        groups = [methods for (t, _), methods in coverage.items() if t == task]
        if not groups or any(methods != groups[0] for methods in groups):
            raise ValueError(f"Incomplete {task} panel")
        if (
            version == "v1"
            and (len(groups), len(groups[0])) != {"pd": (14, 46), "lgd": (7, 40)}[task]
        ):
            raise ValueError("Incomplete v1 release")
    files["catalog.json"] = encode(catalog)
    files["README.md"] = (ROOT / "dataset.md").read_bytes()
    files["cover.svg"] = (ROOT / "cover.svg").read_bytes()
    return files


def bundle(files, version):
    """Read the same CSV bytes exposed through the Dataset viewer."""
    catalog = json.loads(files["catalog.json"])
    data = {}
    for task, keys in SCORES.items():
        data[task] = {"keys": [*keys, *TIMES], "methods": {}, "datasets": {}, "folds": {}}
    for path, content in sorted(files.items()):
        if not path.endswith("/folds.csv"):
            continue
        task, dataset, method, _ = path.split("/")
        part = data[task]
        rows = csv.reader(io.StringIO(content.decode()))
        if next(rows) != ["task", "dataset", "method", "fold", *part["keys"]]:
            raise ValueError(f"Unrecognized schema in {path}")
        values = []
        for i, row in enumerate(rows, 1):
            if row[:4] != [task, dataset, method, str(i)] or len(row) != 4 + len(part["keys"]):
                raise ValueError(f"Invalid record in {path}")
            values.append([float(v) if v else None for v in row[4:]])
        if len(values) != 5:
            raise ValueError(f"Expected five folds in {path}")
        part["folds"].setdefault(dataset, {})[method] = values
        part["datasets"][dataset] = catalog["datasets"][task][dataset]
        part["methods"][method] = catalog["methods"][method]
    return {f"{version}/{task}.json": encode(part) for task, part in data.items()}


def build(files, version, revision):
    space = {asset: (ROOT / asset).read_bytes() for asset in ASSETS}
    space.update(bundle(files, version))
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
    if tagged and not matches(info, files):
        raise ValueError(f"{version} already exists with different contents")
    if not matches(info, files):
        extra = {f.rfilename for f in info.siblings} - set(files) - {".gitattributes"}
        if extra:
            raise ValueError(f"Unexpected files on the Hub: {sorted(extra)}")
        commit = api.create_commit(
            repo_id=HUB,
            repo_type=kind,
            parent_commit=info.sha,
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=data)
                for name, data in files.items()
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
    args = parser.parse_args()
    if not re.fullmatch(r"v[1-9]\d*(?:\.\d+)*", args.version):
        parser.error("Use an explicit release tag")
    files = export(args.output, args.version)
    space = build(files, args.version, "preview")
    revision = "preview"
    if args.publish:
        from huggingface_hub import HfApi

        api = HfApi()
        revision = publish(api, "dataset", files, args.version)
        space = build(files, args.version, revision)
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
