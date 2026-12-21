"""Exercise the public boundary without borrower data or a Hub account."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils import arena


def test_summary_whitelist_and_missing_times():
    private = {
        "ObservedMean": 0.125,
        "PredictedMean": 0.25,
        "CalibrationBias": -0.125,
        "R2": 0.4,
        "private": "do not export",
    }
    row = arena.measures("lgd", {"metrics": private, "fit_time": 99}, False)
    assert row[0] == 0.4 and row[-5] == -0.125
    assert row[-4:] == [None] * 4
    assert 0.125 not in row and 0.25 not in row
    with pytest.raises(ValueError):
        arena.measures("lgd", {"metrics": {**private, "R2": "0.5"}}, False)


def test_native_timing_distinguishes_skipped_search():
    fold = {
        "metrics": {"AUC": 0.8, "CalibrationBias": 0},
        "used_hpo": False,
        "hpo_time": None,
        "measurements": {"seeds": [{"fit_seconds": 2, "predict_seconds": 1}]},
    }
    assert arena.measures("pd", fold, True)[-4:] == [2, 1, 0, 3]
    assert arena.measures("pd", {**fold, "used_hpo": True}, True)[-4:] == [2, 1, None, None]
    assert arena.measures("pd", {**fold, "used_hpo": True, "hpo_time": 4}, True)[-1] == 7


def test_private_release_roundtrip(tmp_path, monkeypatch):
    pairs = {}
    for task, ds in (("pd", "german"), ("lgd", "proplgd1")):
        path = tmp_path / task / ds / "catboost" / "v2" / "metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "private": "PRIVATE-ID",
                    "folds": {
                        str(fold): {
                            "metrics": {
                                "CalibrationBias": -0.02,
                                arena.SCORES[task][0]: 0.6,
                                "PredictedMean": 0.123456,
                            },
                            "predictions": [0.345678],
                        }
                        for fold in range(1, 6)
                    },
                }
            )
        )
        pairs[task, "PRIVATE-ID", "catboost"] = SimpleNamespace(
            metrics=path, timed=False, metrics_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    monkeypatch.setattr(arena, "verify_release", lambda base, version: 2)
    monkeypatch.setattr(arena, "release", lambda base, version: pairs)
    files = arena.export(tmp_path, "v2")
    space = arena.build(files, "v2", "preview")
    for folder in (files, space):
        assert not any(name.endswith(".npz") for name in folder)
        assert not any(
            b"PRIVATE-ID" in v or b"0.123456" in v or b"0.345678" in v for v in folder.values()
        )
    assert len(json.loads(space["v2/lgd.json"])["folds"]["proplgd1"]["catboost"]) == 5
    with pytest.raises(ValueError, match="Incomplete v1"):
        arena.export(tmp_path, "v1")
    path = "pd/german/catboost/folds.csv"
    for index, value in [(4, "nan"), (4, ""), (-5, ""), (-4, "-1"), (-1, "7")]:
        rows = files[path].decode().splitlines()
        fields = rows[1].split(",")
        fields[index] = value
        rows[1] = ",".join(fields)
        with pytest.raises(ValueError):
            arena.bundle({**files, path: "\n".join(rows).encode()}, "v2")
    with pytest.raises(ValueError, match="five folds"):
        arena.bundle({**files, path: b"\n".join(files[path].splitlines()[:-1])}, "v2")
    files["pd/german/catboost/folds.csv"] += b"bad record"
    with pytest.raises(ValueError, match="Invalid record"):
        arena.bundle(files, "v2")


def test_hub_pin_requires_exact_files():
    files = {"one": b"approved"}
    info = SimpleNamespace(
        siblings=[SimpleNamespace(rfilename="one", lfs=None, blob_id=arena.git_id(b"approved"))]
    )
    assert arena.matches(info, files)
    assert not arena.matches(info, {"one": b"change"})
    assert not arena.matches(info, {**files, "extra": b"extra"})
    api = SimpleNamespace(
        list_repo_refs=lambda *a, **k: SimpleNamespace(tags=[SimpleNamespace(name="v1")]),
        repo_info=lambda *a, **k: info,
    )
    with pytest.raises(ValueError, match="already exists"):
        arena.publish(api, "dataset", {"one": b"change"}, "v1")


def test_arena_runtime_matches_workstation():
    lock = json.loads(Path("config/vsc/creditarena-runtime.json").read_bytes())
    assert "TALENT@" + lock["talent_commit"] in Path("pyproject.toml").read_text()
    assert lock["talent_commit"][:10] in lock["image"]
    assert len(lock["sha256"]) == 64


def test_public_inference_medians_match_the_v1_report():
    """Only previously published whole-panel timings belong in the static asset."""
    from src.methods.method_names import display_name

    methods = json.loads((arena.ROOT / "catalog.json").read_bytes())["methods"]
    by_name = {m["name"]: key for key, m in methods.items()}
    baselines = {"LogReg": "Logistic regression", "LinearRegression": "Linear regression"}
    report = (arena.ROOT.parent / "output" / "All_Results.md").read_text(encoding="utf-8")
    measured = json.loads((arena.ROOT / "inference-v1.json").read_bytes())
    assert set(measured) == {"pd", "lgd"}
    blocks = report.split("seconds_per_1000")[1:]
    for task, block in zip(("pd", "lgd"), blocks, strict=True):
        expected = {}
        for line in block.strip().splitlines()[1:]:
            fields = line.split()
            if len(fields) != 6:
                break
            name = baselines.get(fields[0], display_name(fields[0]))
            expected[by_name[name]] = float(fields[-1])
        assert len(expected) == (26 if task == "pd" else 23)
        assert measured[task] == expected


def test_dataset_profiles_only_include_approved_summary_fields():
    catalog = json.loads((arena.ROOT / "catalog.json").read_bytes())["datasets"]
    profiles = json.loads((arena.ROOT / "datasets-v1.json").read_bytes())
    assert set(profiles) == {"pd", "lgd"}
    assert set(profiles["pd"]) == set(catalog["pd"])
    assert set(profiles["lgd"]) == set(catalog["lgd"])
    report = (arena.ROOT.parent / "output" / "All_Results.md").read_text(encoding="utf-8")
    blocks = report.split("target_max\n")[1:3]
    for task, block in zip(("pd", "lgd"), blocks, strict=True):
        records = [line.split() for line in block.split("\n\n")[0].splitlines()]
        by_id = {fields[-9]: fields for fields in records}
        for alias, profile in profiles[task].items():
            record = by_id[profile["paper"]]
            assert (
                " ".join(record[1:-9]).split(" - Imperial College London")[0]
                == catalog[task][alias]
            )
            missing = profile.pop("missing")
            cells = profile["rows"] * (profile["numeric"] + profile["categorical"])
            assert type(missing) is int and 0 <= missing <= cells
            assert profile == {
                "paper": record[-9],
                "rows": int(record[-7]),
                "numeric": int(record[-6]),
                "categorical": int(record[-5]),
                "rate": round(float(record[-3]) * 100, 2),
            }


def test_public_preview_has_no_private_dependency(tmp_path, monkeypatch):
    import sys

    destination = tmp_path / "preview"
    monkeypatch.setattr(
        sys, "argv", ["arena", "--version", "v1", "--from-hub", "--preview", str(destination)]
    )
    monkeypatch.setattr(arena, "export", lambda *_: pytest.fail("private export called"))
    monkeypatch.setattr(
        arena, "public_snapshot", lambda version: ("sha", {"catalog.json": b"approved"})
    )
    monkeypatch.setattr(
        arena, "build", lambda files, version, revision: {"index.html": files["catalog.json"]}
    )
    arena.main()
    assert (destination / "space/index.html").read_bytes() == b"approved"


def test_reject_extra_public_fields(tmp_path, monkeypatch):
    catalog = arena.reviewed_catalog()
    catalog["methods"]["catboost"]["internal_path"] = "/private"
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))
    monkeypatch.setattr(arena, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="method label"):
        arena.reviewed_catalog()
