"""Exercise the public boundary without borrower data or a Hub account."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.utils import arena
from src.utils import arena_snapshot as snapshot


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
    assert set(files) == {
        "pd/german.parquet",
        "lgd/proplgd1.parquet",
        "catalog.json",
        "README.md",
        "cover.svg",
    }
    for task, ds in (("pd", "german"), ("lgd", "proplgd1")):
        table = pq.read_table(pa.BufferReader(files[f"{task}/{ds}.parquet"]))
        assert table.schema.equals(arena.fold_schema(task), check_metadata=True)
        assert table.num_rows == 5
        assert table["fold"].to_pylist() == [1, 2, 3, 4, 5]
        assert table["CalibrationBias"].to_pylist() == [-0.02] * 5
        assert table[arena.SCORES[task][0]].to_pylist() == [0.6] * 5
        assert all(table[key].null_count == 5 for key in arena.TIMES)
        assert not {"ObservedMean", "PredictedMean", "predictions", "private"} & set(
            table.column_names
        )
    assert json.loads(space["release.json"])["format"] == "parquet"


@pytest.fixture
def partitions():
    def records(task):
        return [
            [0.5 + i / 100, *([None] * (len(arena.SCORES[task]) - 2)), 0.0, 1.0, 2.0, 0.0, 3.0]
            for i in range(5)
        ]

    return {
        "catalog.json": arena.encode(arena.reviewed_catalog()),
        "pd/german.parquet": arena._partition("pd", "german", {"catboost": records("pd")}),
        "lgd/proplgd1.parquet": arena._partition("lgd", "proplgd1", {"catboost": records("lgd")}),
    }


def _pack(table):
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


@pytest.mark.parametrize("missing", [[None] * 4, [1.0, 2.0, None, None]])
def test_partial_times_stay_in_parquet_but_never_enter_a_browser_comparison(partitions, missing):
    path = "lgd/proplgd1.parquet"
    original = pq.read_table(pa.BufferReader(partitions[path]))
    values = [[record[k] for k in original.schema.names[4:]] for record in original.to_pylist()]
    for dataset in ("proplgd1", "proplgd2"):
        partial = [row.copy() for row in values]
        if dataset == "proplgd2":
            partial[-1][-4:] = missing
        partitions[f"lgd/{dataset}.parquet"] = arena._partition(
            "lgd", dataset, {"catboost": values, "mlp": partial},
        )
    before = partitions.copy()
    panels = arena.bundle(partitions, "v2")
    assert partitions == before
    for methods in json.loads(panels["v2/lgd.json"])["folds"].values():
        assert methods["catboost"] == values
        assert methods["mlp"] == [row[:-4] + [None] * 4 for row in values]
    pd = json.loads(panels["v2/pd.json"])
    assert pd["folds"]["german"]["catboost"][0][-4:] == [1, 2, 0, 3]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("AUC", float("nan")),
        ("AUC", None),
        ("CalibrationBias", None),
        ("AP", float("inf")),
        ("fit_time", -1.0),
        ("predict_time", None),
        ("hpo_time", None),
        ("total_time", 7.0),
        ("fold", 0),
        ("fold", 2),
        ("fold", None),
        ("task", "lgd"),
        ("method", "private"),
        ("dataset", "wrong"),
    ],
)
def test_reject_invalid_public_rows(partitions, key, value):
    path = "pd/german.parquet"
    table = pq.read_table(pa.BufferReader(partitions[path]))
    rows = table.to_pylist()
    rows[0][key] = value
    partitions[path] = _pack(pa.Table.from_pylist(rows, schema=table.schema))
    with pytest.raises(ValueError):
        arena.bundle(partitions, "v2")


def test_parquet_identity_and_coverage(partitions):
    path = "pd/german.parquet"
    table = pq.read_table(pa.BufferReader(partitions[path]))
    other = table.set_column(2, "method", pa.array(["causilo"] * 5))
    both = pa.concat_tables([table, other])
    expected = arena.bundle({**partitions, path: _pack(both)}, "v2")
    shuffled = both.take([9, 0, 8, 1, 7, 2, 6, 3, 5, 4])
    assert arena.bundle({**partitions, path: _pack(shuffled)}, "v2") == expected
    methods = json.loads(expected["v2/pd.json"])["folds"]["german"]
    assert set(methods) == {"catboost", "causilo"}
    assert [row[0] for row in methods["causilo"]] == table["AUC"].to_pylist()
    with pytest.raises(ValueError, match="five folds"):
        arena.bundle({**partitions, path: _pack(both.slice(1))}, "v2")
    with pytest.raises(ValueError, match="Duplicate fold"):
        arena.bundle({**partitions, path: _pack(pa.concat_tables([table, table]))}, "v2")
    hmeq = other.set_column(1, "dataset", pa.array(["hmeq"] * 5))
    with pytest.raises(ValueError, match="Incomplete pd panel"):
        arena.bundle({**partitions, "pd/hmeq.parquet": _pack(hmeq)}, "v2")


def test_reject_extra_columns_metadata_and_unexpected_files(partitions):
    path = "pd/german.parquet"
    table = pq.read_table(pa.BufferReader(partitions[path]))
    for invalid in (
        table.append_column("private", pa.array(range(5))),
        table.replace_schema_metadata({"source": "confidential"}),
        table.set_column(4, "AUC", pa.array([0.6] * 5, type=pa.float32())),
    ):
        with pytest.raises(ValueError, match="schema"):
            arena.bundle({**partitions, path: _pack(invalid)}, "v2")
    with pytest.raises(ValueError, match="Invalid Parquet"):
        arena.bundle({**partitions, path: b"bad record"}, "v2")
    with pytest.raises(ValueError, match="Unexpected Dataset"):
        arena.bundle({**partitions, "pd/german/catboost/folds.csv": b"stale"}, "v2")


def test_card_matches_parquet_schema():
    import yaml

    card = yaml.safe_load((arena.ROOT / "dataset.md").read_text(encoding="utf-8").split("---")[1])
    configs = {item["config_name"]: item["data_files"] for item in card["configs"]}
    types = {pa.string(): "string", pa.int64(): "int64", pa.float64(): "float64"}
    assert set(configs) == set(arena.SCORES)
    for info in card["dataset_info"]:
        task = info["config_name"]
        assert configs[task] == [{"split": "test", "path": f"{task}/*.parquet"}]
        assert info["features"] == [
            {"name": field.name, "dtype": types[field.type]} for field in arena.fold_schema(task)
        ]


def _remote(name, content):
    return SimpleNamespace(
        rfilename=name, lfs=SimpleNamespace(sha256=hashlib.sha256(content).hexdigest())
    )


def test_public_snapshot_downloads_pinned_binaries_anonymously(tmp_path, monkeypatch):
    import huggingface_hub as hub

    assert snapshot.dataset_tag("v1") == "v1"
    assert snapshot.dataset_tag("v2") == "v2"
    assert snapshot.dataset_tag("v2.1") == "v2.1"
    with pytest.raises(ValueError):
        snapshot.dataset_tag("main")
    paths = snapshot.PUBLIC_ASSETS | {"pd/german.parquet", "lgd/proplgd1.parquet"}
    info = SimpleNamespace(sha="a" * 40, siblings=[_remote(p, p.encode()) for p in paths])

    def inspect(name, repo_type, revision, files_metadata):
        assert (name, repo_type, files_metadata) == (arena.HUB, "dataset", True)
        assert revision in {"v1", "v2"}
        return info

    def download(name, path, *, repo_type, revision, token):
        assert (name, repo_type, revision, token) == (arena.HUB, "dataset", info.sha, False)
        dest = tmp_path / Path(path).name
        dest.write_bytes(path.encode())
        return dest

    def client(token):
        assert token is False
        return SimpleNamespace(repo_info=inspect)

    monkeypatch.setattr(hub, "HfApi", client)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    with pytest.raises(ValueError, match="verified v1 release"):
        snapshot.public_snapshot("v1")
    sha, files = snapshot.public_snapshot("v2")
    assert sha == info.sha and files == {p: p.encode() for p in paths}
    info.siblings[0].lfs.sha256 = "0" * 64
    with pytest.raises(ValueError, match="verification failed"):
        snapshot.public_snapshot("v2")
    info.siblings.append(_remote("../private.parquet", b"private"))
    with pytest.raises(ValueError, match="inventory"):
        snapshot.public_snapshot("v2")


def test_publisher_builds_from_downloaded_parquet(monkeypatch, partitions):
    import sys

    import huggingface_hub as hub

    calls = []
    sha = "a" * 40
    remote = dict(partitions)
    original_build = arena.build

    def publish(api, kind, files, version):
        calls.append(kind)
        if kind == "dataset":
            assert files is partitions
        else:
            assert json.loads(files["release.json"])["revision"] == sha
        return sha

    def download(version):
        calls.append("download")
        return sha, remote

    def build(files, version, revision):
        if revision != "preview":
            assert files is remote
        return original_build(files, version, revision)

    monkeypatch.setattr(sys, "argv", ["arena", "--version", "v2", "--publish"])
    monkeypatch.setattr(hub, "HfApi", object)
    monkeypatch.setattr(arena, "export", lambda *_: partitions)
    monkeypatch.setattr(arena, "space_history", lambda *_: None)
    monkeypatch.setattr(arena, "publish", publish)
    monkeypatch.setattr(arena, "release_notes", lambda *a, **k: {})
    monkeypatch.setattr(arena, "public_snapshot", download)
    monkeypatch.setattr(arena, "build", build)
    arena.main()
    assert calls == ["dataset", "download", "space"]

    calls.clear()
    monkeypatch.setattr(sys, "argv", ["arena", "--version", "v2", "--publish", "--from-hub"])
    monkeypatch.setattr(arena, "export", lambda *_: pytest.fail("private export called"))
    arena.main()
    assert calls == ["download", "space"]


def test_missing_release_notes_stop_publication_before_upload(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["arena", "--version", "v999", "--publish"])
    monkeypatch.setattr(arena, "export", lambda *_: pytest.fail("unreviewed export"))
    with pytest.raises(ValueError, match="title and summary"):
        arena.main()


def test_history_rebuilds_public_data_and_preserves_each_pin(monkeypatch, tmp_path, partitions):
    import huggingface_hub as hub

    path = tmp_path / "release.json"
    previous = "a" * 40
    latest = "b" * 40
    path.write_bytes(arena.release_manifest("v2", previous))
    repo = SimpleNamespace(sha="c" * 40, siblings=[SimpleNamespace(rfilename=path.name)])
    api = SimpleNamespace(repo_info=lambda *a, **k: repo)

    def download(name, filename, *, repo_type, revision, token):
        assert (name, filename, repo_type) == (arena.HUB, "release.json", "space")
        assert revision == repo.sha and token is False
        return path

    def notes(tags, **kwargs):
        return {tag: {"title": tag, "summary": "Reviewed"} for tag in tags}

    monkeypatch.setattr(hub, "hf_hub_download", download)
    monkeypatch.setattr(arena, "release_notes", notes)
    monkeypatch.setattr(arena, "public_snapshot", lambda tag: (previous, partitions))
    space = arena.build(partitions, "v10", latest)
    arena.space_history(api, space, "v10")
    manifest = json.loads(space["release.json"])
    assert manifest["versions"] == {"v2": previous, "v10": latest}
    assert manifest["notes"] == notes(["v2", "v10"])
    assert manifest["profiles"] == []
    assert space["v2/pd.json"] == space["v10/pd.json"]
    assert space["v2/lgd.json"] == space["v10/lgd.json"]
    monkeypatch.setattr(arena, "public_snapshot", lambda tag: (latest, partitions))
    with pytest.raises(ValueError, match="has changed"):
        arena.space_history(api, space, "v10")
    with pytest.raises(ValueError, match="repointed"):
        arena.space_history(api, arena.build(partitions, "v2", latest), "v2")


def test_new_catalog_does_not_replace_first_release(monkeypatch, tmp_path):
    original = arena.reviewed_catalog()
    (tmp_path / "catalog.json").write_bytes(arena.encode(original))
    revised = json.loads(arena.encode(original))
    revised["methods"]["example"] = {"name": "Example", "family": "TFM"}
    (tmp_path / "catalog-v2.json").write_bytes(arena.encode(revised))
    monkeypatch.setattr(arena, "ROOT", tmp_path)
    assert arena.reviewed_catalog("v2") == revised
    assert arena.reviewed_catalog("v1") == original
    with pytest.raises(ValueError, match="explicit release"):
        arena.reviewed_catalog("../v2")


def test_hub_pin_requires_exact_files():
    files = {"one": b"approved"}
    info = SimpleNamespace(
        siblings=[
            SimpleNamespace(
                rfilename="one",
                lfs=None,
                blob_id=hashlib.sha1(b"blob 8\0approved", usedforsecurity=False).hexdigest(),
            )
        ]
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
    api.list_repo_refs = lambda *a, **k: SimpleNamespace(tags=[])
    with pytest.raises(ValueError, match="Missing immutable v1 tag"):
        arena.publish(api, "dataset", files, "v1")


def test_card_update_only_changes_main_when_results_match():
    files = {"pd/example.parquet": b"results", "README.md": b"new"}
    published = {**files, "README.md": b"old"}
    revisions = {"v1": published, "main": dict(published)}
    uploads = []

    def inspect(*args, revision, **kwargs):
        return SimpleNamespace(
            sha=revision, siblings=[_remote(k, v) for k, v in revisions[revision].items()]
        )

    def commit(*, operations, parent_commit, **kwargs):
        assert parent_commit == "main"
        assert len(operations) == 1
        uploads.append(operations[0].path_in_repo)
        revisions["main"]["README.md"] = operations[0].path_or_fileobj
        return SimpleNamespace(oid="main")

    api = SimpleNamespace(
        list_repo_refs=lambda *a, **k: SimpleNamespace(tags=[SimpleNamespace(name="v1")]),
        repo_info=inspect,
        create_commit=commit,
    )
    for _ in range(2):
        assert arena.publish(api, "dataset", files, "v1") == "v1"
    assert revisions["v1"]["README.md"] == b"old"
    assert revisions["main"] == files
    revisions["main"]["pd/example.parquet"] = b"newer release"
    with pytest.raises(ValueError, match="main differs"):
        arena.publish(api, "dataset", files, "v1")
    assert uploads == ["README.md"]


def test_arena_runtime_matches_workstation():
    lock = json.loads(Path("config/vsc/creditarena-runtime.json").read_bytes())
    assert "TALENT@" + lock["talent_commit"] in Path("pyproject.toml").read_text()
    assert lock["talent_commit"][:10] in lock["image"]
    assert len(lock["sha256"]) == 64


def test_normalized_time_requires_a_row_per_fold():
    profiles = json.loads((arena.ROOT / "datasets-v1.json").read_bytes())
    next(iter(profiles["pd"].values()))["rows"] = 4
    with pytest.raises(ValueError, match="Invalid public dataset profile"):
        arena.validate_assets({"datasets-v1.json": arena.encode(profiles)})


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
            # The catalog is pinned by the published release and keeps its original labels.
            label = " ".join(record[1:-9]).split(" - Imperial College London")[0]
            published = catalog[task][alias].removesuffix(" Dataset")
            assert label.removesuffix(" Dataset").casefold() == published.casefold()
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


def test_space_shows_paper_labels_without_changing_the_scores():
    methods = {"ptarl": {"name": "PTARL"}, "svm": {"name": "SVM"}}
    space = {f"v1/{t}.json": arena.encode({"methods": methods, "folds": [0.1]}) for t in ("pd", "lgd")}
    arena.relabel(space, "v1")
    pd_part, lgd_part = (json.loads(space[f"v1/{t}.json"]) for t in ("pd", "lgd"))
    assert [m["name"] for m in pd_part["methods"].values()] == ["PTaRL", "SVM"]
    assert [m["name"] for m in lgd_part["methods"].values()] == ["PTaRL", "SVR"]
    assert pd_part["folds"] == lgd_part["folds"] == [0.1]
    assert all(arena.valid_label(name) for name in arena.SPACE_LABELS.values())
