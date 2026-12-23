"""Lossless Experiment 1 storage, using tiny synthetic predictions only."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
import pytest

from src.utils.release_store import Member, copy_release
from src.utils.releases import build_release, release, result_paths, verify_release
from src.utils.result_io import has_complete_result, load_method
from src.utils.result_summary import collect_fold_results


def plan(root, version, methods, inherited=()):
    records = list(inherited)
    for task, method in methods:
        fold = {"fit_time": None, "predict_time": None, "metrics": {"CalibrationBias": 0.0}}
        payload = dict(
            task=task, dataset="sample", method=method, folds=dict.fromkeys("12345", fold)
        )
        source = root / f"{task}-{method}.json"
        source.write_text(json.dumps(payload), encoding="utf-8")
        fields = ["y_pred", "y_true"] + (["y_prob"] if task == "pd" else [])
        arrays = {
            f"fold_{k}_{field}": np.arange(2, dtype=np.float32) for k in "12345" for field in fields
        }
        np.savez(source.with_suffix(".npz"), **arrays)
        records.append(
            dict(
                task=task,
                dataset="sample",
                method=method,
                path=f"{task}/sample/{method}/{version}",
                source=source.name,
            )
        )
    path = root / (version + ".json")
    path.write_text(json.dumps(dict(version=version, folds=5, records=records)))
    return path


KEY = ("pd", "sample", "a")


def test_round_trip_and_concurrent_reads(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "private"
    path = plan(tmp_path, "v1", [("pd", "a"), ("pd", "b"), ("lgd", "a")])
    original = build_release(source, path, compact=False)
    assert not list(source.rglob("*.sqlite3"))
    packed = copy_release(source, dest, "v1")
    assert original.read_bytes() == packed.read_bytes()
    assert len(list(dest.rglob("*.sqlite3"))) == 2
    assert len(list(dest.rglob("*.*"))) == 3
    assert verify_release(dest) == 3
    assert len(collect_fold_results(dest, "Experiment1")) == 15
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(verify_release, [dest, dest])) == [3, 3]
    args = dict(base=dest, experiment="experiment1", task="pd", dataset="sample", method="a")
    assert has_complete_result(**args, expected_folds=5, require_predictions=True)
    assert isinstance(result_paths(**args)[0], Member)
    assert load_method(**args)[1]["y_prob"].dtype == np.float32
    restored = tmp_path / "restored"
    copy_release(dest, restored, "v1", unpack=True)
    for p in (source / "experiment1").rglob("*"):
        if p.is_file() and p.suffix in {".json", ".npz"}:
            assert p.read_bytes() == (restored / p.relative_to(source)).read_bytes()


def test_fresh_build_and_carry_forward(tmp_path):
    base = tmp_path / "private"
    first = plan(tmp_path, "v1", [("pd", "a")])
    v1 = build_release(base, first)
    assert isinstance(release(base)[KEY].metrics, Member)
    v2 = plan(tmp_path, "v2", [("pd", "b")], json.loads(v1.read_bytes())["records"])
    build_release(base, v2)
    assert release(base, "latest")[KEY] == release(base)[KEY]
    assert len(list(base.rglob("*.sqlite3"))) == 2
    assert verify_release(base, "latest") == 2
    copy_release(base, tmp_path / "copy", "v2")
    assert verify_release(tmp_path / "copy", "v1") == 1
    assert verify_release(tmp_path / "copy", "v2") == 2


def test_legacy_release_keeps_its_layout(tmp_path):
    base = tmp_path / "legacy"
    first = plan(tmp_path, "v1", [("pd", "a")])
    v1 = build_release(base, first, compact=False)
    second = plan(tmp_path, "v2", [("pd", "b")], json.loads(v1.read_bytes())["records"])
    build_release(base, second)
    assert verify_release(base, "v2") == 2
    assert not list(base.rglob("*.sqlite3"))


def test_reader_reopens_a_replaced_store_with_the_same_manifest(tmp_path):
    base, packed = tmp_path / "output", tmp_path / "packed"
    first = plan(tmp_path, "v1", [("pd", "a")])
    manifest = build_release(base, first, compact=False)
    assert isinstance(release(base)[KEY].metrics, type(base))
    stamp = manifest.stat().st_mtime_ns
    copy_release(base, packed, "v1")
    (base / "experiment1/results").rename(tmp_path / "loose")
    (packed / "experiment1/results").rename(base / "experiment1/results")
    assert manifest.stat().st_mtime_ns == stamp
    assert isinstance(release(base)[KEY].metrics, Member)
    assert verify_release(base) == 1


def test_project_alias_is_supported_but_nested_links_are_rejected(tmp_path):
    base = tmp_path / "physical"
    alias = tmp_path / "allocation"
    base.mkdir()
    try:
        alias.symlink_to(base, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are unavailable")
    build_release(alias, plan(tmp_path, "v1", [("pd", "a")]))
    assert verify_release(alias) == 1
    assert release(alias) == release(base)
    folder = base / "experiment1/results/pd/sample"
    folder.rename(tmp_path / "outside")
    folder.symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ValueError, match="unlinked database"):
        verify_release(alias)


def test_resume_before_manifest_and_reject_corruption(tmp_path, monkeypatch):
    from src.utils import release_store

    source, dest = tmp_path / "source", tmp_path / "private"
    build_release(source, plan(tmp_path, "v1", [("pd", "a")]))
    publish = release_store._publish

    def interrupt(src, dst):
        if dst.suffix == ".json":
            raise InterruptedError
        publish(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(release_store, "_publish", interrupt)
        with pytest.raises(InterruptedError):
            copy_release(source, dest, "v1")
    assert not list(dest.rglob("*.json"))
    db = next(dest.rglob("*.sqlite3"))
    modified = db.stat().st_mtime_ns
    copy_release(source, dest, "v1")
    assert db.stat().st_mtime_ns == modified
    db.with_name(db.name + "-wal").touch()
    with pytest.raises(ValueError):
        verify_release(dest)
    db.with_name(db.name + "-wal").unlink()
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE results SET predictions = x'00'")
    with pytest.raises(ValueError, match="Checksum"):
        verify_release(dest)
    with pytest.raises(ValueError, match="Checksum"):
        copy_release(source, dest, "v1")
    assert verify_release(source) == 1


def test_reject_overlapping_source_and_destination(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        copy_release(tmp_path, tmp_path / "other", "v1")
