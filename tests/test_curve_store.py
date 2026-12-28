"""Lossless migration, transaction boundaries and curve analysis."""

import hashlib
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from scripts.migrate_curves import inventory
from src.utils.curve_results import curve_fold_scores, curve_observations
from src.utils.curve_store import DATABASE, completed, database, read_fit, save_fit, verify_database


def _fit(draw, fold=1, protocol="fixed_context", task="pd"):
    context = protocol == "fixed_context"
    setting = "context-48" if context else "prevalence-bps-100"
    name = f"{setting}-fold-{fold}-draw-{draw}"
    meta = dict(
        dataset="sample",
        method="example",
        protocol=protocol,
        task=task,
        context_rows=48,
        test_rows=2,
        outer_fold=fold,
        draw=draw,
        planned_draws=2 if context else 1,
        n_folds=2,
        validation_rows=0,
        manifest_sha256="plan",
        model_signature="model",
        identity=hashlib.sha256(name.encode()).hexdigest(),
        default_prevalence=None if context else 0.01,
        metrics={"AUC" if task == "pd" else "R2": 0.8 - draw * 0.1},
        model_provenance={"version": "α"},
        effective_config={"seed": 11},
    )
    return name, meta, np.array([0.11, 0.92], dtype=np.float32)


@pytest.mark.parametrize(
    "protocol,task", [("fixed_context", "pd"), ("fixed_context", "lgd"), ("fixed_prevalence", "pd")]
)
def test_migration_round_trip(tmp_path, protocol, task, monkeypatch):
    monkeypatch.setenv("TABPFN_CACHE_ROOT", str(tmp_path / "cache"))
    context = protocol == "fixed_context"
    folder = (
        tmp_path
        / ("experiment2" if context else "experiment3")
        / "results"
        / protocol
        / task
        / "sample/example"
    )
    folder.mkdir(parents=True)
    records = [
        _fit(draw, fold, protocol, task)
        for fold in (1, 2)
        for draw in range(1, 3 if context else 2)
    ]
    for name, meta, pred in records:
        np.savez_compressed(folder / (name + ".npz"), metadata=json.dumps(meta), predictions=pred)
    plans = {
        "sample": dict(
            fingerprint="plan",
            folds=2,
            settings=np.array([48 if context else 0.01]),
            repeats=[2 if context else 1],
        )
    }

    def scores():
        return curve_fold_scores(protocol, task, plans=plans, root=tmp_path)

    before = scores()
    assert len(before) == 2
    source = inventory(tmp_path, "source")
    assert inventory(tmp_path, "convert") == source == inventory(tmp_path, "verify")
    assert inventory(tmp_path, "convert") == source
    with pytest.raises(ValueError, match="Mixed"):
        scores()
    store = folder / DATABASE
    for name, meta, pred in records:
        restored, values = read_fit(store, name)
        assert (
            meta == restored and pred.dtype == values.dtype and values.tobytes() == pred.tobytes()
        )
        assert completed(store, name, meta["identity"])
        (folder / (name + ".npz")).unlink()
    pd.testing.assert_frame_equal(before, scores(), check_exact=True)
    assert curve_observations(protocol, task, root=tmp_path, methods=["other"])[0].empty
    assert list(folder.iterdir()) == [store]


def test_atomic_concurrent_writes_and_resume(tmp_path):
    store = tmp_path / DATABASE
    records = [_fit(i) for i in range(1, 21)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda row: save_fit(store, *row), records * 2))
    assert len(verify_database(store)) == 20
    key, meta, predictions = records[0]
    with pytest.raises(ValueError):
        save_fit(store, key, dict(meta, identity="different"), predictions)
    with pytest.raises(ValueError):
        completed(store, key, "wrong")
    with pytest.raises(ValueError):
        save_fit(store, *_fit(21)[:2], np.array([np.nan, 0.1]))
    assert len(verify_database(store)) == 20
    with pytest.raises(RuntimeError), database(store, write=True) as db:
        db.execute("DELETE FROM predictions")
        raise RuntimeError("interrupted")
    assert completed(store, key, meta["identity"])
    with database(store, write=True) as db:
        db.execute("UPDATE fits SET sha256='damaged'")
    with pytest.raises(ValueError, match="Corrupt"):
        completed(store, key, meta["identity"])
    with pytest.raises(ValueError):
        verify_database(store)


def test_failed_conversion_keeps_originals(tmp_path):
    folder = tmp_path / "experiment2/results/fixed_context/pd/sample/example"
    folder.mkdir(parents=True)
    name, meta, preds = _fit(1)
    old = folder / (name + ".npz")
    np.savez_compressed(old, metadata=json.dumps(meta), predictions=preds, unknown=preds)
    with pytest.raises(ValueError, match="Unexpected arrays"):
        inventory(tmp_path, "convert")
    assert list(folder.iterdir()) == [old]


@pytest.mark.smoke
@pytest.mark.parametrize(
    "task,protocol", [("pd", "fixed_context"), ("lgd", "fixed_context"), ("pd", "fixed_prevalence")]
)
def test_curve_runner_fits_once_and_resumes(tmp_path, monkeypatch, task, protocol):
    """Run real train-only TALENT adapters on a small, entirely synthetic panel."""
    pytest.importorskip("TALENT")
    from src.methods import curve_runner as runner

    rng = np.random.default_rng(42)
    labels = (np.arange(200) % 5 == 0).astype(int) if task == "pd" else rng.uniform(size=200)
    np.save(tmp_path / "y.npy", labels)
    np.save(tmp_path / "N.npy", rng.normal(size=(200, 4)))
    membership = np.arange(200) // 100 + 1
    meta = dict(
        task=task,
        protocol=protocol,
        folds=2,
        seed=42,
        settings={task: dict(test_rows=100)},
        dataset="sample",
        inputs=dict(runner._fold_inputs(tmp_path)),
    )
    plan = {"metadata": json.dumps(meta), "outer_fold": membership}
    if protocol == "fixed_context":
        plan.update(
            context_sizes=[50],
            draws_per_size=[1],
            train_1_1=np.arange(100, 150),
            test_1=np.arange(100),
        )
        setting = {"context": 50}
    else:
        priority = np.full(200, -1)
        for fold in [1, 2]:
            priority[(labels == 1) & (membership == fold)] = np.arange(20)
        plan.update(
            target_bps=[1000],
            default_counts=[[9, 9]],
            default_priority=priority,
            row_order=np.arange(200),
        )
        setting = {"prevalence_bps": 1000}
    path = tmp_path / "plan.npz"
    np.savez(path, **plan)
    config = {
        "datasets": {task: ["sample"]},
        "training": dict(max_epochs=2, batch_size=32, early_stopping_patience=1),
    }
    monkeypatch.setattr(runner, "_curve_config", lambda *args: config)
    monkeypatch.setattr(runner, "find_processed_dir", lambda *args: tmp_path)
    monkeypatch.delenv("TABPFN_CURVE_IMAGE_SHA256", raising=False)
    method = "LogReg" if task == "pd" else "LinearRegression"
    store = runner.run_curve_point(path, method, 1, output_root=tmp_path, **setting)
    assert store.name == DATABASE and list(store.parent.iterdir()) == [store]
    expected = verify_database(store)
    assert len(expected) == 1
    metadata, pred = read_fit(store, next(iter(expected)))
    assert len(pred) == metadata["test_rows"] and metadata["validation_rows"] == 0
    monkeypatch.setattr(
        runner, "_prepare", lambda *args: pytest.fail("A completed fit was repeated")
    )
    assert runner.run_curve_point(path, method, 1, output_root=tmp_path, **setting) == store
    assert verify_database(store) == expected


def test_only_sealed_analysis_copies_can_share_a_file(tmp_path):
    store = tmp_path / DATABASE
    save_fit(store, *_fit(1))
    other = tmp_path / "snapshot.sqlite3"
    other.hardlink_to(store)
    with pytest.raises(ValueError, match="physical path"):
        save_fit(store, *_fit(2))
    with pytest.raises(ValueError, match="physical path"):
        verify_database(other)
    try:
        store.chmod(0o444)
        assert len(verify_database(other)) == 1
        with pytest.raises(ValueError, match="physical path"):
            save_fit(other, *_fit(2))
    finally:
        store.chmod(0o600)


@pytest.mark.skipif(os.name != "nt", reason="Windows Drive staging links")
def test_drive_link_allows_only_a_protected_read(tmp_path):
    store = tmp_path / "project" / DATABASE
    save_fit(store, *_fit(1))
    expected = verify_database(store)
    alias = tmp_path / ".tmp.driveupload" / "12345"
    alias.parent.mkdir()
    alias.hardlink_to(store)

    assert verify_database(store) == expected
    with database(store) as db:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM fits")
        for path in (store, alias):
            with pytest.raises(PermissionError), path.open("r+b"):
                pytest.fail("A concurrent writer acquired the file")
    with pytest.raises(ValueError, match="physical path"):
        save_fit(store, *_fit(2))
    with pytest.raises(ValueError, match="physical path"):
        verify_database(alias)
    for path in (store, alias):
        for suffix in ("-journal", "-wal", "-shm"):
            sidecar = path.with_name(path.name + suffix)
            sidecar.touch()
            with pytest.raises(ValueError, match="physical path"):
                verify_database(store)
            sidecar.unlink()
    alias.unlink()
    save_fit(store, *_fit(2))
    assert len(verify_database(store)) == 2


def test_new_draw_invalidates_analysis_cache(tmp_path):
    group = tmp_path / "experiment2/results/fixed_context/pd/sample/example"
    group.mkdir(parents=True)
    store = group / DATABASE
    save_fit(store, *_fit(1))
    first, bad = curve_observations("fixed_context", "pd", root=tmp_path)
    assert len(first) == 1 and not bad
    save_fit(store, *_fit(2))
    next_rows, bad = curve_observations("fixed_context", "pd", root=tmp_path)
    assert set(next_rows.draw) == {1, 2} and not bad
    without_cache, _ = curve_observations("fixed_context", "pd", root=tmp_path, use_cache=False)
    pd.testing.assert_frame_equal(next_rows, without_cache)
