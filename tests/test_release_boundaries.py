"""Offline release and recovery checks on synthetic results."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.utils import arena, curve_store, fold_recovery
from src.utils.result_io import has_complete_result


def test_recovery_does_not_open_a_sealed_output(tmp_path):
    base = tmp_path / "output"
    (base / "experiment1/releases").mkdir(parents=True)
    plan = tmp_path / "plan.json"
    cell = {"task": "pd", "dataset": "example", "method": "test", "name": "test"}
    plan.write_text(json.dumps({"slots": [[cell]]}))
    with pytest.raises(ValueError, match="immutable"):
        fold_recovery.recover(plan, 0, 1, base, "a" * 40)
    with pytest.raises(ValueError, match="immutable"):
        fold_recovery._publish({}, base, cell, ["test"])
    assert not (base / "experiment1/recovery").exists()
    assert not (base / "experiment1/results").exists()


def test_recovery_receipt_without_tmpdir(tmp_path, monkeypatch):
    receipt = tmp_path / "receipt.json"
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setenv("TABPFN_RESULTS_ROOT", str(tmp_path))
    monkeypatch.setattr(fold_recovery, "recover", lambda *args: {"complete": False})
    monkeypatch.setattr(fold_recovery, "gettempdir", lambda: str(tmp_path / "temp"))
    args = ["recover", "--plan", "plan", "--slot", "0", "--fold", "1"]
    args.extend(["--source-commit", "a" * 40, "--receipt", str(receipt)])
    monkeypatch.setattr(sys, "argv", args)
    fold_recovery.main()
    assert json.loads(receipt.read_bytes())["workspace"] == str(tmp_path)


def test_pd_resume_requires_probabilities(tmp_path):
    cell = tmp_path / "experiment1/pd/sample"
    cell.mkdir(parents=True)
    (cell / "example.json").write_text('{"folds":{"1":{}}}')
    args = {
        "base": tmp_path,
        "experiment": "experiment1",
        "task": "pd",
        "dataset": "sample",
        "method": "example",
        "expected_folds": 1,
        "require_predictions": True,
    }
    dest = cell / "example.npz"
    np.savez(dest, fold_1_y_true=[1], fold_1_y_pred=[1])
    assert not has_complete_result(**args)
    np.savez(dest, fold_1_y_true=[1], fold_1_y_pred=[1], fold_1_y_prob=[0.6])
    assert has_complete_result(**args)
    (tmp_path / "experiment1/releases").mkdir()
    assert not has_complete_result(**args)


def test_immutable_tag_checks_lfs_contents():
    data = b"example"
    digest = hashlib.sha256(data).hexdigest()
    item = SimpleNamespace(rfilename="test", lfs=SimpleNamespace(sha256=digest), blob_id="pointer")

    def inspect(*args, revision, **kwargs):
        assert revision == "v1-parquet"
        return SimpleNamespace(siblings=[item], sha="original")

    api = SimpleNamespace(
        list_repo_refs=lambda *a, **k: SimpleNamespace(
            tags=[SimpleNamespace(name="v1"), SimpleNamespace(name="v1-parquet")]
        ),
        repo_info=inspect,
    )
    assert arena.publish(api, "dataset", {"test": data}, "v1") == "original"
    with pytest.raises(ValueError, match="different contents"):
        arena.publish(api, "dataset", {"test": b"changed"}, "v1")


def test_curve_resume_rejects_missing_predictions_and_null_metrics(tmp_path):
    store = tmp_path / "group/points.sqlite3"
    point = {"identity": "example", "metrics": {"AUC": 0.9}, "test_rows": 1}
    curve_store.save_fit(store, "point", point, np.array([0.3]))
    with curve_store.database(store, write=True) as db:
        db.execute("DELETE FROM predictions")
    with pytest.raises(ValueError, match="Missing"):
        curve_store.completed(store, "point", "example")
    with pytest.raises(ValueError, match="Missing"):
        curve_store.verify_database(store)
    point.update(identity="wrong", metrics={"AUC": None})
    with pytest.raises(ValueError, match="incomplete"):
        curve_store.save_fit(store, "second", point, np.array([0.4]))


def test_manifest_alias_cannot_change_across_datasets(tmp_path):
    from src.utils.releases import _index

    record = {
        "task": "pd",
        "dataset": "first",
        "method": "LogReg",
        "path": "pd/first/logistic-regression/v1",
        "native_fit_predict_timing": False,
        "metrics_sha256": "a" * 64,
        "predictions_sha256": "b" * 64,
    }
    other = dict(record, dataset="second", path="pd/second/catboost/v1")
    with pytest.raises(ValueError, match="alias"):
        _index(tmp_path / "v1.json", dict(version="v1", folds=5, records=[record, other]))


def test_planning_folder_does_not_hide_shard_conflicts(tmp_path):
    from src.utils.result_summary import collect_fold_results

    cell = tmp_path / "experiment2/results/pd/example"
    cell.mkdir(parents=True)
    (tmp_path / "experiment2/manifests/context").mkdir(parents=True)
    for i, score in enumerate([0.5, 0.6]):
        data = {"points": {"model__row50": {"folds": {"1": {"metrics": {"AUC": score}}}}}}
        (cell / f"model__shard_{i}.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Conflicting"):
        collect_fold_results(tmp_path, "experiment2")


def test_remove_refuses_curve_database(tmp_path):
    from src.utils.remove_results import remove_results

    store = tmp_path / "experiment2/results/fixed_context/pd/example/model/points.sqlite3"
    store.parent.mkdir(parents=True)
    store.touch()
    with pytest.raises(ValueError, match="SQLite"):
        remove_results(results_root=tmp_path, methods=["model"])
    assert store.exists()


def test_rank_report_requires_observed_scores_and_positive_ratio_denominator():
    import pandas as pd

    from src.utils.statistical_testing import percent_of_max, statistical_report

    with pytest.raises(ValueError, match="positive"):
        percent_of_max(pd.DataFrame([[-0.1, -0.2]]))
    df = pd.DataFrame(
        {"method": ["a", "b"] * 4, "dataset": list("aabbccdd"), "AUC": [0.7, 0.6] * 4}
    )
    folds = pd.concat([df.assign(fold=i) for i in range(5)], ignore_index=True)
    folds.loc[0, "AUC"] = np.nan
    with pytest.raises(ValueError, match="five complete"):
        statistical_report(df, folds, metric="AUC")
