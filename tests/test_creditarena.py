"""Private release lookup and data-free checks for method authors."""

import json

import numpy as np
import pytest

from src.methods.contributor import predictions
from src.utils.check_method import check_method
from src.utils.config_reader import load_config
from src.utils.file_hash import file_hash
from src.utils.releases import release, result_paths, verify_release
from src.utils.result_io import load_method, save_method
from src.utils.result_summary import collect_fold_results


def write_manifest(root, records, version="v1"):
    path = root / "experiment1/releases" / f"{version}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(version=version, folds=5, records=records)))


@pytest.fixture
def result(tmp_path):
    pair = tmp_path / "worker"
    pair.mkdir(parents=True)
    metrics = pair / "metrics.json"
    predictions_file = pair / "predictions.npz"
    fold = {"fit_time": None, "predict_time": None, "metrics": {"AUC": 0.8, "CalibrationBias": 0.0}}
    metrics.write_text(json.dumps(dict(task="pd", dataset="0008.german", method="catboost__HPO",
                                       folds=dict.fromkeys("12345", fold))))
    np.savez(predictions_file, **{f"fold_{k}_{field}": [0, 1] for k in "12345"
                                 for field in ("y_true", "y_pred", "y_prob")})
    record = dict(task="pd", dataset="0008.german", method="catboost", path="pd/german/catboost/v1",
                  metrics_sha256=file_hash(metrics), predictions_sha256=file_hash(predictions_file),
                  native_fit_predict_timing=False)
    from src.utils.release_store import write_partitions
    from src.utils.releases import Result

    result_pair = Result(metrics, predictions_file, file_hash(metrics), file_hash(predictions_file), False)
    write_partitions(tmp_path / "experiment1/results", [(record, result_pair)])
    write_manifest(tmp_path, [record])
    return record


def test_private_release_roundtrip(tmp_path, result):
    assert verify_release(tmp_path) == 1
    key = dict(base=tmp_path, experiment="Experiment1", task="pd", dataset=result["dataset"], method="catboost")
    assert result_paths(**key)[1].name == "predictions.npz"
    loaded = load_method(**key)
    assert set(loaded) == {1, 2, 3, 4, 5}
    for key_name in ("fit_time", "predict_time", "hpo_time", "validation_predict_time",
                     "parameter_training_time", "fit_role", "device", "measurements",
                     "hpo_config", "provenance"):
        assert loaded[1][key_name] is None
    assert file_hash(result_paths(**key)[0]) == result["metrics_sha256"]
    np.testing.assert_array_equal(loaded[1]["y_prob"], [0, 1])
    assert len(collect_fold_results(tmp_path, "Experiment1")) == 5
    with pytest.raises(ValueError, match="immutable"):
        save_method(loaded, **key)
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(result_paths(**key)[1].database)) as db, db:
        db.execute("UPDATE results SET predictions=x'00'")
    with pytest.raises(ValueError, match="Checksum"):
        verify_release(tmp_path)
    from src.utils.results_checking import audit_experiment
    assert audit_experiment("Experiment1", tmp_path).malformed == [("pd", "0008.german", "catboost__HPO")]


def test_release_carry_forward_and_pin(tmp_path, result):
    key = ("pd", "0008.german", "catboost")
    write_manifest(tmp_path, [result], "v2")
    write_manifest(tmp_path, [dict(result, path="pd/german/catboost/v10")], "v10")
    assert release(tmp_path, "v2")[key] == release(tmp_path)[key]
    assert release(tmp_path, "latest")[key].metrics.parent.name == "v10"
    assert release(tmp_path)[key].metrics.parent.name == "v1"


@pytest.mark.parametrize("bad_path", [
    "../a/b/v1", "pd/../b/v1", "pd/a/b/v4", "lgd/a/b/v1", "pd/a//b/v1", "pd/a/con/v1",
])
def test_invalid_manifest(tmp_path, result, bad_path):
    write_manifest(tmp_path, [dict(result, path=bad_path)])
    with pytest.raises(ValueError):
        release(tmp_path)


def test_release_preflight_plans_each_task_method_once(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from src.utils import cli, slurm_generator

    names = {"pd": ["LogReg", "xgboost", "kumo_tabular_medium"],
             "lgd": ["LinearRegression", "xgboost", "kumo_tabular_small", "tabpfn_v3_5_fast"]}
    records = [
        dict(task=task, dataset=ds, method=m, path=f"{task}/{ds}/{m.lower()}/v1",
             metrics_sha256="0" * 64, predictions_sha256="1" * 64, native_fit_predict_timing=False)
        for task, methods in names.items() for ds in ("first", "second") for m in methods
    ]
    write_manifest(tmp_path, records)
    monkeypatch.setattr(cli, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(slurm_generator, "_REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "configure_quiet_runtime", lambda: None)
    monkeypatch.setattr(cli, "_sbatch", lambda *a, **k: pytest.fail("unexpected submission"))
    for flag in ("TABPFN_HOST_JOB_MANIFEST", "TABPFN_TFM_METHODS", "TABPFN_VSC_PROFILE",
                 "TABPFN_MAX_CELLS_PER_SLOT"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("TABPFN_REVISION", "1")
    monkeypatch.setenv("TABPFN_ANALYSIS_ROOT", str(tmp_path))
    monkeypatch.setenv("TABPFN_RESULTS_ROOT", str(tmp_path / "workers/preflight/output"))
    args = ["experiment", "Experiment0", "--preflight-release", "v1"]
    outcome = CliRunner().invoke(cli.app, args)
    assert outcome.exit_code == 0, (outcome.output, outcome.exception)
    slots = [slot for f in tmp_path.rglob("*_plan.json") for slot in slurm_generator.load_plan(f)]
    assert len(slots) == 7 and all(len(slot) == 1 for slot in slots)
    assert {(p["task"], p["method"]) for p, in slots} == {
        (task, m) for task, methods in names.items() for m in methods
    }
    for p, in slots:
        assert p["row_limit"] == 256
        assert p["dataset"] == ("0001.gmsc" if p["task"] == "pd" else "0007.lgd_lendingclub")
        assert p["tune"] == (p["method"] in cli.HPO_METHODS)

    planned = []
    monkeypatch.setattr(cli, "_run_experiment_vsc", lambda name, cells, *a, **kw: planned.extend(cells))
    assert CliRunner().invoke(cli.app, [*args, "--task", "pd", "--no-submit"]).exit_code == 0
    assert {cell["method"] for cell in planned} == set(names["pd"])
    for bad in ([*args, "--method", "LogReg"], ["experiment", "Experiment1", *args[2:]],
                [*args[:-1], "v999"]):
        assert CliRunner().invoke(cli.app, bad).exit_code != 0
    with pytest.raises(cli.typer.BadParameter, match="Unregistered preflight methods"):
        cli._release_preflight_cells([], "v1", "pd")


def test_public_preflight_does_not_require_private_datasets(monkeypatch):
    from src.data import dataset_inventory
    from src.utils.cli import _build_task_list

    def unexpected(*args):
        raise AssertionError("Should not enumerate private datasets")

    monkeypatch.setattr(dataset_inventory, "datasets_with_min_rows", unexpected)
    cfg = load_config("Experiment0")
    assert cfg["datasets"] == {"pd": {"0001.gmsc": True}, "lgd": {"0007.lgd_lendingclub": True}}
    assert cfg["split"]["cv_splits"] == cfg["tuning"]["n_trials"] == 2
    assert cfg["split"]["row_limit"] == 256
    for name, expected in (("LogReg", ["pd"]), ("LinearRegression", ["lgd"]), ("xgboost", ["pd", "lgd"])):
        assert [c["task"] for c in _build_task_list(cfg, method_filter=name)] == expected


@pytest.mark.parametrize("task", ["pd", "lgd"])
def test_single_task_adapters(task):
    calls = []

    class Adapter:
        def __init__(self, **options):
            assert options["task"] == task

        def fit(self, X_train, y_train, X_val, y_val):
            assert len(X_train) == len(y_train) and len(X_val) == len(y_val)
            assert len(X_train) + len(X_val) == 128
            calls.append(task)

    setattr(Adapter, "predict_proba" if task == "pd" else "predict", lambda self, x: np.full(len(x), 0.2))
    check_method(Adapter, task)
    assert calls == [task, task]


@pytest.mark.parametrize("bad", [[-0.1], [1.01], [np.nan], [np.inf], [[0.1, 0.9]], [], ["0.9"]])
def test_bad_probabilities(bad):
    class BadModel:
        def predict_proba(self, X):
            return bad

    with pytest.raises(ValueError):
        predictions(BadModel(), "pd", [0])


def test_import_new_pair_and_reuse_untouched_pair(tmp_path, result):
    from src.utils.releases import build_release

    key = ("pd", "0008.german", "catboost")
    original = release(tmp_path)[key]
    data = json.loads(original.metrics.read_bytes())
    data["method"] = "new_model__HPO"
    (tmp_path / "worker.json").write_text(json.dumps(data))
    (tmp_path / "worker.npz").write_bytes(original.predictions.read_bytes())
    new = dict(task="pd", dataset="0008.german", method="new_model",
               path="pd/german/new-model/v2", source="worker.json")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(version="v2", folds=5, records=[result, new])))
    manifest = build_release(tmp_path, plan)
    assert b"\r" not in manifest.read_bytes()
    assert verify_release(tmp_path, "v2") == 2
    assert release(tmp_path, "v2")[key].metrics == original.metrics
    assert len(release(tmp_path)) == 1
    assert not (tmp_path / "experiment1/results/pd/german/catboost/v2").exists()
    with pytest.raises(FileExistsError):
        build_release(tmp_path, plan)


def test_failed_build_preserves_previous_release(tmp_path, result):
    from src.utils.releases import build_release

    original = release(tmp_path)[("pd", "0008.german", "catboost")]
    (tmp_path / "worker.json").write_bytes(original.metrics.read_bytes())
    (tmp_path / "worker.npz").write_bytes(original.predictions.read_bytes())
    broken = dict(result, source="worker.json", path="pd/german/catboost/v2", method="different")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(version="v2", folds=5, records=[broken])))
    with pytest.raises(ValueError, match="identity"):
        build_release(tmp_path, plan)
    assert verify_release(tmp_path, "latest") == 1
    assert not (tmp_path / "experiment1/releases/v2.json").exists()
    assert not (tmp_path / "experiment1/results/pd/german/catboost/v2").exists()


def test_rejected_first_plan_leaves_the_worker_tree_writable(tmp_path):
    from src.utils.releases import build_release

    (tmp_path / "experiment1").mkdir()
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(version="v1", folds=5, records=[])))
    with pytest.raises(ValueError):
        build_release(tmp_path, plan)
    assert not (tmp_path / "experiment1/releases").exists()


def test_build_never_replaces_a_concurrently_installed_manifest(tmp_path, result, monkeypatch):
    from src.utils import releases

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(version="v2", folds=5, records=[result])))
    target = tmp_path / "experiment1/releases/v2.json"
    verify = releases._verify

    def install_during_verification(index):
        verify(index)
        target.write_bytes(b"concurrent")

    monkeypatch.setattr(releases, "_verify", install_during_verification)
    with pytest.raises(FileExistsError):
        releases.build_release(tmp_path, plan)
    assert target.read_bytes() == b"concurrent"


def test_verify_rejects_mismatched_test_targets(tmp_path, result):
    original = release(tmp_path)[("pd", "0008.german", "catboost")]
    from src.utils.release_store import write_partitions
    from src.utils.releases import Result

    pair = tmp_path / "other"
    pair.mkdir(parents=True)
    data = json.loads(original.metrics.read_bytes())
    data["method"] = "other"
    (pair / "metrics.json").write_text(json.dumps(data))
    with original.predictions.open("rb") as stream, np.load(stream) as archive:
        arrays = dict(archive)
    arrays["fold_4_y_true"] = [1, 0]
    np.savez(pair / "predictions.npz", **arrays)
    other = dict(result, method="other", path="pd/german/other/v2",
                 metrics_sha256=file_hash(pair / "metrics.json"),
                 predictions_sha256=file_hash(pair / "predictions.npz"))
    record = Result(pair / "metrics.json", pair / "predictions.npz",
                    other["metrics_sha256"], other["predictions_sha256"], False)
    write_partitions(tmp_path / "experiment1/results", [(other, record)])
    write_manifest(tmp_path, [result, other], "v2")
    with pytest.raises(ValueError, match="Inconsistent test targets"):
        verify_release(tmp_path, "v2")


def test_preflight_specific_dataset(monkeypatch):
    from src.utils import check_method as checks

    def prepared(task, dataset, split):
        assert task == "pd" and dataset == "0008.german"
        assert split["row_limit"] == 256 and split["cv_splits"] == 2
        return checks._local_folds(task, checks.example_data(task), split)

    monkeypatch.setattr(checks, "prepared_folds", prepared)
    checks.main(["--prepared-dataset", "0008.german", "--task", "pd"])
    for args in ([], ["--task", "pd", "--prepared"], ["--task", "pd", "--dataset", "private.csv"]):
        with pytest.raises(SystemExit) as exc:
            checks.main(["--prepared-dataset", "0008.german", *args])
        assert exc.value.code != 0
    with pytest.raises(ValueError):
        checks.check_method(None, "pd", prepared_dataset="../private")
