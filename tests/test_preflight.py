"""Exercise the same public preflight that contributors and maintainers run."""

import sys

import numpy as np
import pandas as pd
import pytest

from src.methods.contributor import load_method, run_fold, score_predictions
from src.utils.check_method import check_method, main, read_dataset


def test_example_runs_without_talent_or_private_loaders(monkeypatch, capsys):
    for name in (
        "TALENT",
        "TALENT.benchmark",
        "src.data.dataset_preprocessing",
        "src.data.dataset_registry",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    main([])
    output = capsys.readouterr().out
    assert "PD passed 2 folds" in output and "LGD passed 2 folds" in output


def test_reviewed_adapter_receives_only_predictors_and_cannot_mutate_scoring_inputs(tmp_path):
    module = tmp_path / "adapter.py"
    module.write_text(
        """
import numpy as np

class CreditArenaMethod:
    def __init__(self, *, task, seed, device, params):
        assert (task, seed, device, params) == ('pd', 42, 'cpu', {})
    def fit(self, X_train, y_train, X_val, y_val):
        assert list(X_train) == list(X_val) == ['x']
        y_train[:] = y_val[:] = 0
        X_val['x'] = 1
    def predict_proba(self, X):
        assert list(X) == ['x']
        assert X.index.equals(type(X.index)(len(X)))
        assert (X['x'] == 0).all()
        return np.full(len(X), 0.3)
""",
        encoding="utf-8",
    )
    frame = pd.DataFrame({"x": np.zeros(60)})
    targets = np.tile([0, 1], 30)
    before = sys.path.copy()
    with load_method(module) as factory:
        rows = check_method(factory, "pd", data=(frame, targets), score=True)
    assert sys.path == before
    for row in rows:
        scores = row["metrics"]
        assert scores["AUC"] == 0.5
        assert scores["CalibrationBias"] == pytest.approx(0.2)
        assert scores["Brier"] == pytest.approx(0.29)
        assert scores["Optimal_Threshold"] <= 0.3


def test_import_failure_restores_import_state(tmp_path):
    module = tmp_path / "missing.py"
    module.write_text("invalid_name = 3")
    before = sys.path.copy()
    with pytest.raises(ValueError, match="CreditArenaMethod"), load_method(module):
        pytest.fail("The missing factory must fail during import")
    assert sys.path == before


def test_scoring_uses_validation_threshold_even_if_test_labels_change():
    y = np.array([0, 0, 1, 1])
    validation = np.array([0.05, 0.1, 0.15, 0.2])
    test = np.array([0.13, 0.2, 0.25, 0.5])
    first, second = [score_predictions("pd", y, validation, labels, test) for labels in (y, 1 - y)]
    assert first["Optimal_Threshold"] == second["Optimal_Threshold"]
    assert 0.1 < first["Optimal_Threshold"] <= 0.15
    assert (first["AUC"], second["AUC"]) == (1, 0)


def test_lgd_scores_clipped_predictions():
    scores = score_predictions(
        "lgd", None, None, np.array([0.0, 0.5, 1.0]), np.array([-0.9, 0.5, 2.3])
    )
    assert scores["CalibrationBias"] == scores["RMSE"] == 0
    assert scores["R2"] == 1


def test_invalid_adapter_fails_with_interface_guidance():
    with pytest.raises(ValueError, match="fit"):
        run_fold(lambda **kw: object(), "lgd", None, None, None, seed=42, device="cpu")


@pytest.mark.parametrize("task", ["pd", "lgd"])
def test_local_dataset_is_capped_and_never_appears_in_console(tmp_path, task, capsys):
    data = tmp_path / "proposed.csv"
    x = np.arange(257)
    y = x % 2 if task == "pd" else x / 256
    pd.DataFrame({"x": x, "y": y, "product": "sensitive_value"}).to_csv(data, index=False)
    frame, targets = read_dataset(data, "y", task)
    assert list(frame) == ["x", "product"]
    assert isinstance(frame["product"].dtype, pd.CategoricalDtype)
    np.testing.assert_array_equal(targets, y)
    main(["--task", task, "--dataset", str(data), "--target", "y", "--score"])
    message = capsys.readouterr().out
    assert "Scoring passed." in message and "sensitive_value" not in message
    assert list(tmp_path.iterdir()) == [data]


@pytest.mark.parametrize(
    ("data", "task", "reason"),
    [
        ("a,a,y\n1,0,1", "pd", "distinct"),
        ("x,y\n0,0\n1,1", "pd", "duplicates"),
        ("x,y\n3,0\n4,0.5", "pd", "0 or 1"),
        ("x,y\n3,-0.01\n4,0.5", "lgd", "LGD"),
        ("x,y\n3,0\n4,", "lgd", "finite"),
        ("x,y\ninf,0\n4,1", "pd", "infinite"),
    ],
)
def test_bad_proposed_datasets_are_rejected(tmp_path, data, task, reason):
    path = tmp_path / "data.csv"
    path.write_text(data)
    with pytest.raises(ValueError, match=reason):
        read_dataset(path, "y", task)


def test_explicit_version_and_complete_release_required(monkeypatch, tmp_path, capsys):
    calls = []

    def verify(path, version):
        calls.append((path, version))
        return 2

    monkeypatch.setattr("src.utils.releases.verify_release", verify)
    main(["--release-root", str(tmp_path), "--version", "v2"])
    assert calls == [(tmp_path, "v2")]
    assert "Verified 2" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--release-root", str(tmp_path), "--task", "pd", "--version", "v2"])
    assert len(calls) == 1


@pytest.mark.parametrize("outcome", ["skip", "fail", "missing", "done"])
def test_registered_method_preflight_requires_each_requested_fit(monkeypatch, outcome):
    from typer.testing import CliRunner

    from src.utils import cli

    monkeypatch.delenv("TABPFN_REVISION", raising=False)
    monkeypatch.delenv("TABPFN_TFM_METHODS", raising=False)
    monkeypatch.setattr(cli, "_on_vsc", lambda: False)
    monkeypatch.setattr(cli, "configure_quiet_runtime", lambda: None)
    monkeypatch.setattr(cli, "_summarize_now", lambda *args: None)
    monkeypatch.setattr(
        cli,
        "_preprocess_if_needed",
        lambda cells: {("pd", cells[0]["dataset"])} if outcome == "missing" else set(),
    )
    monkeypatch.setattr(cli, "_run_one_point", lambda *args: outcome)
    result = CliRunner().invoke(cli.app, ["experiment", "Experiment0", "--method", "xgboost"])
    assert result.exit_code == {"done": 0, "missing": 2, "skip": 1, "fail": 1}[outcome], (
        result.output
    )


@pytest.mark.parametrize("task", ["pd", "lgd"])
def test_private_candidate_import(tmp_path, monkeypatch, task):
    import json
    from pathlib import Path

    from src.utils import evaluate_submission
    from src.utils.check_method import _local_folds, example_data
    from src.utils.releases import build_release, verify_release

    def artificial_folds(track, dataset, split):
        assert dataset == "portfolio" and task == track
        return _local_folds(task, example_data(track), {**split, "row_limit": 256})

    monkeypatch.setattr(evaluate_submission, "prepared_folds", artificial_folds)
    config = evaluate_submission.load_config("Experiment1")
    config["datasets"][task] = {"portfolio": True}
    monkeypatch.setattr(evaluate_submission, "load_config", lambda _: config)
    output = tmp_path / "candidate"
    args = [
        str(Path("examples/creditarena/method.py")),
        "--task",
        task,
        "--dataset",
        "portfolio",
        "--name",
        "candidate",
        "--output",
        str(output),
    ]
    evaluate_submission.main(args)
    (source,) = output.rglob("candidate.json")
    payload = json.loads(source.read_text())
    assert payload["n_folds"] == 5
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as arrays:
        for i, fold in payload["folds"].items():
            values = (
                arrays[f"fold_{i}_y_prob"][:, 1] if task == "pd" else arrays[f"fold_{i}_y_pred"]
            )
            assert fold["metrics"]["CalibrationBias"] == pytest.approx(
                (arrays[f"fold_{i}_y_true"] - values).mean()
            )
            assert fold["fit_time"] > 0 and fold["predict_time"] > 0
    plan = {
        "version": "v2",
        "folds": 5,
        "records": [
            {
                "task": task,
                "dataset": "portfolio",
                "method": "candidate",
                "path": f"{task}/portfolio/candidate/v2",
                "source": str(source.relative_to(tmp_path)),
            }
        ],
    }
    spec = tmp_path / "plan.json"
    spec.write_text(json.dumps(plan))
    build_release(tmp_path / "private", spec)
    assert verify_release(tmp_path / "private", "v2") == 1
    with pytest.raises(SystemExit):
        evaluate_submission.main(args)
