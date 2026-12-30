"""Smoke tests: minimal end-to-end runs on synthetic data.

Invoke just the smoke tests with::

    pytest -m smoke
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = [pytest.mark.smoke]


# CPU methods exercise the TALENT adapter without downloading weights.
_SMOKE_METHODS_PD = ["LogReg", "RandomForest", "knn", "xgboost"]
_SMOKE_METHODS_LGD = ["LinearRegression", "RandomForest", "knn", "xgboost"]


def _make_tiny_dataset_dir(tmp_path, task: str, N, C, y):
    """Write a TALENT-format dataset directory under tmp_path."""
    import json

    dataset_dir = tmp_path / "data" / "synthetic"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    # 60/20/20 split
    n = len(y)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    for split, sl in (("train", slice(0, i1)), ("val", slice(i1, i2)), ("test", slice(i2, n))):
        if N is not None:
            np.save(dataset_dir / f"N_{split}.npy", N[sl])
        if C is not None:
            np.save(dataset_dir / f"C_{split}.npy", C[sl])
        np.save(dataset_dir / f"y_{split}.npy", y[sl])
    info = {
        "task_type": "binclass" if task == "pd" else "regression",
        "n_num_features": int(N.shape[1]) if N is not None else 0,
        "n_cat_features": int(C.shape[1]) if C is not None else 0,
    }
    (dataset_dir / "info.json").write_text(json.dumps(info))
    return dataset_dir.parent


@pytest.mark.parametrize("method", _SMOKE_METHODS_PD)
def test_smoke_pd_method(method, tiny_pd_dataset, tmp_path):
    """Every cheap PD method must complete one fold without crashing."""
    pytest.importorskip("TALENT")
    N, C, y, _idx = tiny_pd_dataset

    # Build the train/val/test data the way TALENT expects.
    n = len(y)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    N_data = {"train": N[:i1].astype(float), "val": N[i1:i2].astype(float)}
    N_test = {"test": N[i2:].astype(float)}
    C_data = {"train": C[:i1].astype(str), "val": C[i1:i2].astype(str)}
    C_test = {"test": C[i2:].astype(str)}
    y_data = {"train": y[:i1], "val": y[i1:i2]}
    y_test = {"test": y[i2:]}
    info = {"task_type": "binclass", "n_num_features": 4, "n_cat_features": 2}

    from TALENT.model.lib.threshold import tune_threshold

    from src.methods.method_runner import _run_one_fold

    result = _run_one_fold(
        1,
        (N_data, C_data, y_data),
        (N_test, C_test, y_test),
        info,
        method=method,
        dataset="synthetic",
        task="pd",
        is_regression=False,
        seed=42,
        tune=False,
        n_trials=2,
        max_epoch=2,
        batch_size=64,
        early_stopping=True,
        early_stopping_patience=1,
        evaluate_option="best-val",
        user_overrides={},
        checkpoint_dir=tmp_path / "ckpt",
    )
    assert result.y_prob.shape == (len(y_test["test"]), 2)
    assert result.val_y_prob.shape == (len(y_data["val"]), 2)
    np.testing.assert_array_equal(result.val_y_true, y_data["val"])
    # The benchmark selects the F1 threshold on validation, even without HPO.
    expected, _ = tune_threshold(y_data["val"], result.val_y_prob, metric="f1")
    assert result.threshold == pytest.approx(expected)
    assert result.metrics["Optimal_Threshold"] == pytest.approx(expected)
    np.testing.assert_array_equal(result.y_pred, result.y_prob[:, 1] >= expected)


@pytest.mark.parametrize("method", _SMOKE_METHODS_LGD)
def test_smoke_lgd_method(method, tiny_lgd_dataset, tmp_path):
    """Every cheap LGD method must complete one fold without crashing."""
    pytest.importorskip("TALENT")
    N, C, y = tiny_lgd_dataset

    n = len(y)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    N_data = {"train": N[:i1].astype(float), "val": N[i1:i2].astype(float)}
    N_test = {"test": N[i2:].astype(float)}
    C_data = {"train": C[:i1].astype(str), "val": C[i1:i2].astype(str)}
    C_test = {"test": C[i2:].astype(str)}
    y_data = {"train": y[:i1], "val": y[i1:i2]}
    y_test = {"test": y[i2:]}
    info = {"task_type": "regression", "n_num_features": 4, "n_cat_features": 2}

    import TALENT
    result = TALENT.run(
        method,
        (N_data, C_data, y_data),
        (N_test, C_test, y_test),
        info,
        save_path=str(tmp_path / "ckpt"),
    )
    assert result.predictions is not None
    # No predict_proba for regression
    assert result.predict_proba is None
    assert result.threshold is None
