"""Method interface and independent scoring for reviewed CreditArena submissions.

Only trusted implementations may run in this process. A restricted deployment
must isolate the worker at the operating-system level as well.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np


@contextmanager
def load_method(path: Path, *, expected_sha256: str | None = None):
    """Import a trusted local file and restore the caller's import path afterwards."""
    path = path.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("creditarena_submission", path)
    if path.suffix != ".py" or spec is None or spec.loader is None:
        raise ValueError("Provide a Python source file")
    # A same-size edit within one second can leave a valid-looking .pyc.
    # Always execute the source bytes that were checked for this evaluation.
    source = path.read_bytes()
    if expected_sha256 is not None and sha256(source).hexdigest() != expected_sha256:
        raise ValueError("The adapter changed before evaluation")
    code = compile(source, str(path), "exec", dont_inherit=True)
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path.copy()
    previous = sys.modules.get(spec.name)
    try:
        sys.path.insert(0, str(path.parent))
        sys.modules[spec.name] = module
        exec(code, module.__dict__)
        factory = getattr(module, "CreditArenaMethod", None)
        if not callable(factory):
            raise ValueError("Define a CreditArenaMethod class")
        yield factory
    finally:
        sys.path[:] = original_path
        if previous is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous


def prepared_folds(task, dataset, split):
    """Use the same split and preprocessing as the registered TALENT adapters."""
    import pandas as pd

    from src.data.data_feeder import DataFeeder
    from src.utils.paths import find_processed_dir

    if find_processed_dir(task, dataset) is None:
        raise FileNotFoundError(f"Prepare {dataset} first")
    feeder = DataFeeder(task=task, dataset=dataset, **split)
    for (numeric, categorical, labels), _ in feeder.prepare().values():
        parts = {}
        for part in ("train", "val", "test"):
            columns = {}
            if numeric is not None:
                columns.update({f"num_{i}": col for i, col in enumerate(numeric[part].T)})
            if categorical is not None:
                columns.update(
                    {f"cat_{i}": pd.Categorical(col) for i, col in enumerate(categorical[part].T)}
                )
            parts[part] = (pd.DataFrame(columns), np.asarray(labels[part]).ravel())
        yield parts


def predictions(model, task, features):
    """Require one finite value per row. The adapter is responsible for alignment."""
    name = {"pd": "predict_proba", "lgd": "predict"}[task]
    predict = getattr(model, name, None)
    if not callable(predict):
        raise ValueError(
            f"{task}: implement {name}(X). For a single-task adapter, "
            "select its supported task with --task pd or --task lgd."
        )
    size = len(features)
    output = predict(features)
    values = np.asarray(output)
    if values.shape != (size,) or values.dtype.kind not in "iuf":
        hint = ""
        if task == "pd" and values.shape == (size, 2):
            hint = " Return only the probability for class 1, for example predict_proba(X)[:, 1]."
        elif size == 1 and values.ndim == 0:
            hint = " Keep a one-element vector for a single row."
        raise ValueError(
            f"{task}: {name}(X) must return a numeric vector of shape ({size},), "
            f"got {values.shape} with dtype {values.dtype}." + hint
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{task}: predictions contain NaN or infinity")
    if task == "pd" and ((values < 0) | (values > 1)).any():
        raise ValueError("pd: return positive-class probabilities in [0, 1]")
    return values.astype(float, copy=True)


def run_fold(
    factory,
    task,
    train,
    validation,
    test_features,
    *,
    seed,
    device,
    params=None,
    check_single=False,
    timings=None,
):
    """Run one adapter with training and validation labels and unlabeled test features."""
    model = factory(task=task, seed=seed, device=device, params=dict(params or {}))
    if not callable(getattr(model, "fit", None)):
        raise ValueError("Implement fit(X_train, y_train, X_val, y_val)")
    x_train, y_train = train
    x_val, y_val = validation

    def call(phase, fn, *args):
        if timings is None:
            return fn(*args)
        from TALENT.benchmark.measurement import elapsed_call

        value, timings[phase] = elapsed_call(phase, device, fn, *args)
        return value

    call("fit_seconds", model.fit, x_train.copy(), y_train.copy(), x_val.copy(), y_val.copy())
    validation_scores = call("validation_predict_seconds", predictions, model, task, x_val.copy())
    estimates = call("predict_seconds", predictions, model, task, test_features.copy())
    if check_single:
        # Only the preflight probes invariance. Never score or time these predictions.
        single = predictions(model, task, test_features.iloc[:1].copy())
        reversed_rows = test_features.iloc[::-1].reset_index(drop=True)
        reversed_scores = predictions(model, task, reversed_rows)
        if not np.allclose(reversed_scores[::-1], estimates, atol=1e-3):
            warnings.warn(
                f"{task}: predictions changed when rows were reversed. Check output order "
                "and whether prediction is stochastic.",
                stacklevel=2,
            )
        if not np.allclose(single, estimates[:1], atol=1e-3):
            warnings.warn(
                f"{task}: the first prediction changed when scored alone. Check whether "
                "prediction depends on batch composition or randomness.",
                stacklevel=2,
            )
    return validation_scores, estimates


def score_predictions(task, validation_targets, validation, targets, estimates):
    """Score held-out predictions inside the evaluator after the method returns."""
    from src.methods.method_metrics import calculate_lgd_metrics, calculate_pd_metrics

    if task == "lgd":
        return calculate_lgd_metrics(targets, np.clip(estimates, 0, 1))
    if task != "pd":
        raise ValueError(f"Unknown task: {task}")

    from sklearn.metrics import log_loss
    from TALENT.model.lib.calibration import brier_score, expected_calibration_error
    from TALENT.model.lib.threshold import tune_threshold

    from src.methods.cost_metrics import cost_sensitive_summary

    threshold, _ = tune_threshold(validation_targets, validation)
    proba = np.column_stack([1 - estimates, estimates])
    scores = calculate_pd_metrics(
        targets,
        proba,
        (estimates >= threshold).astype(int),
        threshold=threshold,
        talent_metrics={
            "Brier": brier_score(targets, proba),
            "ECE": expected_calibration_error(targets, proba),
            "LogLoss": log_loss(targets, proba, labels=[0, 1]),
        },
    )
    scores.update(cost_sensitive_summary(targets, proba))
    return scores
