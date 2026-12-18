"""Run a contributor's own Python adapter on synthetic Experiment 0 data."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


def example_data(task: str):
    """Two deterministic, entirely artificial portfolios, including missing features."""
    if task not in ("pd", "lgd"):
        raise ValueError(f"Unknown task: {task}")
    rng = np.random.default_rng(42 if task == "pd" else 43)
    n = 256
    income = rng.lognormal(10.5, 0.6, n)
    utilization = rng.beta(2, 3, n)
    product = rng.choice(["loan", "card", "line"], n)
    signal = 3 * utilization - 0.5 * np.log(income / 30000) + 0.6 * (product == "card")
    if task == "pd":
        target = rng.binomial(1, 1 / (1 + np.exp(3.2 - signal)))
    else:
        target = np.clip(0.25 * signal + rng.normal(0, 0.18, n), 0, 1)
    frame = pd.DataFrame({"income": income, "utilization": utilization,
                          "product": pd.Categorical(product)})
    frame.loc[::13, "income"] = np.nan
    frame.loc[::19, "product"] = np.nan
    return frame, target


def predictions(model, task, features):
    """Require one finite prediction in input order for each row."""
    output = model.predict_proba(features) if task == "pd" else model.predict(features)
    values = np.asarray(output)
    if values.shape != (len(features),) or values.dtype.kind not in "iuf":
        raise ValueError(f"{task}: expected a numeric vector of length {len(features)}, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{task}: predictions contain NaN or infinity")
    if task == "pd" and ((values < 0) | (values > 1)).any():
        raise ValueError("pd: return positive-class probabilities in [0, 1]")
    return values


def check_method(factory, task, device="cpu"):
    frame, y = example_data(task)
    splitter = StratifiedKFold if task == "pd" else KFold
    folds = splitter(n_splits=2, shuffle=True, random_state=42).split(frame, y)
    for pool, test in folds:
        train, val = train_test_split(pool, test_size=0.2, random_state=42,
                                      stratify=y[pool] if task == "pd" else None)
        model = factory(task=task, seed=42, device=device, params={})
        model.fit(frame.iloc[train].reset_index(drop=True), y[train],
                  frame.iloc[val].reset_index(drop=True), y[val])
        for rows in (val, test, test[:1]):
            predictions(model, task, frame.iloc[rows].reset_index(drop=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", type=Path, help="Trusted local file defining CreditArenaMethod")
    parser.add_argument("--task", choices=("pd", "lgd", "both"), required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    path = args.method.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("creditarena_submission", path)
    if spec is None or spec.loader is None:
        parser.error("Provide a Python source file.")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for task in (("pd", "lgd") if args.task == "both" else (args.task,)):
        check_method(module.CreditArenaMethod, task, args.device)
        print(f"{task.upper()} passed both synthetic folds (validation, test and single-row prediction).")


if __name__ == "__main__":
    main()
