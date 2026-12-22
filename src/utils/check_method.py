"""Check a local CSV or run CreditArena Experiment 0. Only run trusted Python adapters."""

from __future__ import annotations

import argparse
import csv
import re
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from src.methods.contributor import load_method, prepared_folds, run_fold, score_predictions
from src.utils.config_reader import load_config


def example_data(task: str):
    """Two deterministic, artificial portfolios with missing and categorical features."""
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
    frame = pd.DataFrame(
        {"income": income, "utilization": utilization, "product": pd.Categorical(product)}
    )
    frame.loc[::13, "income"] = np.nan
    frame.loc[::19, "product"] = np.nan
    return frame, target


def read_dataset(path: Path, target: str, task: str):
    """Validate a proposed CSV before separating its outcome and predictors."""
    # pandas can pad a truncated row with NaNs. Check record boundaries
    # first so an omitted delimiter cannot shift values between columns.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        try:
            records = csv.reader(stream, strict=True)
            header = next(records, [])
            names = [name.strip() for name in header]
            if (
                not names
                or not all(names)
                or len(set(names)) != len(header)
                or any("\x00" in name for name in header)
            ):
                raise ValueError("CSV column names must be distinct and nonempty")
            if len(header) < 2:
                raise ValueError(
                    "Use a comma-separated CSV with a target and at least one predictor"
                )
            if target not in header:
                raise ValueError(
                    "Match --target to the CSV header exactly, including case and spaces"
                )
            for row in records:
                if not row:
                    continue
                if len(row) != len(header) or any("\x00" in cell for cell in row):
                    raise ValueError(
                        f"Check CSV fields at line {records.line_num}. "
                        "Use an empty field for a missing value and keep all delimiters."
                    )
        except csv.Error as exc:
            raise ValueError(f"Check CSV quoting at line {records.line_num}") from exc
        stream.seek(0)
        frame = pd.read_csv(stream)
    if list(frame.columns) != header or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("The parsed fields do not match the CSV header")
    y = pd.to_numeric(frame.pop(target), errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(y).all() or len(np.unique(y)) < 2:
        raise ValueError("The target must be finite, numeric and nonconstant")
    if task == "pd":
        if not np.isin(y, (0, 1)).all():
            raise ValueError("PD outcomes must be 0 or 1")
        y = y.astype(int)
    elif task != "lgd" or not np.all((y >= 0) & (y <= 1)):
        raise ValueError("Use task pd or lgd, with LGD outcomes in [0, 1]")
    for name in frame:
        column = frame[name]
        if not pd.api.types.is_numeric_dtype(column):
            column = column.mask(column.astype("string").str.fullmatch(r"\s*", na=False))
            # Blank fields can cause pandas to infer a numeric column as text.
            try:
                column = pd.to_numeric(column)
            except (TypeError, ValueError):
                column = column.astype("category")
            frame[name] = column
        if column.isna().all():
            raise ValueError("Remove predictors with no observed values")
        if pd.api.types.is_numeric_dtype(column) and np.isinf(column).any():
            raise ValueError("Predictors cannot contain infinite values")
        if column.hasnans:
            continue
        if pd.api.types.is_numeric_dtype(column):
            values = column.to_numpy()
            if np.array_equal(values, y):
                raise ValueError("A predictor duplicates the target")
            if np.allclose(values, 1 - y, rtol=0, atol=1e-12):
                raise ValueError("A predictor equals one minus the target")
        if task == "pd" and column.nunique() == 2:
            # A two-valued status can be a relabeled outcome. This test is
            # inconclusive on two rows, where any distinct values separate them.
            groups = (column == column.iloc[0]).to_numpy()
            if len(y) > 2 and np.array_equal(groups, y == y[0]):
                raise ValueError("A two-valued predictor perfectly separates the PD outcomes")
    return frame, y


def _local_folds(task, data, settings):
    from src.data.data_feeder import DataFeeder

    frame, y = data
    feeder = DataFeeder(task=task, dataset="local", **settings)
    sample = feeder._nested_subsample_indices(
        y,
        settings["row_limit"],
        seed=settings["seed"],
        stratify=task == "pd",
    )
    frame, y = frame.iloc[sample], y[sample]
    # A valid portfolio can have too few defaults in the capped sample. Do
    # not resample or alter the split just to make the smoke test pass.
    limit = settings["row_limit"]
    hint = f"Too few examples for {task.upper()} folds in the sample of up to {limit} rows. "
    if task == "pd":
        hint += "Each split needs both defaults and non-defaults. "
    hint += "Use --validate-only to check the full CSV without fitting a model."
    if task == "pd" and np.unique(y, return_counts=True)[1].min() < settings["cv_splits"]:
        raise ValueError(hint)
    try:
        folds = list(feeder._iter_fold_indices(y))
    except ValueError as exc:
        raise ValueError(hint) from exc
    for train, val, test in folds:
        yield {
            part: (frame.iloc[rows].reset_index(drop=True), y[rows])
            for part, rows in (("train", train), ("val", val), ("test", test))
        }


def check_method(
    factory, task, device="cpu", *, data=None, prepared=False, prepared_dataset=None, score=False
):
    """Check a fresh method on each fold. Test labels stay with the evaluator."""
    if prepared_dataset is not None and (
        prepared or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", prepared_dataset)
    ):
        raise ValueError("Choose one prepared dataset by identifier, without a path")
    if task not in ("pd", "lgd") or (data is not None and (prepared or prepared_dataset)):
        raise ValueError("Select one task and one data source per check")
    if score:
        try:
            from TALENT import benchmark  # noqa: F401

            if task == "pd":
                from TALENT.model.lib.calibration import (  # noqa: F401
                    brier_score,
                    expected_calibration_error,
                )
                from TALENT.model.lib.threshold import tune_threshold  # noqa: F401
        except ImportError as exc:
            raise ValueError(
                "Scoring needs the full installation (see README.md). "
                "Omit --score for an interface check."
            ) from exc
    config = load_config("Experiment0")
    split = config["split"]
    if prepared or prepared_dataset:
        dataset = prepared_dataset or next(iter(config["datasets"][task]))
        folds = prepared_folds(task, dataset, split)
    else:
        folds = _local_folds(task, data if data is not None else example_data(task), split)

    results = []
    for number, parts in enumerate(folds, 1):
        y_train = parts["train"][1]
        y_val = parts["val"][1]
        test, y_test = parts["test"]
        hint = " Use --validate-only to check just the CSV." if data is not None else ""
        if task == "pd" and any(len(np.unique(y)) != 2 for _, y in parts.values()):
            raise ValueError("Both classes must occur in every PD split." + hint)
        if task == "lgd" and len(np.unique(y_test)) < 2:
            raise ValueError("Each test fold needs varying LGD outcomes to measure R²." + hint)
        for frame, _ in parts.values():
            for col in frame.select_dtypes(include="category"):
                frame[col] = frame[col].cat.remove_unused_categories()
        validation, estimates = run_fold(
            factory,
            task,
            parts["train"],
            parts["val"],
            test,
            seed=split["seed"],
            device=device,
            check_single=True,
        )
        record = {
            "task": task.upper(),
            "fold": number,
            "train": len(y_train),
            "validation": len(y_val),
            "test": len(y_test),
        }
        if score:
            scores = score_predictions(task, y_val, validation, y_test, estimates)
            for metric in ("AUC" if task == "pd" else "R2", "CalibrationBias"):
                if not np.isfinite(scores[metric]):
                    raise ValueError(f"Undefined {metric} in fold {number}")
            record["metrics"] = scores
        results.append(record)
    if len(results) != split["cv_splits"]:
        raise ValueError("Incomplete preflight fold coverage")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method",
        nargs="?",
        type=Path,
        help="Trusted Python adapter. Defaults to the example random forest.",
    )
    parser.add_argument(
        "--task",
        choices=("pd", "lgd", "both"),
        default="both",
        help="Defaults to both tasks. Choose pd or lgd for a CSV or single-task adapter.",
    )
    parser.add_argument("--device", default="cpu")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, help="Local CSV with named columns")
    source.add_argument("--prepared", action="store_true", help="Use prepared benchmark inputs")
    source.add_argument(
        "--prepared-dataset", help="Check a specific prepared dataset ID with --task pd or lgd"
    )
    source.add_argument(
        "--release-root", type=Path, help="Verify a complete private release instead"
    )
    parser.add_argument("--version", help="Release version, e.g. v1")
    parser.add_argument("--target", help="Outcome column of the local CSV")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check all rows of a local CSV without loading an adapter or splitting the data.",
    )
    parser.add_argument(
        "--score", action="store_true", help="Also test benchmark metrics (requires TALENT)"
    )
    args = parser.parse_args(argv)
    if args.prepared_dataset is not None and (not args.prepared_dataset or args.task == "both"):
        parser.error("--prepared-dataset requires an identifier and one task")
    if args.validate_only and (not args.dataset or args.method or args.score):
        parser.error("--validate-only requires a local --dataset without an adapter or --score")
    if args.release_root:
        if args.method or args.target or args.task != "both" or args.score or not args.version:
            parser.error("Use --release-root with --version to verify all methods and both tasks")
        from src.utils.releases import verify_release

        pairs = verify_release(args.release_root, args.version)
        print(f"Verified {pairs} dataset-method pairs for {args.version}.")
        return
    if args.version:
        parser.error("--version requires --release-root")
    if bool(args.dataset) != bool(args.target) or (args.dataset and args.task == "both"):
        parser.error("A local CSV requires --dataset FILE --target COLUMN and --task pd or lgd")
    example = Path(__file__).resolve().parents[2] / "examples/creditarena/method.py"
    adapter = (args.method or example).resolve()
    try:
        data = read_dataset(args.dataset, args.target, args.task) if args.dataset else None
        if args.validate_only:
            direction = (
                "Confirm that 1 means default and 0 means no default."
                if args.task == "pd"
                else "Confirm that 1 means total loss and 0 means no loss."
            )
            print(
                f"{args.task.upper()} CSV passed input checks. "
                f"No folds or scores were computed. {direction}"
            )
            return
        with load_method(adapter) as factory:
            for task in ("pd", "lgd") if args.task == "both" else (args.task,):
                results = check_method(
                    factory,
                    task,
                    args.device,
                    data=data,
                    prepared=args.prepared,
                    prepared_dataset=args.prepared_dataset,
                    score=args.score,
                )
                print(
                    f"{task.upper()} passed {len(results)} folds with validation, test and "
                    "single-row predictions." + (" Scoring passed." if args.score else "")
                )
    except SyntaxError as error:
        parser.error(
            f"Check Python syntax at line {error.lineno} of the adapter or an imported file"
        )
    except Exception as error:
        # Estimators often quote the offending input value in their messages.
        lines = [
            line
            for frame, line in traceback.walk_tb(error.__traceback__)
            if frame.f_code.co_filename == str(adapter)
        ]
        if lines and (args.dataset or args.prepared or args.prepared_dataset):
            parser.error(
                f"{type(error).__name__} in the adapter at line {lines[-1]}. "
                "Reproduce with the built-in synthetic data for details."
            )
        if lines:
            raise
        if isinstance(error, (ValueError, OSError, ImportError, TypeError)):
            parser.error(str(error))
        raise


if __name__ == "__main__":
    main()
