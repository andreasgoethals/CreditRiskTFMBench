"""Evaluate a reviewed fixed-setting adapter in an isolated maintainer environment."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from src.methods.contributor import load_method, prepared_folds, run_fold, score_predictions
from src.utils.check_method import check_method
from src.utils.config_reader import load_config
from src.utils.file_hash import file_hash
from src.utils.result_io import save_method


def evaluate(factory, task, dataset, split, device, digest):
    """Keep the holdout labels in the evaluator and use native TALENT phase timers."""
    results = {}
    for number, parts in enumerate(prepared_folds(task, dataset, split), 1):
        timings = {}
        x_test, y_test = parts["test"]
        _, y_val = parts["val"]
        validation, scores = run_fold(
            factory,
            task,
            parts["train"],
            parts["val"],
            x_test,
            seed=split["seed"],
            device=device,
            timings=timings,
        )
        metrics = score_predictions(task, y_val, validation, y_test, scores)
        for key in ("AUC" if task == "pd" else "R2", "CalibrationBias"):
            if not np.isfinite(metrics[key]):
                raise ValueError(f"Undefined {key} in fold {number}")
        fold = {
            "metrics": metrics,
            "y_true": y_test,
            "fit_time": timings["fit_seconds"],
            "predict_time": timings["predict_seconds"],
            "validation_predict_time": timings["validation_predict_seconds"],
            "used_hpo": False,
            "hpo_time": 0.0,
            "device": device,
            "measurements": {
                "seeds": [{**timings, "query_rows": len(y_test), "seed": split["seed"]}]
            },
            "provenance": {"adapter_sha256": digest, "configured_device": device},
        }
        if task == "pd":
            threshold = metrics["Optimal_Threshold"]
            fold.update(
                threshold=threshold,
                y_pred=(scores >= threshold).astype(int),
                y_prob=np.column_stack([1 - scores, scores]),
                val_y_true=y_val,
                val_y_prob=np.column_stack([1 - validation, validation]),
            )
        else:
            fold.update(
                y_pred=np.clip(scores, 0, 1),
                n_clipped_below=int((scores < 0).sum()),
                n_clipped_above=int((scores > 1).sum()),
            )
        results[number] = fold
    if len(results) != split["cv_splits"] or len(results) != 5:
        raise ValueError("A candidate result needs all five official folds")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path, help="Trusted Python source, already reviewed")
    parser.add_argument("--task", choices=("pd", "lgd"), required=True)
    parser.add_argument("--dataset", required=True, help="Enabled Experiment 1 dataset ID")
    parser.add_argument("--name", required=True, help="New method ID")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True, help="New private worker directory")
    args = parser.parse_args(argv)
    config = load_config("Experiment1")
    if not config["datasets"][args.task].get(args.dataset):
        parser.error("Choose an enabled dataset for the selected task")
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", args.name) or "__" in args.name:
        parser.error("Use a lowercase method identifier without double underscores")
    if args.name.casefold() in {m.casefold() for m in config["methods"][args.task]}:
        parser.error("The identifier is already registered")
    if args.output.exists():
        parser.error("Choose a fresh output directory for this evaluation")
    digest = file_hash(args.adapter)
    with load_method(args.adapter) as factory:
        check_method(factory, args.task, args.device, score=True)
        results = evaluate(factory, args.task, args.dataset, config["split"], args.device, digest)
    if file_hash(args.adapter) != digest:
        raise ValueError("The adapter changed during evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    files = save_method(
        results,
        base=args.output,
        experiment="experiment1",
        task=args.task,
        dataset=args.dataset,
        method=args.name,
    )
    print("Private candidate files:", *files)


if __name__ == "__main__":
    main()
