"""Learning curves for TabPFNv2 and Real-TabPFN on Vehicle Loan.

The runs use the rows planned for Experiment 2, so both checkpoints see the same nested
training samples and the same 6,000 test rows per fold. Results stay apart from the
published experiment. TabPFNv2 and Real-TabPFN accept at most 10,000 training rows.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.utils.paths import analysis_results_root, results_root, writable_results

DATASET = "0003.vehicle_loan"
METHODS = ("tabpfn_v2", "tabpfn_real")
ROW_LIMIT = 10_000
DIAGNOSTIC = Path("experiment1/diagnostics/exposure_curves")


def write_plan(source, target):
    """Record the current preprocessing after checking that data and rows are unchanged."""
    from src.data.context_plan import context_plan
    from src.data.curve_partitions import save_row_plan
    from src.methods.method_runner import _fold_inputs
    from src.utils.paths import find_processed_dir

    processed = find_processed_dir("pd", DATASET)
    with np.load(source, allow_pickle=False) as saved:
        meta = json.loads(str(saved["metadata"]))
        inputs = dict(_fold_inputs(processed))
        changed = {k for k in inputs | meta["inputs"] if inputs.get(k) != meta["inputs"].get(k)}
        if any(not name.endswith(".py") for name in changed):
            raise ValueError("The processed data differ from those used in Experiment 2.")
        rows = context_plan(np.load(processed / "y.npy"), "pd", meta["settings"],
                            folds=meta["folds"], seed=meta["seed"])
        if set(rows) != set(saved.files) - {"metadata"} or any(
                not np.array_equal(rows[key], saved[key]) for key in rows):
            raise ValueError("The regenerated rows differ from Experiment 2.")
    return save_row_plan(target, rows, {**meta, "inputs": inputs})


def planned_points(plan_path=None):
    """List every (fold, draw, training size) that both checkpoints can fit."""
    if plan_path is None:
        plan_path = analysis_results_root() / DIAGNOSTIC / f"{DATASET}.npz"
    with np.load(plan_path, allow_pickle=False) as plan:
        folds = json.loads(str(plan["metadata"]))["folds"]
        sizes = zip(plan["context_sizes"].tolist(), plan["draws_per_size"].tolist(), strict=True)
        return [(fold, draw, size) for size, draws in sizes if size <= ROW_LIMIT
                for draw in range(1, draws + 1) for fold in range(1, folds + 1)]


def run(points, *, plan_path, output, methods=METHODS):
    """Fit the points in order. Completed fits are skipped by their saved identity."""
    from src.methods.curve_runner import run_curve_point

    for done, (fold, draw, size) in enumerate(points, 1):
        start = time.perf_counter()
        for method in methods:
            run_curve_point(plan_path, method, fold, draw=draw, context=size, output_root=output)
        print(f"{done}/{len(points)} size {size} draw {draw} fold {fold} "
              f"{time.perf_counter() - start:.1f}s", flush=True)


def result_files(output=None):
    if output is None:
        output = analysis_results_root() / DIAGNOSTIC
    root = Path(output) / "experiment2/results/fixed_context/pd" / DATASET
    return {method: root / method / "points.sqlite3" for method in METHODS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for the diagnostic plan and fits")
    parser.add_argument("--part", type=int, default=0, help="Zero-based worker index")
    parser.add_argument("--parts", type=int, default=1, help="Number of workers")
    parser.add_argument("--limit", type=int, help="Fit only the first points of this part")
    args = parser.parse_args(argv)
    if not 0 <= args.part < args.parts:
        parser.error("require 0 <= --part < --parts")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    output = writable_results(args.output or results_root() / DIAGNOSTIC)
    plan = output / f"{DATASET}.npz"
    if not plan.is_file():
        source = analysis_results_root() / f"experiment2/manifests/context/pd/{DATASET}.npz"
        write_plan(source, plan)
    points = planned_points(plan)[args.part::args.parts][:args.limit]
    run(points, plan_path=plan, output=output)


if __name__ == "__main__":
    main()
