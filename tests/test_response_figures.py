"""Checks for the paired learning curves and the figures in the response letter."""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.utils import exposure_curves as diagnostic
from src.visualizations.response_figures import exposure_curves, exposure_scores, head_start_gain


def _database(path, scores, manifest="same-plan"):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE fits(metadata TEXT)")
        for (fold, draw, rows), auc in scores.items():
            fit = {"method": path.stem, "task": "pd", "dataset": diagnostic.DATASET,
                   "manifest_sha256": manifest, "outer_fold": fold, "draw": draw,
                   "context_rows": rows, "test_rows": 6000,
                   "metrics": {"AUC": auc}}
            db.execute("INSERT INTO fits VALUES (?)", (json.dumps(fit),))
    db.close()


def test_scores_average_draws_within_folds_and_require_the_full_design(tmp_path):
    plan = [(1, 1, 50), (1, 2, 50), (2, 1, 50), (2, 2, 50)]
    files = {m: tmp_path / f"{m}.sqlite3" for m in ("tabpfn_v2", "tabpfn_real")}
    for shift, path in enumerate(files.values()):
        _database(path, dict(zip(plan, np.array([.5, .7, .6, .6]) + shift / 10, strict=True)))
    curves = exposure_curves(exposure_scores(files, plan))
    np.testing.assert_allclose(curves["tabpfn_v2"].loc[50], [.6, .6])
    np.testing.assert_allclose(curves["tabpfn_real"].loc[50], [.7, .7])
    with pytest.raises(ValueError, match="planned"):
        exposure_scores(files, [*plan, (1, 1, 100)])


def test_head_start_reads_the_gain_from_the_same_curve():
    curve = pd.Series([.60, .64, .66], index=[50, 150, 250])
    gain = head_start_gain(curve, 100)
    assert gain.index.tolist() == [50, 150]
    np.testing.assert_allclose(gain, [.04, .02])


@pytest.mark.parametrize("defect", ["empty", "wrong_model", "wrong_plan", "bad_auc"])
def test_reject_incomplete_or_mismatched_comparisons(tmp_path, defect):
    files = {m: tmp_path / f"{m}.sqlite3" for m in diagnostic.METHODS}
    scores = {(1, 1, 50): .6}
    _database(files["tabpfn_v2"], scores)
    if defect == "wrong_model":
        files["tabpfn_real"] = files["tabpfn_v2"]
    else:
        other = {} if defect == "empty" else {(1, 1, 50): np.nan if defect == "bad_auc" else .7}
        _database(files["tabpfn_real"], other, "other" if defect == "wrong_plan" else "same-plan")
    with pytest.raises(ValueError):
        exposure_scores(files, scores)


def test_response_reader_respects_analysis_root(tmp_path, monkeypatch):
    root = tmp_path / diagnostic.DIAGNOSTIC
    root.mkdir(parents=True)
    monkeypatch.setenv("TABPFN_ANALYSIS_ROOT", str(tmp_path))
    np.savez(root / f"{diagnostic.DATASET}.npz", metadata=json.dumps({"folds": 2}),
             context_sizes=[50, 12000], draws_per_size=[1, 2])
    assert diagnostic.planned_points() == [(1, 1, 50), (2, 1, 50)]
    assert all(p.is_relative_to(root) for p in diagnostic.result_files().values())


@pytest.mark.parametrize("args", [["--part", "-1"], ["--parts", "0"], ["--part", "1"], ["--limit", "-1"]])
def test_worker_rejects_invalid_slices_before_planning(args):
    with pytest.raises(SystemExit) as exc:
        diagnostic.main(args)
    assert exc.value.code == 2
