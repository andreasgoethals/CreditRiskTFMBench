"""Pairing and provenance checks for the response-letter diagnostics."""

import json

import numpy as np
import pandas as pd
import pytest

from src.utils import vehicle_context as vc
from src.utils.hmeq_audit import ablation_labels
from src.visualizations import pd_diagnostics as pd_checks


def test_simulation_needs_only_predictors_and_excludes_the_pilot(tmp_path, monkeypatch):
    x = np.random.default_rng(98).normal(size=(vc.PILOT_SIZE + 2048, 9))
    x[::5, 1] = np.nan
    x[:, 2] = 4
    np.save(tmp_path / "N.npy", x)  # Deliberately omit the real outcomes.
    monkeypatch.setattr(vc, "find_processed_dir", lambda task, slug: tmp_path)
    n, c, labels, info = vc.task_inputs(control=True)
    order = np.random.default_rng(vc.SIMULATION_SEED).permutation(len(x))
    np.testing.assert_array_equal(n, x[order[vc.PILOT_SIZE :]])
    assert c is None and info["dataset"] == "PropLGD1"
    assert set(info["data_sha256"]) == {"N.npy"}
    assert labels.shape == (2048,) and set(labels) == {0, 1}
    again = vc.task_inputs(control=True)
    assert again[-1] == info
    np.testing.assert_array_equal(again[2], labels)
    # Changing a retained row must not rescale the task or change any other label.
    x[order[-1]] = 100
    np.testing.assert_array_equal(vc.simulated_task(x)[1][:-1], labels[:-1])


def test_simulation_rejects_an_uninformative_pilot():
    with pytest.raises(ValueError, match="variation"):
        vc.simulated_task(np.ones((vc.PILOT_SIZE + 10, 4)))


def test_paired_contexts_share_both_the_test_set_and_the_same_extra_labels():
    y = np.arange(8000) % 4 == 0
    tr, va, te = np.split(np.arange(len(y)), [5000, 6250])
    draws = list(vc.panels(tr, va, te, y, 43))
    assert tuple(row[0] for row in draws) == (32, 128, 512, 1024)
    previous = np.empty(0, dtype=int)
    for n, support, extra, val, test in draws:
        assert (len(support), len(extra), len(val), len(test)) == (n, 96, 128, 1024)
        assert np.isin(np.r_[support, extra], tr).all()
        assert np.isin(val, va).all() and np.isin(test, te).all()
        assert not np.intersect1d(support, extra).size
        np.testing.assert_array_equal(support[: len(previous)], previous)
        for actual, fixed in zip((extra, val, test), draws[0][2:], strict=True):
            np.testing.assert_array_equal(actual, fixed)
        previous = support


@pytest.mark.parametrize(
    ("key", "changed"),
    [
        ("method", "tabpfn_real"),
        ("bonus", True),
        ("support", [2, 1]),
        ("validation", [1]),
        ("test", [5, 4]),
        ("y", [1, 0]),
        ("prob", [0.2, np.nan]),
        ("prob", [0.2, 1.1]),
        ("auc", 0.8),
    ],
)
def test_checked_auc_rejects_mismatched_results(tmp_path, key, changed):
    inputs = dict(
        fold=1, size=2, method="tabpfn_v2", bonus=False, support=[1, 2], validation=[3], test=[4, 5]
    )
    labels = np.array([0, 1])
    record = dict(**inputs, y=labels, prob=[0.1, 0.9], auc=1.0)
    path = tmp_path / "run.npz"
    np.savez(path, **record)
    assert vc.checked_auc(path, **inputs, targets=labels) == 1
    record[key] = changed
    np.savez(path, **record)
    with pytest.raises(ValueError):
        vc.checked_auc(path, **inputs, targets=labels)


def test_shuffle_preserves_each_split_and_leaves_test_order_untouched():
    labels = {key: np.arange(n) % 2 for key, n in (("train", 100), ("val", 60), ("test", 40))}
    original = {key: x.copy() for key, x in labels.items()}
    shuffled = ablation_labels(labels, 2, shuffle=True)
    repeat = ablation_labels(labels, 2, shuffle=True)
    assert ablation_labels(labels, 2, shuffle=False) is labels
    for key in ("train", "val", "test"):
        np.testing.assert_array_equal(labels[key], original[key])
        np.testing.assert_array_equal(shuffled[key], repeat[key])
        np.testing.assert_array_equal(np.sort(shuffled[key]), np.sort(labels[key]))
        assert np.array_equal(shuffled[key], labels[key]) == (key == "test")


@pytest.mark.parametrize(
    "method, display", [("tabpfn_v3", "TabPFN-3"), ("tabpfn_v3_5", "TabPFN-3.5")]
)
def test_hmeq_refits_verify_the_checkpoint_and_rows(tmp_path, method, display):
    dest = tmp_path / "protocol.json"
    dest.write_text(json.dumps({"method": method, "shuffle": {}}))
    for k in range(1, 6):
        for variant in ["all", "without_debtinc", "shuffled"]:
            record = dict(fold=k, variant=variant, test=[1, 2], y=[0, 1], prob=[0.1, 0.9], auc=1.0)
            path = tmp_path / f"{k}-{variant}.npz"
            np.savez(path, **record)
    frame = pd_checks.add_hmeq_ablation(pd.DataFrame(), tmp_path)
    assert len(frame) == 15
    assert frame.model.str.startswith(f"{display} refit: ").all()
    assert frame.model.str.endswith("shuffled labels").sum() == 5
    np.savez(path, **dict(record, test=[2, 1]))
    with pytest.raises(ValueError, match="test panels differ"):
        pd_checks.add_hmeq_ablation(pd.DataFrame(), tmp_path)


def test_hmeq_chart_keeps_low_shuffles_and_near_perfect_scores_visible(monkeypatch):
    seen = []

    def inspect(fig, _out, _name):
        try:
            baseline, refits = fig.axes
            assert baseline.get_xlim()[0] < 0.368
            assert "0.9996" in [x.get_text() for x in baseline.texts]
            assert "TabPFN-3 refitted" in refits.get_title(loc="left")
            seen.append(True)
        finally:
            pd_checks.plt.close(fig)

    records = [
        {"model": method, "auc": score}
        for method, scores in [
            ("tabpfn_v3_5", [0.9996] * 5),
            ("TabPFN-3 refit: all features", [0.9986] * 5),
            ("TabPFN-3 refit: shuffled labels", [0.368, 0.4, 0.41, 0.46, 0.57]),
        ]
        for score in scores
    ]
    monkeypatch.setattr(pd_checks, "_save", inspect)
    pd_checks.plot_hmeq(pd.DataFrame(records), None)
    assert seen
