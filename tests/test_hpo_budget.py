"""A tuned benchmark fold is usable only after the full search produces finite scores."""

import optuna
import pytest
from TALENT.model import utils as talent_utils

from src.methods.method_runner import _build_talent_args


def _args(method, path, *, tune=True):
    return _build_talent_args(
        method=method,
        seed=42,
        is_regression=True,
        save_path=path,
        tune=tune,
        n_trials=2,
        max_epoch=2,
        batch_size=64,
        early_stopping=True,
        early_stopping_patience=1,
        evaluate_option="best-val",
        user_overrides={},
    )


@pytest.mark.parametrize("method", ["excelformer", "ptarl", "catboost", "xgboost", "lightgbm"])
def test_tuning_requires_the_full_finite_budget(method, tmp_path):
    args = _args(method, tmp_path)
    assert args.require_complete_trials is True
    assert args.n_trials == 2

    study = optuna.create_study()
    study.add_trial(optuna.trial.create_trial(value=0.25))
    with pytest.raises(RuntimeError, match="1 of 2"):
        talent_utils.completed_trials(study, args)

    study.add_trial(optuna.trial.create_trial(value=0.35))
    assert len(talent_utils.completed_trials(study, args)) == 2


@pytest.mark.parametrize("failed", [True, False], ids=["failed", "nonfinite"])
def test_attempts_do_not_substitute_for_valid_scores(failed, tmp_path):
    args = _args("ptarl", tmp_path)
    study = optuna.create_study()
    study.add_trial(optuna.trial.create_trial(value=0.25))
    if failed:
        trial = optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL)
    else:
        trial = optuna.trial.create_trial(value=float("inf"))
    study.add_trial(trial)
    with pytest.raises(RuntimeError, match="1 of 2"):
        talent_utils.completed_trials(study, args)


def test_historical_runtime_still_accepts_untuned_fits(monkeypatch, tmp_path):
    monkeypatch.delattr(talent_utils, "completed_trials")
    assert _args("catboost", tmp_path, tune=False).tune is False
    with pytest.raises(RuntimeError, match="pinned TALENT"):
        _args("catboost", tmp_path)
