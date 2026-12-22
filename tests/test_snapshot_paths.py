"""Protect dated analysis inputs from accidental writes."""

import pytest

from src.utils import paths


def test_analysis_alias_cannot_select_or_overwrite_a_snapshot(tmp_path, monkeypatch):
    dated = tmp_path / "analysis/20261210-final"
    alias = dated.with_name("current")
    dated.mkdir(parents=True)
    alias.mkdir()
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(paths, "staging_root", lambda: None)
    monkeypatch.setenv("TABPFN_ANALYSIS_ROOT", str(alias))
    with pytest.raises(ValueError, match="dated"):
        paths.analysis_results_root()
    monkeypatch.setenv("TABPFN_ANALYSIS_ROOT", str(dated))
    assert paths.analysis_results_root() == dated
    with pytest.raises(ValueError, match="snapshot"):
        paths.writable_results(dated / "output")
    assert paths.writable_results(tmp_path / "output") == tmp_path / "output"
    monkeypatch.setenv("TABPFN_OUTPUT_ROOT", str(dated))
    with pytest.raises(ValueError, match="snapshot"):
        paths.figure_root()


def test_staged_current_cannot_select_a_moving_target(tmp_path, monkeypatch):
    staging = tmp_path / "stage"
    (staging / "analysis/current").mkdir(parents=True)
    monkeypatch.setattr(paths, "staging_root", lambda: staging)
    monkeypatch.setenv("TABPFN_ANALYSIS_ROOT", str(staging / "analysis/../analysis/current"))
    with pytest.raises(ValueError, match="dated"):
        paths.analysis_results_root()
