"""Verify scheduling without launching live Jupyter kernels or model fits."""

import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils import run_notebooks as runner


def test_all_is_explicit_and_runs_in_the_selected_environment(monkeypatch):
    collected = {}
    monkeypatch.setattr(runner, "_check_nbconvert", lambda py: None)

    def simulate(targets, **options):
        collected.update(options, targets=targets)
        return 0

    monkeypatch.setattr(runner, "run", simulate)
    assert runner.run_all_notebooks(jobs=2) == 0
    assert collected["py"] == Path(sys.executable)
    assert collected["jobs"] == 2
    assert collected["update_notebooks"]
    assert collected["targets"] == runner.discover_notebooks(include_exempt=True)
    opt_in = set(collected["targets"]) - set(runner.discover_notebooks())
    assert {p.stem for p in opt_in} == runner.RUN_SKIP
    assert runner.main(["--all", "--md-only", "--output-only"]) == 0
    assert not collected["update_notebooks"]
    for flag in ("--clear-only", "--allow-errors"):
        assert runner.main(["--all", flag, "--python", sys.executable]) == 0
        assert not collected["update_notebooks"]
    with pytest.raises(SystemExit):
        runner.main(["--all", "--update-notebooks", "--output-only"])
    with pytest.raises(SystemExit):
        runner.main(["--all", "Experiment0"])
    with pytest.raises(SystemExit):
        runner.main(["--list", "--jobs", "-1"])


def test_analysis_only_excludes_training_diagnostics_and_network(capsys):
    assert runner.main(["--analysis-only", "--list"]) == 0
    printed = capsys.readouterr().out
    approved = runner.resolve_targets(sorted(runner.ANALYSIS_ONLY))
    assert {runner._notebook_key(p) for p in approved} == runner.ANALYSIS_ONLY
    assert all(runner._notebook_key(p) in printed for p in approved)
    assert {p.stem for p in runner.discover_notebooks(include_exempt=True) if p not in approved} == {
        "Experiment0", "Individual_Method_Runner", "Experiment1.1-PD",
        "Benchmark_diagnostics", "Response_letter", "Supplement_CreditArena",
    }
    for args in (["--all"], ["general"], ["Experiment1.1-PD"]):
        with pytest.raises(SystemExit):
            runner.main(["--list", "--analysis-only", *args])


def test_auto_budget_respects_memory_and_requested_jobs(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 10, raising=False)
    vm = SimpleNamespace(available=35 * 1024**3)
    monkeypatch.setitem(
        sys.modules, "psutil", SimpleNamespace(virtual_memory=lambda: vm, Process=object)
    )
    assert runner._worker_count(0, 19) == 8
    vm.available = 1024**3
    assert runner._worker_count(0, 19) == 1
    assert runner._worker_count(1, 19) == 1
    assert runner._worker_count(10, 3) == 3
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    assert runner._thread_limits(3)["OPENBLAS_NUM_THREADS"] == "1"
    assert runner._thread_limits(10)["OMP_NUM_THREADS"] == "1"


def test_worker_and_thread_limits_share_cpu_affinity(monkeypatch):
    class Restricted:
        def cpu_affinity(self):
            return [0, 1]

    monkeypatch.setattr(os, "process_cpu_count", lambda: 64, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(
            Process=Restricted,
            Error=RuntimeError,
            virtual_memory=lambda: SimpleNamespace(available=64 * 1024**3),
        ),
    )
    assert runner._worker_count(0, 19) == 2
    assert runner._thread_limits(2)["OMP_NUM_THREADS"] == "1"


def test_compact_curves_skip_unused_summary_and_diagnostics_prepare_experiment1(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(runner, "analysis_results_root", lambda: tmp_path)
    for exp in ("experiment2", "experiment3"):
        path = tmp_path / exp / "results"
        path.mkdir(parents=True)
        (path / "points.sqlite3").touch()
    (tmp_path / "experiment1/releases").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kw: calls.append(command[-1]))
    targets = [
        Path(name + ".ipynb") for name in ("Experiment2", "Experiment3", "Benchmark_diagnostics")
    ]
    assert runner.presummarize_experiments(Path("python"), targets)
    assert calls == ["experiment1"]


def test_two_simulated_workers_overlap_and_collect_in_source_order(tmp_path, monkeypatch):
    targets = runner.discover_notebooks()[:2]
    sync = threading.Barrier(2, timeout=10)
    calls = []
    monkeypatch.setattr(runner, "_save_durations", lambda values: None)
    monkeypatch.setattr(
        runner, "presummarize_experiments", lambda *a, **k: calls.append("summary") or True
    )

    def simulate(path, **kw):
        sync.wait()
        assert kw["extra_env"]["CREDITRISKTFMBENCH_SKIP_AUTO_SUMMARIZE"] == "1"
        return [], path.stem, 1.0

    def collect(path, blocks, order, **kw):
        calls.extend(blocks[k] for k in order if k in blocks)

    monkeypatch.setattr(runner, "_process_notebook", simulate)
    monkeypatch.setattr(runner, "update_all_results_md", collect)
    status = runner.run(
        targets,
        py=Path("python"),
        do_clear=True,
        do_execute=True,
        do_md=True,
        md_path=tmp_path / "report.md",
        timeout=1,
        allow_errors=False,
        kernel_name="synthetic",
        continue_on_error=False,
        include_results=False,
        do_captions=False,
        jobs=2,
    )
    assert status == 0
    assert calls == ["summary", *(p.stem for p in targets)]


@pytest.mark.parametrize("in_place", [True, False])
def test_full_report_and_copy_share_one_read(tmp_path, monkeypatch, in_place):
    folder = tmp_path / "notebooks/general"
    folder.mkdir(parents=True)
    src = folder / "Example.ipynb"
    src.write_text("unchanged", encoding="utf-8")
    output = tmp_path / "output"
    content = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["notebook_report()"],
                    "outputs": [{"output_type": "stream", "name": "stdout", "text": ["OK"]}],
                }
            ]
        }
    )
    reads = []

    def execute(path, py, *, out_dir, **kwargs):
        return out_dir / path.name

    def read(path):
        reads.append(path)
        return content

    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runner, "figure_root", lambda root: output)
    monkeypatch.setattr(runner, "cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(runner, "execute_notebook", execute)
    monkeypatch.setattr(runner, "read_notebook_text", read)
    _, block, _ = runner._process_notebook(
        src,
        py=Path("python"),
        do_clear=True,
        do_execute=True,
        do_md=True,
        is_collected=True,
        timeout=1,
        allow_errors=False,
        kernel_name="synthetic",
        verbose=False,
        include_results=False,
        stamp="today",
        extra_env={},
        update_notebooks=in_place,
    )
    assert len(reads) == 1
    assert "OK" in block
    assert not (output / "notebooks").exists()
    copy = tmp_path / "cache/notebook-checks/general/Example.ipynb"
    if in_place:
        assert src.read_text() == content
        assert not copy.exists()
    else:
        assert src.read_text() == "unchanged"
        assert copy.read_text() == content
    assert (output / "figures/general/Example/_stdout.txt").read_text().strip() == "OK"


def test_edits_during_execution_survive(tmp_path, monkeypatch):
    src = tmp_path / "Example.ipynb"
    src.write_text("original", encoding="utf-8")

    def execute(path, py, *, out_dir, **kwargs):
        path.write_text("concurrent edit", encoding="utf-8")
        os.utime(path, (1, 1))
        result = out_dir / path.name
        result.write_text('{"cells": []}', encoding="utf-8")
        return result

    monkeypatch.setattr(runner, "execute_notebook", execute)
    with pytest.raises(RuntimeError, match="changed during execution"):
        runner._process_notebook(
            src,
            py=Path("python"),
            do_clear=True,
            do_execute=True,
            do_md=False,
            is_collected=False,
            timeout=1,
            allow_errors=False,
            kernel_name="synthetic",
            verbose=False,
            include_results=False,
            stamp="today",
            extra_env={},
        )
    assert src.read_text() == "concurrent edit"
