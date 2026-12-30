"""Planning occurs in the image; scheduler RPCs and receipts stay on the host."""
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

GPU_CACHES = ("CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR")


def test_doctor_preserves_complete_cache_paths_in_narrow_logs(monkeypatch):
    from rich.console import Console

    from src.utils import cli

    output = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=80, color_system=None))
    monkeypatch.setattr(cli, "_describe_paths", lambda: {})
    monkeypatch.setattr(cli, "list_datasets", lambda task: [])
    monkeypatch.setitem(sys.modules, "torch", None)
    root = "/native/scratch/account/creditrisktfmbench/workspaces/12345678_0.random/"
    for key in GPU_CACHES:
        monkeypatch.setenv(key, root + key.lower())
    cli.cmd_doctor()
    text = "".join(output.getvalue().replace("│", "").split())
    for key in GPU_CACHES:
        assert key + root + key.lower() in text


@pytest.mark.parametrize("preview", [True, False])
@pytest.mark.parametrize("profile", ["legacy", "creditarena", "timing"])
def test_host_submission_boundary(tmp_path, monkeypatch, preview, profile):
    spec = importlib.util.spec_from_file_location("vsc_host", Path(__file__).parents[1] / "scripts/vsc.py")
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    data, project, scratch = (tmp_path / name for name in ("data", "project", "scratch"))
    repo = data / "repo"
    (repo / "scripts").mkdir(parents=True)
    (project / "runtimes").mkdir(parents=True)
    scratch.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("APPTAINERENV_CUDA_CACHE_PATH", "stale")
    if profile == "legacy":
        image = project / "runtimes/creditrisktfmbench-runtime-20261029-cli-fixed.sif"
    else:
        # Both release checks and timed searches need TALENT's full-budget guard.
        image = project / "runtimes/test-creditarena.sif"
        lock = repo / "config/vsc/creditarena-runtime.json"
        lock.parent.mkdir(parents=True)
        lock.write_text(json.dumps({"image": image.name, "hf_home": "checkpoints/models"}))
        (project / "checkpoints/models/hub").mkdir(parents=True)
    image.touch()
    job = repo / "scripts/job.slurm"
    job.touch()
    monkeypatch.setattr(host, "__file__", str(repo / "scripts/vsc.py"))
    for key, value in {"VSC_DATA": data, "TABPFN_STAGING_ROOT": project,
                       "VSC_SCRATCH": scratch, "VSC_SCRATCH_LUSTRE1": scratch,
                       "VSC_PROJECT_LUSTRE1": project.parent}.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.delenv("TABPFN_CONTAINER_IMAGE", raising=False)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "apptainer":
            assert command[-1] == "--no-submit"
            assert "--submit" not in command
            env = kwargs["env"]
            assert Path(env["APPTAINERENV_TABPFN_CONTAINER_IMAGE"]) == image
            if profile == "timing":
                assert env["APPTAINERENV_TABPFN_TIMING_COMPARISON"] == "1"
            workspace = Path(env["TABPFN_CACHE_ROOT"]).parent
            assert workspace.is_relative_to(scratch)
            assert command[command.index(str(image)) + 1:][:3] == [
                "/bin/bash", str(repo / "scripts/vsc_cache.sh"), str(workspace)]
            for name in (*GPU_CACHES, "PIP_CACHE_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
                assert env[f"APPTAINERENV_{name}"] == env[name]
                assert Path(env[name]).is_dir() and Path(env[name]).parent == workspace
            assert env["APPTAINER_CACHEDIR"] != env["APPTAINER_TMPDIR"] != env["TMPDIR"]
            manifest = Path(kwargs["env"]["TABPFN_HOST_JOB_MANIFEST"])
            manifest.write_text(json.dumps([{"path": str(job), "cluster": "wice",
                                             "dependency": "afterok:12"}]))
            return subprocess.CompletedProcess(command, 0)
        assert command == ["sbatch", "--parsable", "--dependency=afterok:12", str(job)]
        return subprocess.CompletedProcess(command, 0, "123;wice\n", "")

    monkeypatch.setattr(host.subprocess, "run", run)
    experiment = "Experiment1" if profile == "timing" else "Experiment0"
    args = ["experiment", experiment, "--no-submit" if preview else "--submit"]
    if profile != "legacy":
        args.insert(0, f"--{profile}")
    assert host.main(args) == 0
    assert len(calls) == (1 if preview else 2)
    assert not (scratch / "creditrisktfmbench").exists()
    receipts = list((repo / "output/manifests/submissions").glob("*.receipt.json"))
    assert len(receipts) == (0 if preview else 1)
    for bad_root in (data, project, Path.home()):
        bad_root.mkdir(exist_ok=True)
        monkeypatch.setenv("VSC_SCRATCH", str(bad_root))
        monkeypatch.setenv("VSC_SCRATCH_LUSTRE1", str(bad_root))
        with pytest.raises(SystemExit, match="HOME, DATA or PROJECT"):
            host.main(args)
