"""Portable setup must never redirect into a repository or a different checkout."""

from pathlib import Path

import pytest

from src.utils import dev, dev_paths


@pytest.fixture
def work(tmp_path, monkeypatch):
    folder = tmp_path / "work"
    monkeypatch.delenv("VSC_DATA", raising=False)
    monkeypatch.setenv("PROJECT_WORK_DIR", str(folder))
    # pytest scratch is already inside the launcher's workspace. The cache
    # must be outside it. These tests resolve the path without running uv.
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    return folder


def test_preview_is_read_only_and_setup_owns_workspace(work):
    assert dev.locations()["UV_PROJECT_ENVIRONMENT"] == work / ".venv"
    assert not work.exists()
    env = dev.environment()
    assert env["UV_LINK_MODE"] == "copy"
    assert Path((work / ".project-root").read_text().strip()) == dev_paths.REPO_ROOT
    assert Path(env["TMP"]).parent == work
    (work / ".project-root").write_text(str(work / "other"))
    with pytest.raises(ValueError, match="another checkout"):
        dev.environment()


def test_never_claim_unmanaged_workspace(work):
    work.mkdir()
    (work / "existing").touch()
    with pytest.raises(ValueError, match="unmanaged"):
        dev.environment()


@pytest.mark.parametrize("command", ["sync", "tree", "run", "check"])
def test_locked_commands_reject_missing_lock(command, work, monkeypatch, tmp_path):
    monkeypatch.setattr(dev_paths, "REPO_ROOT", tmp_path / "checkout")
    with pytest.raises(SystemExit, match="Missing uv.lock"):
        dev.main([command])


@pytest.mark.parametrize("flag", ["--no-sync", "--frozen", "--project=elsewhere", "--upgrade"])
def test_no_lock_or_project_override(flag):
    with pytest.raises(SystemExit):
        dev._uv_args(["run", flag])


def test_command_flags_cannot_disable_lock():
    assert dev._uv_args(["run", "--", "python", "--frozen"]) == [
        "run",
        "--locked",
        "--",
        "python",
        "--frozen",
    ]
