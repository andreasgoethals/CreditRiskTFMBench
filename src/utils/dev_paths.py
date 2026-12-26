"""Resolve the external development workspace without altering experiment storage."""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _relative_parts(name: str) -> tuple[str, ...]:
    parts = tuple(name.split("/"))
    if (
        any(p in {"", ".", ".."} or p.endswith((" ", ".")) for p in parts)
        or "\\" in name
        or ":" in name
    ):
        raise ValueError("Use a relative identifier with / separators and no traversal.")
    return parts


def _contained(root: Path, *parts: str) -> Path:
    for part in parts:
        _relative_parts(part)
    folder = root.joinpath(*parts)
    if folder.resolve() != root.resolve().joinpath(*parts):
        raise ValueError("Path escapes its location through a link.")
    return folder


def reject_links(path: Path) -> None:
    for item in (path, *path.parents):
        if os.path.lexists(item) and (
            item.is_symlink()
            or getattr(item.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Refusing linked path: {item}")


def checked_child(root: Path, *parts: str) -> Path:
    child = _contained(root, *parts)
    reject_links(child)
    return child


def work_dir(*, claim: bool = False) -> Path:
    """A local checkout owns one disjoint tree. Share the project-uv marker protocol."""
    if os.environ.get("VSC_DATA"):
        raise ValueError("Use VSC scratch and the PROJECT SIF on VSC.")
    name = "CreditRiskTFMBench"
    root = Path(
        os.environ.get("PROJECT_WORK_DIR", Path.home() / "Project Work" / name)
    ).expanduser()
    if (
        not root.is_absolute()
        or ".." in root.parts
        or root.is_relative_to(REPO_ROOT)
        or REPO_ROOT.is_relative_to(root)
        or root == Path.home() / "Project Work"
        or any(p.casefold() == "_shared" for p in root.parts)
    ):
        raise ValueError("Choose an absolute, separate project work directory.")
    marker = checked_child(root, ".project-root")
    if any(
        (p / ".git").exists()
        or (
            (p / ".project-root").exists()
            and Path((p / ".project-root").read_text("utf-8").strip()) != REPO_ROOT
        )
        for p in root.parents
    ):
        raise ValueError("Do not nest work inside another project.")
    # Check the marker after listing in case a simultaneous claim created the first entry.
    if root.exists() and any(root.iterdir()) and not marker.exists():
        raise ValueError("Refusing to claim nonempty unmanaged work directory.")
    if claim and not marker.exists():
        root.mkdir(parents=True, exist_ok=True)
        try:
            with marker.open("x", encoding="utf-8") as handle:
                handle.write(str(REPO_ROOT) + "\n")
        except FileExistsError:
            pass  # Another invocation won the exclusive create. Verify its claim below.
    if marker.exists():
        reject_links(marker)
        # A concurrent first use can briefly see the marker before its writer closes it.
        for _ in range(10):
            owner = marker.read_text("utf-8").strip()
            if owner:
                break
            time.sleep(0.01)
        if not owner or Path(owner) != REPO_ROOT:
            raise ValueError("Work directory belongs to another checkout. Set PROJECT_WORK_DIR.")
    return root


def agent_scratch(work: Path, folder: Path) -> Path:
    """Validate an existing, checkout-owned maintenance run before routing writes."""
    if folder.is_relative_to(work):
        relative = folder.relative_to(work)
        parts = relative.parts
        if (
            len(parts) == 4
            and parts[0] == "agents"
            and parts[1] in {"codex", "claude", "gemini", "other"}
            and parts[2].startswith("run-")
            and len(parts[2]) > 4
            and parts[3] == "scratch"
            and checked_child(work, relative.as_posix()).is_dir()
            and checked_child(work, ".project-root").is_file()
            and work == work_dir()
        ):
            return folder
    raise ValueError(
        "PROJECT_RUN_DIR must point to an existing scratch directory for this checkout."
    )


def uv_cache_dir(work: Path) -> Path:
    """One external package cache can serve unrelated, independently locked environments."""
    default = Path.home() / "Project Work" / "_Shared" / "Package Cache" / "uv"
    cache = Path(os.environ.get("UV_CACHE_DIR") or default).expanduser()
    if not cache.is_absolute() or ".." in cache.parts:
        raise ValueError("UV_CACHE_DIR must be an absolute path without traversal.")
    reject_links(cache)
    if any(cache.is_relative_to(p) or p.is_relative_to(cache) for p in (work, REPO_ROOT)):
        raise ValueError("UV_CACHE_DIR must be separate from the checkout and project work.")
    if any(
        (p / ".git").exists() or (p / ".project-root").exists() for p in (cache, *cache.parents)
    ):
        raise ValueError("Keep UV_CACHE_DIR outside repositories and project work folders.")
    return cache
