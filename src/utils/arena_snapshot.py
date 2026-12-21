"""Read the public results from a pinned, anonymous Hub snapshot using one Git transfer."""

from __future__ import annotations

import io
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HUB = "AndreasG2001/CreditArena"
PAPER_REVISION = "1da1d2a2550cdb447d53fbb2fd119821481b681e"
VERSION = re.compile(r"v[1-9][0-9]*(?:\.[0-9]+)*")
ALIAS = re.compile(r"[a-z0-9][a-z0-9._-]*")


def read_tree(repo: Path, revision: str) -> dict[str, bytes]:
    """Read regular Git blobs directly. Avoid checkout filters and newline conversion."""

    def git(*args, stdin=None):
        return subprocess.check_output(["git", "-C", str(repo), *args], input=stdin, timeout=90)

    records = git("ls-tree", "-r", "-z", revision).split(b"\0")
    paths = {}
    for record in filter(None, records):
        meta, raw = record.split(b"\t", 1)
        mode, kind, oid = meta.split()
        name = raw.decode("utf-8")
        if (mode, kind) != (b"100644", b"blob"):
            raise ValueError("Unsupported object in Dataset")
        if name == ".gitattributes":
            continue
        if name not in {"catalog.json", "README.md", "cover.svg"}:
            fields = name.split("/")
            if (
                len(fields) != 4
                or fields[0] not in {"pd", "lgd"}
                or not all(ALIAS.fullmatch(s) for s in fields[1:3])
                or fields[3] != "folds.csv"
            ):
                raise ValueError("Unexpected file in Dataset")
        paths[name] = oid
    batch = b"".join(oid + b"\n" for oid in paths.values())
    stream = io.BytesIO(git("cat-file", "--batch", stdin=batch))
    files = {}
    for path, oid in paths.items():
        current, kind, length = stream.readline().split()
        content = stream.read(int(length))
        if current != oid or kind != b"blob" or stream.read(1) != b"\n":
            raise ValueError("Invalid Dataset object stream")
        files[path] = content
    return files


def public_snapshot(version: str) -> tuple[str, dict[str, bytes]]:
    """Fetch one public tag without requiring any private inputs or Hub credentials."""
    if not VERSION.fullmatch(version):
        raise ValueError("Use an explicit release tag")
    with TemporaryDirectory(prefix="creditarena-") as directory:
        repo = Path(directory) / "dataset.git"
        subprocess.run(
            [
                "git",
                "-c",
                "credential.helper=",
                "clone",
                "--bare",
                "--quiet",
                "--depth=1",
                "--single-branch",
                "--branch",
                version,
                f"https://huggingface.co/datasets/{HUB}",
                str(repo),
            ],
            check=True,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            timeout=120,
        )
        revision = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", f"refs/tags/{version}^{{commit}}"],
            text=True,
            timeout=20,
        ).strip()
        if version == "v1" and revision != PAPER_REVISION:
            raise ValueError("The v1 tag no longer matches the paper release")
        return revision, read_tree(repo, revision)
