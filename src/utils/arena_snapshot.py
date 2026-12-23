"""Download an immutable public CreditArena release, including Hub-managed binary files."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

HUB = "AndreasG2001/CreditArena"
# Figure S35 uses the original CSV release and its archived Space.
PAPER_REVISION = "1da1d2a2550cdb447d53fbb2fd119821481b681e"
PARQUET_REVISION = "0312b04e9d630c58d9eb968b3cb9c3b779174867"
VERSION = re.compile(r"v[1-9][0-9]*(?:\.[0-9]+)*")
ALIAS = re.compile(r"[a-z0-9][a-z0-9._-]*")
PARTITION = re.compile(rf"(pd|lgd)/({ALIAS.pattern})\.parquet")
PUBLIC_ASSETS = {"catalog.json", "README.md", "cover.svg"}


def dataset_tag(version: str) -> str:
    """The paper's v1 tag stays immutable. Both encodings represent one benchmark."""
    if not VERSION.fullmatch(version):
        raise ValueError("Use an explicit release version")
    return "v1-parquet" if version == "v1" else version


def same_contents(remote, content: bytes) -> bool:
    """Check Hub files against their LFS SHA-256 or regular Git blob ID."""
    if remote.lfs:
        return hashlib.sha256(content).hexdigest() == remote.lfs.sha256
    blob = f"blob {len(content)}\0".encode() + content
    return hashlib.sha1(blob, usedforsecurity=False).hexdigest() == remote.blob_id


def public_snapshot(version: str) -> tuple[str, dict[str, bytes]]:
    """Resolve the tag once and read only public files at that exact commit."""
    from huggingface_hub import HfApi, hf_hub_download

    tag = dataset_tag(version)
    info = HfApi(token=False).repo_info(HUB, repo_type="dataset", revision=tag, files_metadata=True)
    if not info.sha or not re.fullmatch(r"[a-f0-9]{40}", info.sha):
        raise ValueError("Invalid Dataset commit")
    if version == "v1" and info.sha != PARQUET_REVISION:
        raise ValueError("The Parquet tag no longer matches the verified v1 release")
    paths = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    if not PUBLIC_ASSETS.issubset(paths) or any(
        not PARTITION.fullmatch(name) for name in paths.keys() - PUBLIC_ASSETS
    ):
        raise ValueError("Unexpected Dataset inventory")
    files = {}
    for name, metadata in paths.items():
        path = hf_hub_download(HUB, name, repo_type="dataset", revision=info.sha, token=False)
        content = Path(path).read_bytes()
        if not same_contents(metadata, content):
            raise ValueError(f"Dataset file verification failed: {name}")
        files[name] = content
    return info.sha, files
