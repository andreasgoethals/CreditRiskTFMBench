"""Reproduce the two CreditArena views in Figure S35 from the published v1 Space."""

from __future__ import annotations

import hashlib
import io
import json
import mimetypes
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from matplotlib.figure import Figure
from PIL import Image

from src.utils.arena import bundle, release_manifest
from src.utils.arena_snapshot import HUB, V1_REVISION, public_snapshot
from src.utils.paper_figures import BY_PANEL
from src.utils.paths import cache_root, figure_root, writable_results

SPACE_REVISION = "4271fcd0a47eda2e4a8854a2cd6282f5bbe0b3cb"
INTERFACE = (
    "analysis.js", "app.js", "brand.svg", "datasets-v1.json", "frontier.js",
    "index.html", "stats.js", "style.css",
)
DISPLAY_FILES = (*INTERFACE, "v1/lgd.json", "v1/pd.json")
FILES = (*DISPLAY_FILES, "release.json")
DIGEST = "113740e1aac0cf7f7aed42013269f6c98f9b60fef734c34d2d9c9a53211c30d1"
ORIGIN = "https://creditarena.invalid/"
WIDTH = 980
PANELS = BY_PANEL["creditarena_leaderboard"].panels


def _download() -> dict[str, bytes]:
    """Combine the paper interface with the same Parquet release as the live Space."""
    files = {}
    with requests.Session() as session:
        for name in INTERFACE:
            url = f"https://huggingface.co/spaces/{HUB}/resolve/{SPACE_REVISION}/{name}"
            response = session.get(url, timeout=(5, 30))
            response.raise_for_status()
            files[name] = response.content
    revision, dataset = public_snapshot("v1")
    files.update(bundle(dataset, "v1"))
    files["release.json"] = release_manifest("v1", revision)
    return files


def _validate(files: dict[str, bytes]) -> None:
    if files["release.json"] != release_manifest("v1", V1_REVISION):
        raise ValueError("Unexpected CreditArena dataset release")
    if hashlib.sha256(b"".join(files[name] for name in DISPLAY_FILES)).hexdigest() != DIGEST:
        raise ValueError("Unexpected CreditArena Space contents")


def _snapshot(directory: Path | None = None) -> dict[str, bytes]:
    """Check all public assets before allowing the browser to execute any scripts."""
    path = directory / f"{SPACE_REVISION}.json" if directory is not None else None
    if path and path.is_file():
        try:
            cached = json.loads(path.read_bytes())
            files = {name: cached[name].encode("utf-8") for name in FILES}
            _validate(files)
            return files
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            pass  # Rebuild from the pinned source if the local copy is damaged.
    files = _download()
    _validate(files)
    if path:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temp:
                staged = Path(temp) / path.name
                payload = {name: files[name].decode("utf-8") for name in FILES}
                staged.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                staged.replace(path)
        except OSError:
            pass  # A read-only cache must not prevent a verified online capture.
    return files


def _capture(page, files: dict[str, bytes]) -> tuple[bytes, bytes]:
    def serve(route):
        name = route.request.url.removeprefix(ORIGIN)
        if name not in files:
            route.abort()
            return
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        route.fulfill(body=files[name], content_type=content_type)

    page.route("**/*", serve)
    page.goto(ORIGIN + "index.html")
    page.locator("#ranking").wait_for()
    page.locator("[data-go=lgd]").click()
    page.mouse.move(0, 0)
    rows = page.locator("#ranking tbody tr")
    if "Causilo 1.5" not in rows.first.inner_text() or "Kumo Tabular" not in rows.nth(1).inner_text():
        raise ValueError("Unexpected order of the v1 LGD leaders")

    def clip(first, last):
        top = first.bounding_box()["y"] - 6
        box = last.bounding_box()
        bottom = box["y"] + box["height"]
        return page.screenshot(
            clip={"x": 0, "y": top, "width": WIDTH, "height": bottom - top},
            animations="disabled",
        )

    board = clip(page.locator(".tasks"), rows.nth(2))
    page.locator("[data-view=pair]").click()
    page.locator("#side1").select_option("causilo")
    page.locator("#side2").select_option("kumo-tabular")
    page.mouse.move(0, 0)
    wins = page.locator("#panel .matchup")
    rows = page.locator("#panel tbody tr")
    if rows.count() != 7 or "4 wins" not in wins.inner_text() or "3 wins" not in wins.inner_text():
        raise ValueError("Unexpected v1 portfolio comparison")
    return board, clip(wins, rows.last)


def capture_panels() -> tuple[bytes, bytes]:
    """Capture the v1 interface in a fresh browser without a user profile."""
    from playwright.sync_api import sync_playwright

    files = _snapshot(cache_root() / "creditarena")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.environ.get("CREDITARENA_BROWSER"))
        page = browser.new_page(viewport={"width": WIDTH, "height": 1400}, device_scale_factor=3,
                                reduced_motion="reduce", service_workers="block")
        panels = _capture(page, files)
        browser.close()
    return panels


def save_panels(panels: tuple[bytes, bytes]) -> None:
    """Embed the original screen pixels losslessly at the paper's column width."""
    output = writable_results(figure_root() / "figures" / "paper" / "Supplement_CreditArena")
    output.mkdir(parents=True, exist_ok=True)
    for name, png in zip(PANELS, panels, strict=True):
        with Image.open(io.BytesIO(png)) as image:
            fig = Figure(figsize=(6.4, 6.4 * image.height / image.width))
            ax = fig.add_axes((0, 0, 1, 1))
            ax.imshow(image, interpolation="none")
            ax.set_axis_off()
            fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None})
