"""Reproduce the PD and LGD leaderboards in Figure S35 from the published v1 Space."""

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

from src.utils.arena import display_bundle, release_manifest
from src.utils.arena_snapshot import HUB, V1_REVISION, public_snapshot
from src.utils.paper_figures import BY_PANEL
from src.utils.paths import cache_root, figure_root, writable_results
from src.visualizations.rendering import INLINE_DPI, PUBLICATION_DPI

SPACE_REVISION = "4aa4e0ff7fb58b45bea3fef5ef207d52b7ccdcbd"
INTERFACE = (
    "analysis.js", "app.js", "brand.svg", "datasets-v1.json", "frontier.js",
    "index.html", "release.json", "releases.js", "stats.js", "style.css",
)
FILES = (*INTERFACE, "v1/lgd.json", "v1/pd.json")
DIGEST = "0da249e1bb5cefb28a3e985d0b7b86cb22c6ca844043ef1a415f7f9931a2105b"
ORIGIN = "https://creditarena.invalid/"
WIDTH = 980
PAPER_WIDTH = 6.4  # inches
ROWS = 5
PANELS = BY_PANEL["creditarena_pd"].panels


def _download() -> dict[str, bytes]:
    """Combine the paper interface with the same Parquet release as the live Space."""
    files = {}
    with requests.Session() as session:
        for name in INTERFACE:
            url = f"https://huggingface.co/spaces/{HUB}/resolve/{SPACE_REVISION}/{name}"
            response = session.get(url, timeout=(5, 30))
            response.raise_for_status()
            files[name] = response.content
    _, dataset = public_snapshot("v1")
    files.update(display_bundle(dataset, "v1"))
    return files


def _validate(files: dict[str, bytes]) -> None:
    # Keep the release selector and its notes exactly as shown in the paper.
    manifest = json.loads(files["release.json"])
    expected = json.loads(release_manifest("v1", V1_REVISION))
    if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected CreditArena dataset release")
    if hashlib.sha256(b"".join(files[name] for name in FILES)).hexdigest() != DIGEST:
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
    rows = page.locator("#ranking tbody tr")

    def clip(top, leaders, win_share):
        page.mouse.move(0, 0)
        for index, name in enumerate(leaders):
            if name not in rows.nth(index).inner_text():
                raise ValueError("Unexpected order of the v1 leaders")
        # A stale interface used exact equality for ties on the HMEQ folds.
        if rows.first.locator(".wins-share").inner_text().strip() != win_share:
            raise ValueError("Fold wins differ from the v1 paper results")
        box = rows.nth(ROWS - 1).bounding_box()
        return page.screenshot(
            clip={"x": 0, "y": top, "width": WIDTH, "height": box["y"] + box["height"] - top},
            animations="disabled",
        )

    page.locator("#ranking").wait_for()
    pd = clip(0, ("Causilo 1.5", "LimiX-2"), "42.3%")
    page.locator("[data-go=lgd]").click()
    # The controls match those in the PD panel, so start at the results.
    title = page.get_by_text("Loss prediction", exact=True).bounding_box()
    return pd, clip(title["y"] - 12, ("Causilo 1.5", "Kumo Tabular"), "42.9%")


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


def _resize(image: Image.Image, width: int) -> Image.Image:
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def preview(png: bytes) -> bytes:
    """Keep the interface readable at its browser width in a notebook."""
    with Image.open(io.BytesIO(png)) as image, io.BytesIO() as buf:
        _resize(image, WIDTH).save(buf, format="PNG", dpi=(INLINE_DPI, INLINE_DPI))
        return buf.getvalue()


def save_panels(panels: tuple[bytes, bytes]) -> None:
    """Sample each high-resolution browser capture at the printed column width."""
    output = writable_results(figure_root() / "figures" / "paper" / "Supplement_CreditArena")
    output.mkdir(parents=True, exist_ok=True)
    for name, png in zip(PANELS, panels, strict=True):
        with Image.open(io.BytesIO(png)) as image:
            panel = _resize(image, round(PAPER_WIDTH * PUBLICATION_DPI))
            fig = Figure(figsize=(PAPER_WIDTH, panel.height / PUBLICATION_DPI))
            ax = fig.add_axes((0, 0, 1, 1))
            ax.imshow(panel, interpolation="none")
            ax.set_axis_off()
            fig.savefig(output / f"{name}.pdf", dpi=PUBLICATION_DPI, metadata={"CreationDate": None})
