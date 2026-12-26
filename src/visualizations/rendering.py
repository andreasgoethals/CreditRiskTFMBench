"""Shared notebook previews and print resolution for benchmark figures."""

from __future__ import annotations

import io
from pathlib import Path

INLINE_DPI = 110
PUBLICATION_DPI = 300


def display_inline(fig, *, path: Path | None = None, bbox_inches="tight") -> None:
    """Render a PNG independently of the active Matplotlib backend."""
    try:
        from IPython.display import Image, Markdown, display
    except ImportError:
        return

    with io.BytesIO() as buf:
        fig.savefig(buf, format="png", bbox_inches=bbox_inches, dpi=INLINE_DPI)
        display(Image(data=buf.getvalue(), format="png"))
    if path and path.parent.parent.name == "paper":
        from src.utils.paper_figures import BY_PANEL, panel_caption

        if path.stem in BY_PANEL and (caption := panel_caption(path.stem)):
            display(Markdown(caption))
