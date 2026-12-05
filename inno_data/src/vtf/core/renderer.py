"""Deterministic matplotlib rendering to PNG and SVG with shared palette & clutter helpers."""

from __future__ import annotations

import io
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from vtf.core.rng import sha256_bytes, sha256_text

PALETTES: dict[str, list[str]] = {
    "tab10": [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ],
    "viridis": [
        "#440154",
        "#414487",
        "#2a788e",
        "#22a884",
        "#7ad151",
        "#bddf26",
        "#fde725",
        "#31688e",
    ],
    "pastel": [
        "#8dd3c7",
        "#bebada",
        "#fb8072",
        "#80b1d3",
        "#fdb462",
        "#b3de69",
        "#fccde5",
        "#bc80bd",
    ],
    "high_contrast": [
        "#004488",
        "#bb5566",
        "#ddaa33",
        "#117733",
        "#aa3377",
        "#000000",
        "#33bbee",
        "#ee7733",
    ],
    "monochrome_shade": [
        "#1a1a1a",
        "#3b3b3b",
        "#595959",
        "#757575",
        "#919191",
        "#ababab",
        "#c4c4c4",
        "#dedede",
    ],
}


@dataclass(frozen=True)
class RenderedArtifacts:
    """In-memory deterministic PNG and SVG outputs with SHA-256 digests."""

    png_bytes: bytes
    svg_text: str
    png_sha256: str
    svg_sha256: str
    width: int
    height: int


def get_palette(name: str, count: int) -> list[str]:
    """Return `count` hex colors from a named palette, cycling deterministically."""
    base = PALETTES.get(name, PALETTES["tab10"])
    return [base[i % len(base)] for i in range(count)]


@contextmanager
def deterministic_style(font_family: str = "DejaVu Sans") -> Iterator[None]:
    """Apply deterministic matplotlib rcParams for reproducible PNG and SVG output."""
    rc = {
        "font.family": font_family,
        "font.size": 10,
        "svg.hashsalt": "vtf-deterministic-seed",
        "svg.fonttype": "none",
        "path.simplify": False,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 1.0,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    }
    with plt.rc_context(rc):
        yield


def add_clutter(
    ax: plt.Axes,
    clutter_level: float,
    rng: np.random.Generator,
    allow_grid: bool = True,
) -> None:
    """Apply controlled visual clutter (gridlines, faint guide lines, subtle framing)."""
    if clutter_level <= 0.0:
        return
    if allow_grid:
        ax.grid(
            True,
            which="major",
            linestyle="--" if clutter_level < 0.6 else "-.",
            alpha=min(0.65, 0.2 + 0.45 * clutter_level),
            linewidth=0.7 + 0.5 * clutter_level,
            color="#888888",
        )
        if clutter_level >= 0.5:
            ax.minorticks_on()
            ax.grid(
                True,
                which="minor",
                linestyle=":",
                alpha=0.25 * clutter_level,
                linewidth=0.5,
                color="#aaaaaa",
            )
    n_lines = int(round(clutter_level * 4))
    for _ in range(n_lines):
        x0, x1 = sorted(rng.uniform(0.05, 0.95, size=2).tolist())
        y0, y1 = rng.uniform(0.05, 0.95, size=2).tolist()
        ax.plot(
            [x0, x1],
            [y0, y1],
            transform=ax.transAxes,
            color="#cccccc",
            alpha=0.25,
            linewidth=0.8,
            zorder=0,
        )


def render_figure(fig: Figure, dpi: int = 150) -> RenderedArtifacts:
    """Render a matplotlib Figure deterministically to PNG bytes and SVG text."""
    png_buf = io.BytesIO()
    fig.savefig(
        png_buf,
        format="png",
        dpi=dpi,
        facecolor=fig.get_facecolor(),
        metadata={"Software": "VTF"},
    )
    png_bytes = png_buf.getvalue()

    svg_buf = io.StringIO()
    fig.savefig(
        svg_buf,
        format="svg",
        facecolor=fig.get_facecolor(),
        metadata={"Date": None, "Creator": "VTF"},
    )
    svg_text = svg_buf.getvalue()

    with Image.open(io.BytesIO(png_bytes)) as img:
        width, height = img.size

    plt.close(fig)
    return RenderedArtifacts(
        png_bytes=png_bytes,
        svg_text=svg_text,
        png_sha256=sha256_bytes(png_bytes),
        svg_sha256=sha256_text(svg_text),
        width=width,
        height=height,
    )
