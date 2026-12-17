"""Shared style, paths and loaders for the MSF-EIT paper figures and tables.

The style mirrors the ieee-figure-table skill helper (ieee_plot_style.py):
IEEE column sizes, a semantic palette, line/marker redundancy for grayscale,
editable vector text, and SVG/PDF/PNG/TIFF export from one script.

All numbers are read from the registered FINAL EVAL outputs under
reports/_FINAL/EVAL. Nothing is re-inferred.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

IEEE_ONE_COL_IN = 3.5
IEEE_TWO_COL_IN = 7.16

PALETTE = {
    "proposed": "#0B5CAD",
    "proposed_light": "#5E9FDB",
    "recent": "#0F766E",
    "recent_light": "#5FB3A8",
    "traditional": "#B64040",
    "cost": "#B7791F",
    "neutral": "#6B7280",
    "grid": "#D7DEE8",
    "text": "#172033",
}

# One fixed encoding per arm, used in every figure.
ARM_STYLE = {
    "MSF-FA": dict(color=PALETTE["proposed"], marker="o", linestyle="-", mfc=PALETTE["proposed"], lw=1.6),
    "MSF-intact": dict(color=PALETTE["proposed_light"], marker="o", linestyle="--", mfc="white", lw=1.3),
    "B2-FA": dict(color=PALETTE["recent"], marker="s", linestyle="-", mfc=PALETTE["recent"], lw=1.6),
    "B2-zero": dict(color=PALETTE["recent_light"], marker="s", linestyle="--", mfc="white", lw=1.3),
    "B0-rows": dict(color=PALETTE["traditional"], marker="^", linestyle="-.", mfc=PALETTE["traditional"], lw=1.3),
}
ARM_LABEL = {
    "MSF-FA": "MSF-FA",
    "MSF-intact": "MSF (intact-trained)",
    "B2-FA": "B2-FA",
    "B2-zero": "B2 (zero-filled)",
    "B0-rows": "GN (reduced rows)",
}
ARM_ORDER = ["B0-rows", "B2-zero", "MSF-intact", "B2-FA", "MSF-FA"]
# At |S| = 0 the fault-naive arms are the intact models (pre-declared aliases).
ALIAS_AT_ZERO = {"B2-zero": "B2", "MSF-intact": "MSF", "B0-rows": "B0"}
# Domain descriptions go in the captions; panels use the short names.
DOMAIN_LABEL = {"F1": "Simulation F1", "F2": "Simulation F2"}


def apply_style(font_size: float = 8.0) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size + 0.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": PALETTE["text"],
        "axes.labelcolor": PALETTE["text"],
        "xtick.labelsize": font_size - 0.5,
        "ytick.labelsize": font_size - 0.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": font_size - 0.5,
        "legend.frameon": False,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.5,
        "lines.markersize": 4.5,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def parse_root() -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3]),
                    help="project root (contains reports/_FINAL/EVAL)")
    return Path(ap.parse_args().root).resolve()


def paths(root: Path) -> dict:
    ev = root / "reports" / "_FINAL" / "EVAL"
    out = root / "reports" / "_PAPER"
    return dict(
        root=root, eval=ev, e1=ev / "E1" / "aggregate", e2=ev / "E2" / "aggregate",
        e2cases=ev / "E2" / "cases", m=ev / "M", out=out,
        fig=out / "figures", tab=out / "tables", src=out / "source_data",
    )


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(p: Path) -> pd.DataFrame:
    SOURCES.add(Path(p))
    return pd.read_csv(p)


SOURCES: set[Path] = set()


def save_figure(fig, P: dict, stem: str, source_df: pd.DataFrame | None = None) -> None:
    P["fig"].mkdir(parents=True, exist_ok=True)
    P["src"].mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png", "tiff"):
        fig.savefig(P["fig"] / f"{stem}.{ext}", dpi=600 if ext in ("png", "tiff") else None,
                    bbox_inches="tight", pad_inches=0.03)
    if source_df is not None:
        source_df.to_csv(P["src"] / f"{stem}_data.csv", index=False)
    write_provenance(P, stem)
    plt.close(fig)


def write_provenance(P: dict, stem: str) -> None:
    rec = {str(s.relative_to(P["root"])).replace("\\", "/"): sha256(s) for s in sorted(SOURCES)}
    (P["out"] / "provenance").mkdir(parents=True, exist_ok=True)
    (P["out"] / "provenance" / f"{stem}_sources.json").write_text(json.dumps(rec, indent=2))


def panel_label(ax, letter: str, x: float = -0.16, y: float = 1.04) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")


def arm_handles(arms):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=ARM_STYLE[a]["color"], marker=ARM_STYLE[a]["marker"],
                   linestyle=ARM_STYLE[a]["linestyle"], mfc=ARM_STYLE[a]["mfc"],
                   lw=ARM_STYLE[a]["lw"], label=ARM_LABEL[a]) for a in arms]
