"""Shared plotting style for the lecture figures.

Every figure script imports this module so that plots across decks use the
same colours, fonts and sizes. Figures are written as vector PDF into
LaTeX/images/<topic>/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#003366"
RED = "#C8102E"
CYAN = "#009DAC"
ORANGE = "#E08A00"
GREEN = "#2E8B57"
GRAY = "#6B6B6B"

REPO = Path(__file__).resolve().parents[3]


def setup():
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.8,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        # Keep SVG identifiers stable across runs.
        "svg.hashsalt": "kaust-academy",
    })


def save(fig, topic, name):
    out = REPO / "LaTeX" / "images" / topic
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)
    print("wrote", path.relative_to(REPO).as_posix())
