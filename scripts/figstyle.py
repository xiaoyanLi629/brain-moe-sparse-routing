"""Shared figure style. Kept in one place so the three manuscript figures cannot
drift apart typographically.

Journal figures are printed at column width, so what looks generous on screen is
often unreadable on the page. Sizes here are deliberately large.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2C5F8D"
ACCENT = "#C0392B"

# panel-letter size
PANEL = 30
# in-figure text
TITLE = 17
LABEL = 17
TICK = 15
LEGEND = 14
ANNOT = 14
CELL = 12          # numbers inside heatmap cells


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "axes.titlesize": TITLE,
        "axes.titleweight": "normal",
        "axes.labelsize": LABEL,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": LEGEND,
        "figure.titlesize": TITLE + 2,
        "axes.linewidth": 1.1,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,      # embed real fonts, not Type-3 bitmaps
    })
