"""Standalone two-row benchmark figure: (a) Smin, (b) Fmax.

pip install matplotlib numpy
python scripts/visualization/plot_interlabelgo_combined.py
Baseline F scores: supplied table; baseline S scores: supplied image labels.
OntoGAR: latest full-precision official-curve extrema supplied by the user.
"""

from __future__ import annotations


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

METHODS = ["DeepGOPlus", "DeepGO-SE", "DPFunc", "InterLabelGO+", "OntoGAR"]
PANELS = [
    ("BP", "Biological Process"),
    ("CC", "Cellular Component"),
    ("MF", "Molecular Function"),
]
# Rows: METHODS; columns: unweighted, weighted.
SCORES_S = {}
SCORES_F = {}
DARK = ["#F7941D", "#1676B7", "#85B840", "#153B60", "#AD2929"]
LIGHT = ["#FBD0A0", "#93BFDA", "#C9E0AA", "#93A7B9", "#D4A0A0"]
TEXT = ["black", "white", "black", "white", "white"]
S_LIMITS = [(30.75, [0, 8, 16, 24]), (7.875, [0, 2, 4, 6]), (9.825, [0, 2, 4, 6, 8])]


def make_figure():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 16,
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    fig.subplots_adjust(
        left=0.075, right=0.90, bottom=0.17, top=0.91, wspace=0.13, hspace=0.68
    )
    for row, scores in enumerate((SCORES_F, SCORES_S)):
        for col, (key, title) in enumerate(PANELS):
            ax = axes[row, col]
            if row == 0:
                ymax = max(0.9, max(max(pair) for pair in scores[key]) * 1.08)
                ticks = np.arange(0, ymax + 0.001, 0.2)
            else:
                ymax, ticks = S_LIMITS[col]
            for i, pair in enumerate(scores[key]):
                for metric, value in enumerate(pair):
                    x = i + (metric - 0.5) * 0.42
                    ax.bar(
                        x,
                        value,
                        width=0.40,
                        color=(DARK if metric == 0 else LIGHT)[i % len(DARK)],
                        linewidth=0,
                    )
                    ax.text(
                        x,
                        value - ymax * 0.028,
                        f"{value:.4f}",
                        ha="center",
                        va="top",
                        rotation=90,
                        fontsize=16,
                        color=TEXT[i % len(TEXT)] if metric == 0 else "black",
                    )
            ax.set(xlim=(-0.5, len(METHODS) - 0.5), ylim=(0, ymax), yticks=ticks)
            ax.set_xticks(np.arange(len(METHODS)))
            ax.set_xticklabels(METHODS, rotation=45, ha="right", rotation_mode="anchor")
            ax.tick_params(axis="x", pad=7)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0 and col > 0:
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", left=False, labelleft=False)
            ax.add_patch(
                Rectangle(
                    (0, 1),
                    1,
                    0.12,
                    transform=ax.transAxes,
                    facecolor="#FAFAFA",
                    edgecolor="black",
                    linewidth=1.2,
                    clip_on=False,
                )
            )
            ax.text(
                0.5,
                1.06,
                title,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=19,
            )

        axes[row, 0].set_ylabel(
            (
                "F score (higher is better)"
                if row == 0
                else "Semantic distance (lower is better)"
            ),
            fontsize=18,
            labelpad=9,
        )
        pos = axes[row, 0].get_position()
        fig.text(
            0.018,
            pos.y1 + 0.016,
            "(a)" if row == 0 else "(b)",
            fontsize=26,
            fontweight="bold",
            ha="left",
            va="center",
        )
        labels = (
            [r"$F_{\max}$", r"$w_{F_{\max}}$"]
            if row == 0
            else [r"$S_{\min}$", r"$w_{S_{\min}}$"]
        )
        fig.legend(
            handles=[
                Patch(facecolor="#4D4D4D", label=labels[0]),
                Patch(facecolor="#B0B0B0", label=labels[1]),
            ],
            loc="center left",
            bbox_to_anchor=(0.91, (pos.y0 + pos.y1) / 2),
            frameon=False,
            fontsize=19,
            handlelength=1,
            handleheight=1,
            labelspacing=0.6,
            borderaxespad=0,
        )
    return fig
