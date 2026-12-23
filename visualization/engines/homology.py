"""Group homology experiments into (a) BP, (b) MF, (c) CC, one row each.

Dependencies: matplotlib (pip install matplotlib).
Run: python scripts/visualization/plot_homology_combined.py
Use --input homology_metrics.tsv to plot a table at another location.
The source's metric=smin is official_metric=s_w, i.e. IA-weighted Smin.
"""

from __future__ import annotations

import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

THRESHOLDS = ("<=30%", "<=40%", "<=50%", "<=60%")
ASPECTS = [
    ("BP", "Biological Process (BP)"),
    ("MF", "Molecular Function (MF)"),
    ("CC", "Cellular Component (CC)"),
]
METRICS = [
    ("fmax", "f", r"$F_{\max}$"),
    ("weighted_fmax", "f_w", r"IA-weighted $F_{\max}$"),
    ("smin", "s_w", r"IA-weighted $S_{\min}$"),
]
# Match plot_interlabelgo_combined.py in physical points and figure width.
FONT_SIZES = {
    "base": 16,
    "title": 19,
    "axis": 18,
    "legend": 19,
    "panel": 26,
    "note": 14,
}
STYLES = {
    "OntoGAR": ("#0072B2", "o", "-"),
    "DeepGOPlus": ("#694699", "s", "--"),
    "DeepGO-SE": ("#AE4300", "D", "-."),
    "DPFunc": ("#007B60", "^", ":"),
    "DIAMOND-only": ("#3B4652", "v", (0, (6, 2))),
    "BLASTp-only": ("#9C315C", "P", (0, (4, 1, 1, 1))),
}


def load_data(path):
    scores, counts, hashes = {}, {}, set()
    official = {m: o for m, o, _ in METRICS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            model, aspect, metric, group = (
                row[k] for k in ("model", "aspect", "metric", "bin")
            )
            if model not in STYLES or metric not in official:
                raise ValueError(f"Unexpected model/metric: {model}, {metric}")
            if (
                row["subset_mode"] != "cumulative"
                or row["official_metric"] != official[metric]
                or row["status"] != "official_cafaeval"
            ):
                raise ValueError(
                    f"Inconsistent metric/subset/evaluation definition: {row}"
                )
            value, n = float(row["value"]), int(row["protein_n"])
            if (
                not math.isfinite(value)
                or value < 0
                or n < 1
                or (metric != "smin" and value > 1)
            ):
                raise ValueError("Invalid score or count")
            key = (metric, aspect, model, group)
            if key in scores:
                raise ValueError(f"Duplicate observation: {key}")
            scores[key] = value
            if counts.setdefault((aspect, group), n) != n:
                raise ValueError("Methods do not share the same protein counts")
            if row.get("shared_manifest_sha256"):
                hashes.add(row["shared_manifest_sha256"])
    expected = {
        (m, a, model, group)
        for m in official
        for a, _ in ASPECTS
        for model in STYLES
        for group in THRESHOLDS
    }
    if set(scores) != expected or len(hashes) > 1:
        raise ValueError("Incomplete data or inconsistent shared cohort manifests")
    return scores, counts


def set_scale(ax, values, metric):
    low, high = min(values), max(values)
    if metric == "smin":
        pad, upper = 0.04, math.inf
        steps = [0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10]
    else:
        pad, upper = 0.006, 1
        steps = [0.0025, 0.005, 0.01, 0.02, 0.025, 0.04, 0.05, 0.1, 0.2]
    padding = max(0.11 * (high - low), pad)
    low, high = max(0, low - padding), min(upper, high + padding)
    step = min(steps, key=lambda x: abs((high - low) / x - 5))
    decimals = len(f"{step:.4f}".rstrip("0").partition(".")[2])
    if metric != "smin":
        decimals = max(2, decimals)
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(StrMethodFormatter(f"{{x:.{decimals}f}}"))


def make_figure(scores, counts):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": FONT_SIZES["base"],
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(3, 3, figsize=(22, 18))
    fig.subplots_adjust(
        left=0.075, right=0.96, bottom=0.10, top=0.86, wspace=0.25, hspace=0.72
    )
    for r, (aspect, title) in enumerate(ASPECTS):
        for c, (metric, _, metric_title) in enumerate(METRICS):
            ax, values = axes[r, c], []
            for index, (model, (color, marker, line)) in enumerate(STYLES.items()):
                ys = [scores[metric, aspect, model, group] for group in THRESHOLDS]
                values.extend(ys)
                # Small horizontal offsets retain the source panels' overlapping-marker treatment.
                xs = [i + (index - 2.5) * 0.04 for i in range(4)]
                emphasis = model == "OntoGAR"
                ax.plot(
                    xs,
                    ys,
                    color=color,
                    marker=marker,
                    linestyle=line,
                    markerfacecolor=color if emphasis else "white",
                    markeredgewidth=1.25,
                    markersize=7,
                    linewidth=2.3 if emphasis else 1.7,
                    zorder=4 if emphasis else 3,
                    label={"DIAMOND-only": "DIAMOND", "BLASTp-only": "BLASTp"}.get(
                        model, model
                    ),
                )
            set_scale(ax, values, metric)
            ax.set_xlim(-0.28, 3.28)
            labels = [
                f"≤{group[2:]}\n(n={counts[aspect, group]:,})" for group in THRESHOLDS
            ]
            ax.set_xticks(range(4), labels)
            ax.tick_params(axis="x", labelsize=FONT_SIZES["base"], pad=7)
            ax.set_ylabel(
                (
                    "Semantic distance (lower is better)"
                    if metric == "smin"
                    else "F score (higher is better)"
                ),
                fontsize=FONT_SIZES["axis"],
                labelpad=9,
            )
            ax.set_title(metric_title, fontsize=FONT_SIZES["title"], pad=12)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#D5D9DF", linewidth=0.7)
        # One full-width ontology title groups the three metric plots as a single subfigure.
        left = axes[r, 0].get_position()
        right = axes[r, -1].get_position()
        strip_y, strip_h = left.y1 + 0.044, 0.032
        fig.add_artist(
            Rectangle(
                (left.x0, strip_y),
                right.x1 - left.x0,
                strip_h,
                transform=fig.transFigure,
                facecolor="#FAFAFA",
                edgecolor="black",
                linewidth=1.2,
                clip_on=False,
            )
        )
        fig.text(
            (left.x0 + right.x1) / 2,
            strip_y + strip_h / 2,
            title,
            fontsize=FONT_SIZES["title"],
            ha="center",
            va="center",
        )
        fig.text(
            0.018,
            strip_y + strip_h / 2,
            f"({chr(97 + r)})",
            fontsize=FONT_SIZES["panel"],
            fontweight="bold",
            ha="left",
            va="center",
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.99),
        frameon=False,
        fontsize=FONT_SIZES["legend"],
        columnspacing=1.15,
        handlelength=1.8,
    )
    return fig
