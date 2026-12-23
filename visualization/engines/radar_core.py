"""Arrange selected GO predictors into BP/CC/MF depth/frequency radar panels."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

DEPTH_FREQUENCY_BINS = [
    "Depth-deep",
    "Depth-mid",
    "Depth-shallow",
    "Freq-high",
    "Freq-mid",
    "Freq-low",
]

MODELS = [
    "OntoGAR",
    "DPFunc",
    "DeepGOPlus",
    "DeepGO-SE",
    "InterLabelGO+",
    "BLASTp-only",
    "DIAMOND-only",
]
DEFAULT_MODELS = [
    "OntoGAR",
    "InterLabelGO+",
    "DeepGO-SE",
    "DeepGOPlus",
    "DPFunc",
    "BLASTp-only",
]
DISPLAY_NAMES = {
    "DeepGO-SE": "DeepGOSE",
    "BLASTp-only": "BLAST",
    "DIAMOND-only": "DIAMOND",
}
ALIASES = {
    "DeepGOPus": "DeepGOPlus",
    "BLAST": "BLASTp-only",
    "DIAMOND": "DIAMOND-only",
    "DeepGOSE": "DeepGO-SE",
    "DeepGO_SE": "DeepGO-SE",
    "InterLabelGO_plus": "InterLabelGO+",
    "InterLabelGO-plus": "InterLabelGO+",
}
# Seven colors from the Okabe-Ito palette.
COLORS = dict(
    zip(
        MODELS,
        ["#0072B2", "#009E73", "#CC79A7", "#E69F00", "#D55E00", "#000000", "#56B4E9"],
    )
)
MARKERS = dict(zip(MODELS, ["o", "^", "s", "D", "P", "X", "v"]))
LINESTYLES = dict(
    zip(
        MODELS, ["-", "-", "-.", (0, (3, 1.5)), (0, (5, 1.5, 1, 1.5)), (0, (6, 2)), ":"]
    )
)

# ==================== DATA INPUT / 数据替换区 ====================
# Option 1: --input path/to/stratified_metrics.tsv
# Required columns: aspect, bin, model, fmax, smin_ia.
# Option 2: replace each None with six real values in this exact order:
# Depth-deep, Depth-mid, Depth-shallow, Freq-high, Freq-mid, Freq-low.
# Syntax: DATA['BP']['fmax']['OntoGAR'] = [v1, v2, v3, v4, v5, v6]
# Use the same syntax for every model, metric and aspect; no example scores are supplied.
DATA = {
    aspect: {
        metric: {DISPLAY_NAMES.get(model, model): None for model in MODELS}
        for metric in ("fmax", "smin_ia")
    }
    for aspect in ("BP", "CC", "MF")
}
# ==================== END DATA INPUT ============================


def automatic_ticks(values, metric, tick_count=5):
    """Smallest covering panel interval with decimal-grid arithmetic ticks.

    Fmax uses 0.01 units, Smin 0.1 units. Every tick lies on that grid.
    At equal widths choose the bounds with the most balanced padding.
    """
    raw = np.asarray(values, dtype=float)
    if raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError("Every model/axis value must be present and finite")
    if (
        metric not in ("fmax", "smin_ia")
        or raw.min() < 0
        or (metric == "fmax" and raw.max() > 1)
    ):
        raise ValueError(f"Invalid {metric} values")
    if tick_count not in (4, 5):
        raise ValueError("Use 4 or 5 tick levels")
    unit = 0.01 if metric == "fmax" else 0.1
    low = max(0, int(np.floor(np.nextafter(raw.min() / unit, np.inf))))
    high = int(np.ceil(np.nextafter(raw.max() / unit, -np.inf)))
    divisions = tick_count - 1
    step_units = max(1, (high - low + divisions - 1) // divisions)
    width = divisions * step_units
    candidates = []
    for lower in range(max(0, high - width), low + 1):
        upper = lower + width
        if metric == "fmax" and upper > 100:
            continue
        lo, hi = round(lower * unit, 8), round(upper * unit, 8)
        candidates.append((abs((raw.min() - lo) - (hi - raw.max())), lo, hi))
    if not candidates:
        # A four-level Fmax range covering both 0 and 1 cannot have every
        # tick on a 0.01 grid. Keep complete coverage and equal spacing.
        lo, hi = 0.0, 1.0
    else:
        _, lo, hi = min(candidates)
    return lo, hi, np.linspace(lo, hi, tick_count)


def linear_coordinates(values, metric, interval=None, intervals=4):
    """Use one linear interval and arithmetic ticks across all six axes."""
    raw = values.to_numpy()
    if values.isna().any().any() or not np.isfinite(raw).all():
        raise ValueError("All model/group values must be present and finite")
    if (
        metric not in ("fmax", "smin_ia")
        or raw.min() < 0
        or (metric == "fmax" and raw.max() > 1)
    ):
        raise ValueError(f"Invalid {metric} values")
    if type(intervals) is not int or intervals not in (3, 4):
        raise ValueError("Use three or four intervals (four or five tick levels)")
    minimum, maximum = float(raw.min()), float(raw.max())
    if interval is None:
        lower, upper, ticks = automatic_ticks(raw, metric, intervals + 1)
        step = float(ticks[1] - ticks[0])
    else:
        lower, upper, step = map(float, interval)
        if (
            not np.isfinite([lower, upper, step]).all()
            or lower < 0
            or upper <= lower
            or step <= 0
        ):
            raise ValueError("Manual interval requires 0 <= MIN < MAX and STEP > 0")
        count = (upper - lower) / step
        if not np.isclose(count, round(count), atol=1e-9, rtol=0):
            raise ValueError("The interval width must be an integer multiple of STEP")
        if round(count) not in (3, 4) or (metric == "fmax" and upper > 1):
            raise ValueError("Use four or five ticks within the metric domain")
        ticks = np.linspace(lower, upper, int(round(count)) + 1)
    if minimum < lower - 1e-12 or maximum > upper + 1e-12:
        raise ValueError(
            f"{metric} interval [{lower:g}, {upper:g}] excludes observed values "
            f"[{minimum:g}, {maximum:g}]. Choose a covering interval."
        )
    radii = (
        (values - lower) / (upper - lower)
        if metric == "fmax"
        else (upper - values) / (upper - lower)
    )
    return radii, lower, upper, step, ticks


def plot_composite(
    source=None,
    destination=None,
    font_file=None,
    markers=True,
    ranges=None,
    intervals=4,
    models=None,
    save_figure=True,
):
    models = (
        DEFAULT_MODELS.copy()
        if models is None
        else [ALIASES.get(name, name) for name in models]
    )
    if not models or len(set(models)) != len(models) or set(models) - set(MODELS):
        raise ValueError("Select distinct model names from the supported model list")
    ranges = {} if ranges is None else ranges
    if source is None:
        records = []
        for aspect, panels in DATA.items():
            for model in models:
                label = DISPLAY_NAMES.get(model, model)
                arrays = [panels[metric][label] for metric in ("fmax", "smin_ia")]
                if any(array is None or len(array) != 6 for array in arrays):
                    raise ValueError(
                        "Fill DATA with six real values per model/metric, or provide --input"
                    )
                for i, group in enumerate(DEPTH_FREQUENCY_BINS):
                    records.append(
                        dict(
                            aspect=aspect,
                            model=model,
                            bin=group,
                            fmax=arrays[0][i],
                            smin_ia=arrays[1][i],
                        )
                    )
        metrics = pd.DataFrame(records)
        metrics_path = Path("stratified_metrics.tsv")
    else:
        source = Path(source)
        metrics_path = source / "stratified_metrics.tsv" if source.is_dir() else source
        metrics = pd.read_csv(metrics_path, sep="\t")
    required = {"aspect", "model", "bin", "fmax", "smin_ia"}
    if not required.issubset(metrics.columns):
        raise ValueError(
            f"Missing input columns: {sorted(required-set(metrics.columns))}"
        )
    metrics["model"] = metrics["model"].replace(ALIASES)
    # Filter before bounds and validation so omitted models cannot affect the scale.
    metrics = metrics[
        metrics.model.isin(models)
        & metrics.aspect.isin(("BP", "CC", "MF"))
        & metrics.bin.isin(DEPTH_FREQUENCY_BINS)
    ].copy()
    missing = set(models) - set(metrics.model)
    if missing:
        raise ValueError(
            f"Missing selected models: {sorted(missing)}. Supply a stratified_metrics.tsv "
            "containing their evaluated depth/frequency scores. "
            "Missing scores cannot be inferred from other models."
        )
    if metrics.duplicated(["aspect", "bin", "model"]).any():
        raise ValueError("Duplicate aspect/group/model values in input metrics")
    # Validate all 18 rows per selected model before creating output files.
    for aspect in ("BP", "CC", "MF"):
        for model in models:
            part = metrics[metrics.aspect.eq(aspect) & metrics.model.eq(model)]
            absent = set(DEPTH_FREQUENCY_BINS) - set(part.bin)
            if absent:
                raise ValueError(
                    f"Incomplete selected model {model}/{aspect}: missing {sorted(absent)}"
                )
    for metric in ("fmax", "smin_ia"):
        automatic_ticks(metrics[metric], metric, intervals + 1)
    destination = (
        metrics_path.parent / "figures" if destination is None else Path(destination)
    )
    destination.mkdir(parents=True, exist_ok=True)
    font_file = Path(font_file) if font_file else ROOT / "fonts/arial.ttf"
    if font_file.is_file():
        font_manager.fontManager.addfont(str(font_file))
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 15,
            "axes.titlesize": 15,
            "axes.labelsize": 15,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 15,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )
    bins = DEPTH_FREQUENCY_BINS
    angles = np.linspace(0, 2 * np.pi, len(bins), endpoint=False)
    closed = np.r_[angles, angles[0]]
    fig, axes = plt.subplots(2, 3, figsize=(22, 14), subplot_kw={"projection": "polar"})
    fig.subplots_adjust(
        left=0.075, right=0.935, top=0.86, bottom=0.11, wspace=0.55, hspace=0.65
    )
    records = []
    for column, aspect in enumerate(("BP", "CC", "MF")):
        subset = metrics[metrics.aspect.eq(aspect)]
        for row, metric in enumerate(("fmax", "smin_ia")):
            ax = axes[row, column]
            values = subset.pivot(index="model", columns="bin", values=metric).reindex(
                index=models, columns=bins
            )
            radii, lower, upper, step, ticks = linear_coordinates(
                values, metric, ranges.get((aspect, metric)), intervals
            )
            ax.set_theta_offset(np.pi / 2)
            ax.set_theta_direction(-1)
            ax.set_xticks(angles, bins)
            ax.tick_params(axis="x", pad=11)
            alignments = [
                ("center", "bottom"),
                ("left", "bottom"),
                ("left", "top"),
                ("center", "top"),
                ("right", "top"),
                ("right", "bottom"),
            ]
            for label, (horizontal, vertical) in zip(ax.get_xticklabels(), alignments):
                label.set_horizontalalignment(horizontal)
                label.set_verticalalignment(vertical)
            ax.set_ylim(lower, upper)
            # Reflect Smin in the midpoint so smaller raw error lies farther outward.
            mapped = values if metric == "fmax" else lower + upper - values
            tick_values = ticks if metric == "fmax" else ticks[::-1]
            decimals = next(
                (
                    n
                    for n in range(9)
                    if np.isclose(step, round(step, n), atol=1e-10, rtol=0)
                ),
                3,
            )
            decimals = max(decimals, 2 if metric == "fmax" else 1)
            ax.set_yticks(ticks, [f"{value:.{decimals}f}" for value in tick_values])
            ax.set_rlabel_position(22.5)
            for tick_label in ax.get_yticklabels():
                tick_label.set_bbox(
                    dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.3)
                )
            ax.set_axisbelow("line")
            ax.grid(color="#DCE3E9", alpha=0.75, linewidth=0.6)
            for gridline in ax.get_xgridlines() + ax.get_ygridlines():
                gridline.set_zorder(2)
            ax.spines["polar"].set_color("#7C858E")
            ax.spines["polar"].set_linewidth(0.7)
            for model in [name for name in models if name != "OntoGAR"] + (
                ["OntoGAR"] if "OntoGAR" in models else []
            ):
                own = model == "OntoGAR"
                values_r = mapped.loc[model].to_numpy()
                label = DISPLAY_NAMES.get(model, model)
                ax.plot(
                    closed,
                    np.r_[values_r, values_r[0]],
                    label=label,
                    color=COLORS[model],
                    linewidth=2.4 if own else 1.2,
                    linestyle=LINESTYLES[model],
                    alpha=1,
                    zorder=4 if own else 3,
                    clip_on=False,
                )
                ax.fill(
                    closed,
                    np.r_[values_r, values_r[0]],
                    color=COLORS[model],
                    alpha=0.025 if own else 0.008,
                    zorder=1,
                )
                if markers:
                    ax.scatter(
                        angles,
                        values_r,
                        marker=MARKERS[model],
                        s=28 if own else 19,
                        facecolors=COLORS[model] if own else "white",
                        edgecolors=COLORS[model],
                        linewidths=0.9,
                        zorder=7 if own else 6,
                        clip_on=False,
                    )
                for group in bins:
                    records.append(
                        dict(
                            aspect=aspect,
                            metric=metric,
                            bin=group,
                            model=label,
                            value=values.loc[model, group],
                            radius=radii.loc[model, group],
                            scale="panel_local_linear",
                            tick_step=step,
                            axis_min=lower,
                            axis_max=upper,
                        )
                    )
            if row == 0:
                ax.text(
                    -0.05,
                    1.22,
                    f"({chr(97+column)}) {aspect}",
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                )
            ax.text(
                0.5,
                -0.24,
                "Fmax" if metric == "fmax" else "Smin",
                transform=ax.transAxes,
                ha="center",
                va="top",
            )
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[model],
            linestyle=LINESTYLES[model],
            linewidth=2.4 if model == "OntoGAR" else 1.2,
            marker=MARKERS[model] if markers else None,
            markersize=5,
            markerfacecolor=COLORS[model] if model == "OntoGAR" else "white",
            label=DISPLAY_NAMES.get(model, model),
        )
        for model in models
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(models),
        frameon=False,
        handlelength=2.0,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    pd.DataFrame(records).to_csv(
        destination / "composite_radar_coordinates.tsv", sep="\t", index=False
    )
    suffix = {4: "four_models", 6: "six_models", 7: "seven_models"}.get(
        len(models), f"{len(models)}_models"
    )
    if save_figure:
        fig.savefig(
            destination / f"GO_depth_frequency_{suffix}.svg", dpi=600, facecolor="white"
        )
    plt.close(fig)
    print(f"Saved SVG in {destination.resolve()}", flush=True)
    return fig
