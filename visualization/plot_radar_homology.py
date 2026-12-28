"""Fmax_radar_homology_composite: combine Fmax radar panels (a-c) with homology wFmax curves (d-f)."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
import pandas as pd

from common import ROOT, fonts, save_publication, sha
import homology as homology_engine
import radar as radar_engine
import plot_homology
import plot_radar

ASPECTS = ("BP", "CC", "MF")
MODELS = [
    "OntoGAR",
    "DeepGOPlus",
    "DeepGO-SE",
    "DPFunc",
    "DIAMOND-only",
    "BLASTp-only",
]
STYLES = {
    "OntoGAR": ("#CE495C", "o", "-"),
    "DeepGOPlus": ("#694699", "s", "--"),
    "DeepGO-SE": ("#AE4300", "D", "-."),
    "DPFunc": ("#359C89", "^", ":"),
    "DIAMOND-only": ("#C99458", "v", "--"),
    "BLASTp-only": ("#365473", "P", "-."),
}
LABELS = {"DIAMOND-only": "DIAMOND", "BLASTp-only": "BLASTp"}
MARKER_SIZE = 7
BODY_FONT_SIZE = radar_engine.BODY_FONT_SIZE
AXIS_FONT_SIZE = radar_engine.AXIS_FONT_SIZE
HEADING_FONT_SIZE = radar_engine.HEADING_FONT_SIZE
LEGEND_FONT_SIZE = radar_engine.LEGEND_FONT_SIZE
PANEL_FONT_SIZE = radar_engine.PANEL_FONT_SIZE


def _prepare_radar_source(radar_input, output):
    if radar_input is not None:
        return Path(radar_input)
    source = output / "embedded_stratified_metrics.tsv"
    pd.DataFrame(plot_radar.DATA).to_csv(source, sep="\t", index=False)
    return source


def _prepare_homology_source(homology_input, output):
    if homology_input is not None:
        return Path(homology_input)
    df = pd.DataFrame(plot_homology.DATA)
    if "subset_mode" not in df:
        df["subset_mode"] = "cumulative"
    if "official_metric" not in df:
        df["official_metric"] = df["metric"].map(
            {"fmax": "f", "weighted_fmax": "f_w", "smin": "s_w"}
        )
    if "status" not in df:
        df["status"] = "official_cafaeval"
    source = output / "embedded_homology_metrics.tsv"
    df.to_csv(source, sep="\t", index=False)
    return source


def plot_combined(
    radar_source,
    homology_source,
    output,
    metric="weighted_fmax",
    dpi=600,
    scale_scope="panel",
    radial_transform="density",
    radial_power=1.3,
    stretch_limit=2.0,
    panel_label_size=PANEL_FONT_SIZE,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fonts()

    scores, counts = homology_engine.load_data(Path(homology_source))
    fig = radar_engine.plot_reference(
        radar_source,
        output / "radar_details",
        font_file=ROOT / "fonts/arial.ttf",
        png_dpi=max(int(dpi), 300),
        radial_power=radial_power,
        scale_scope=scale_scope,
        radial_transform=radial_transform,
        stretch_limit=stretch_limit,
        save_outputs=False,
    )

    top_axes = fig.axes[:3]
    for ax in list(fig.axes[3:]):
        fig.delaxes(ax)

    # Match the reference 2x3 canvas (22 x 13 inches).
    fig.set_size_inches(22, 13)
    centers = (0.185, 0.50, 0.815)
    for i, (ax, center) in enumerate(zip(top_axes, centers)):
        ax.set_position([center - 0.12, 0.465, 0.24, 0.33])
        for text in list(ax.texts):
            if text.get_text() in (
                "a",
                "b",
                "c",
                "(a)",
                "(b)",
                "(c)",
                "BP",
                "CC",
                "MF",
                "Fmax",
                "Smin",
            ):
                text.remove()
        fig.text(
            center - 0.135,
            0.894,
            f"({'abc'[i]})",
            ha="left",
            va="center",
            fontsize=panel_label_size,
            fontfamily="Arial",
            fontweight="bold",
            color="#111111",
        )
        fig.text(
            center,
            0.894,
            ASPECTS[i],
            ha="center",
            va="center",
            fontsize=HEADING_FONT_SIZE,
            fontweight="bold",
        )
        fig.text(
            center,
            0.843,
            r"$F_{\max}\,\uparrow$",
            ha="center",
            va="center",
            fontsize=AXIS_FONT_SIZE,
        )

    top_legend = fig.legends[0]
    top_legend.set_bbox_to_anchor((0.5, 0.985))
    for ax in top_axes:
        for markers in ax.collections:
            markers.set_sizes([MARKER_SIZE**2])
    legend_handles = getattr(top_legend, "legend_handles", None)
    if legend_handles is None:
        legend_handles = getattr(top_legend, "legendHandles", [])
    for handle in legend_handles:
        if hasattr(handle, "set_markersize"):
            handle.set_markersize(MARKER_SIZE)

    line_handles = []
    plotted_rows = []
    for col, (aspect, center) in enumerate(zip(ASPECTS, centers)):
        ax = fig.add_axes([center - 0.12, 0.157, 0.24, 0.218])
        values = []
        for model in MODELS:
            color, marker, linestyle = STYLES[model]
            y = [
                scores[metric, aspect, model, group]
                for group in homology_engine.THRESHOLDS
            ]
            values.extend(y)
            for group, val in zip(homology_engine.THRESHOLDS, y):
                plotted_rows.append(
                    dict(
                        model=model,
                        aspect=aspect,
                        bin=group,
                        protein_n=counts[aspect, group],
                        metric=metric,
                        value=val,
                    )
                )
            own = model == "OntoGAR"
            (line,) = ax.plot(
                range(4),
                y,
                color=color,
                linestyle=linestyle,
                marker=marker,
                linewidth=2.4 if own else 1.4,
                markersize=MARKER_SIZE,
                markerfacecolor=color if own else "white",
                markeredgewidth=1.0,
                zorder=5 if own else 3,
                label=LABELS.get(model, model),
            )
            if col == 0:
                line_handles.append(line)
        homology_engine.set_scale(ax, values, metric)
        ax.set_xlim(-0.15, 3.15)
        ax.set_xticks(
            range(4),
            [
                f"≤{b[2:]}\n(n={counts[aspect, b]:,})"
                for b in homology_engine.THRESHOLDS
            ],
        )
        ax.tick_params(axis="both", labelsize=BODY_FONT_SIZE)
        ax.set_ylabel(
            r"$wF_{\max}\,\uparrow$"
            if metric == "weighted_fmax"
            else r"$F_{\max}\,\uparrow$",
            fontsize=AXIS_FONT_SIZE,
            labelpad=8,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D5D9DF", linewidth=0.7)
        fig.text(
            center - 0.135,
            0.404,
            f"({'def'[col]})",
            ha="left",
            va="center",
            fontsize=panel_label_size,
            fontfamily="Arial",
            fontweight="bold",
            color="#111111",
        )
        fig.text(
            center,
            0.404,
            aspect,
            ha="center",
            va="center",
            fontsize=HEADING_FONT_SIZE,
            fontweight="bold",
        )

    bottom_legend = fig.legend(
        handles=line_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=6,
        frameon=False,
        columnspacing=1.5,
        handlelength=2.0,
        handletextpad=0.6,
        fontsize=LEGEND_FONT_SIZE,
    )

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    legend_box = bottom_legend.get_window_extent(renderer)
    for ax in fig.axes[3:]:
        for label in ax.get_xticklabels():
            if legend_box.overlaps(label.get_window_extent(renderer)):
                raise RuntimeError("Bottom legend overlaps the homology tick labels")

    pd.DataFrame(plotted_rows).to_csv(
        output / "homology_plot_values.tsv", sep="\t", index=False
    )
    scale_info = json.loads(
        (output / "radar_details/radial_scale.json").read_text(encoding="utf-8")
    )
    (output / "combined_figure_manifest.json").write_text(
        json.dumps(
            dict(
                radar_input=str(Path(radar_source).resolve()),
                radar_sha256=sha(radar_source),
                homology_input=str(Path(homology_source).resolve()),
                homology_sha256=sha(homology_source),
                radar_metric="fmax",
                homology_metric=metric,
                radar_scale_scope=scale_scope,
                radar_scale=scale_info["type"],
                radar_transform=radial_transform,
                radial_power=radial_power if radial_transform == "power" else None,
                max_local_stretch=stretch_limit
                if radial_transform == "density"
                else None,
                figure_inches=[22, 13],
                panel_label_format="(a)-(f)",
                panel_label_fontsize=panel_label_size,
                body_fontsize=BODY_FONT_SIZE,
                axis_fontsize=AXIS_FONT_SIZE,
                heading_fontsize=HEADING_FONT_SIZE,
                legend_fontsize=LEGEND_FONT_SIZE,
                marker_size_pt=MARKER_SIZE,
                layout="a-c: Fmax radars (BP/CC/MF); d-f: cumulative homology wFmax (BP/CC/MF); homology legend below d-f",
                raw_values_changed=False,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    save_publication(
        fig,
        output,
        "Fmax_radar_homology_composite",
        dpi=max(int(dpi), 300),
        extra_formats=("svg", "png"),
        close=True,
    )
    print(f"Saved composite TIFF/EPS/PDF (+SVG/PNG) in {output.resolve()}")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--radar", type=Path, help="Optional external stratified_metrics.tsv")
    p.add_argument(
        "--homology", type=Path, help="Optional external homology_metrics.tsv"
    )
    p.add_argument(
        "--output", type=Path, default=ROOT / "outputs/radar_homology"
    )
    p.add_argument(
        "--homology-metric",
        choices=("weighted_fmax", "fmax"),
        default="weighted_fmax",
    )
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--scale-scope", choices=("panel", "axis"), default="panel")
    p.add_argument(
        "--radial-transform", choices=("density", "power"), default="density"
    )
    p.add_argument("--radial-power", type=float, default=1.3)
    p.add_argument("--stretch-limit", type=float, default=2.0)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    radar_source = _prepare_radar_source(a.radar, a.output)
    homology_source = _prepare_homology_source(a.homology, a.output)
    plot_combined(
        radar_source,
        homology_source,
        a.output,
        metric=a.homology_metric,
        dpi=a.dpi,
        scale_scope=a.scale_scope,
        radial_transform=a.radial_transform,
        radial_power=a.radial_power,
        stretch_limit=a.stretch_limit,
    )


if __name__ == "__main__":
    main()
