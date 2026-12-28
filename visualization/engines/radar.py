"""Reference-style DPFunc/InterLabelGO+/DIAMOND/OntoGAR GO radars."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import radar_core as core

MODELS = ["DPFunc", "InterLabelGO+", "DIAMOND", "OntoGAR"]
COLORS = {
    "DPFunc": "#359C89",
    "InterLabelGO+": "#365473",
    "DIAMOND-only": "#C99458",
    "OntoGAR": "#CE495C",
}
MARKERS = {"DPFunc": "D", "InterLabelGO+": "P", "DIAMOND-only": "v", "OntoGAR": "o"}
STYLES = {"DPFunc": "-.", "InterLabelGO+": "-", "DIAMOND-only": "--", "OntoGAR": "-"}
RING_COLORS = {
    "Depth-deep": "#C4D5B8",
    "Depth-mid": "#E8B8BD",
    "Depth-shallow": "#F0CFAB",
    "Freq-high": "#BDBADA",
    "Freq-mid": "#AACBD9",
    "Freq-low": "#A6D0C7",
}
RING_LABELS = {
    "Depth-deep": "Deep",
    "Depth-mid": "Mid depth",
    "Depth-shallow": "Shallow",
    "Freq-high": "High freq.",
    "Freq-mid": "Mid freq.",
    "Freq-low": "Low freq.",
}

# Unified manuscript typography: Arial body 16, axis 18, heading & legend 19,
# bold parenthesized panel letters 26 pt. Geometry and scores are unchanged.
BODY_FONT_SIZE = 16
AXIS_FONT_SIZE = 18
HEADING_FONT_SIZE = 19
LEGEND_FONT_SIZE = 19
PANEL_FONT_SIZE = 26


def nonlinear_radius(value, lower, upper, metric, power):
    u = (
        (np.asarray(value) - lower) / (upper - lower)
        if metric == "fmax"
        else (upper - np.asarray(value)) / (upper - lower)
    )
    if isinstance(power, BoundedDensityMap):
        return power.forward(np.clip(u, 0, 1))
    if (
        not np.isfinite(power)
        or power <= 0
        or np.any(u < -1e-10)
        or np.any(u > 1 + 1e-10)
    ):
        raise ValueError(
            "Power must be positive and values must lie within the panel range"
        )
    return np.clip(u, 0, 1) ** power


def inverse_radius(radius, lower, upper, metric, power):
    u = (
        power.inverse(radius)
        if isinstance(power, BoundedDensityMap)
        else np.asarray(radius) ** (1 / power)
    )
    return (
        lower + (upper - lower) * u if metric == "fmax" else upper - (upper - lower) * u
    )


class BoundedDensityMap:
    """Pool all methods and spokes; expand dense regions with bounded slopes.

    The derivative is in [1/limit, limit] relative to a linear panel scale.
    No model identities or per-axis ranges enter this fit; ties stay tied.
    """

    def __init__(self, values, limit=2.0):
        if not np.isfinite(limit) or not 1 <= limit <= 2:
            raise ValueError("Stretch limit must be between 1 and 2")
        u = np.sort(np.asarray(values, dtype=float))
        self.limit = float(limit)
        self.x = np.unique(np.r_[0.0, np.quantile(u, np.linspace(0.1, 0.9, 9)), 1.0])
        positions, counts = np.unique(u, return_counts=True)
        mid_cdf = (np.cumsum(counts) - counts / 2) / len(u)
        target = 0.35 * self.x + 0.65 * np.interp(
            self.x, positions, mid_cdf, left=0.0, right=1.0
        )
        target[0], target[-1] = 0.0, 1.0
        width = np.diff(self.x)
        slopes = np.diff(target) / width
        lo, hi = 0.0, 1.0
        while np.dot(np.clip(hi * slopes, 1 / limit, limit), width) < 1 - 1e-12:
            hi *= 2
        for _ in range(80):
            mid = (lo + hi) / 2
            if np.dot(np.clip(mid * slopes, 1 / limit, limit), width) < 1:
                lo = mid
            else:
                hi = mid
        self.slopes = np.clip((lo + hi) / 2 * slopes, 1 / limit, limit)
        self.y = np.r_[0.0, np.cumsum(width * self.slopes)]
        self.y[-1] = 1.0

    def forward(self, u):
        return np.interp(u, self.x, self.y)

    def inverse(self, radius):
        return np.interp(radius, self.y, self.x)


def axis_bounds(values, metric):
    """Fit all methods on one axis, with 10% padding and outward rounding."""
    raw = np.asarray(values, dtype=float)
    if raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError("Missing/nonfinite axis scores")
    minimum, maximum = float(raw.min()), float(raw.max())
    if minimum < 0 or (metric == "fmax" and maximum > 1):
        raise ValueError("Metric outside its valid domain")
    span = max(maximum - minimum, 0.002 if metric == "fmax" else 0.02)
    unit = 10.0 ** np.floor(np.log10(span / 20.0))
    lower = max(0.0, np.floor((minimum - 0.1 * span) / unit) * unit)
    upper = np.ceil((maximum + 0.1 * span) / unit) * unit
    if metric == "fmax":
        upper = min(1.0, upper)
    return float(lower), float(upper)


def plot_reference(
    source,
    output,
    font_file=None,
    ticks=5,
    ranges=None,
    png_dpi=600,
    radial_power=1.3,
    scale_scope="panel",
    radial_transform="power",
    stretch_limit=2.0,
    save_outputs=True,
):
    """Shared method mapping on each axis; axis or panel scope is explicit."""
    if scale_scope not in ("axis", "panel"):
        raise ValueError("Scale scope must be axis or panel")
    if scale_scope == "axis" and ranges:
        raise ValueError(
            "--range defines panel bounds; use --scale-scope panel with --range"
        )
    if radial_transform not in ("power", "density") or (
        radial_transform == "density" and scale_scope != "panel"
    ):
        raise ValueError("Bounded density transformation requires a shared panel scale")
    if not np.isfinite(radial_power) or radial_power <= 0:
        raise ValueError("--radial-power must be positive and finite")
    source = Path(source)
    if source.is_dir():
        source = source / "stratified_metrics.tsv"
    source_table = pd.read_csv(source, sep="\t")
    axis_labels = {}
    if "axis_label" in source_table:
        labeled = source_table[["aspect", "bin", "axis_label"]].drop_duplicates()
        expected = {
            (aspect, group)
            for aspect in ("BP", "CC", "MF")
            for group in core.DEPTH_FREQUENCY_BINS
        }
        if (
            labeled.axis_label.isna().any()
            or labeled.duplicated(["aspect", "bin"]).any()
            or set(zip(labeled.aspect, labeled.bin)) != expected
        ):
            raise ValueError(
                "Expected one axis label per aspect and bin, shared across the models"
            )
        axis_labels = {
            (aspect, group): label
            for aspect, group, label in labeled.itertuples(index=False, name=None)
        }
    output = Path(output)
    bold_font = (
        Path(font_file).parent if font_file else ROOT / "fonts"
    ) / "arialbd.ttf"
    if bold_font.is_file():
        font_manager.fontManager.addfont(str(bold_font))
    snapshots = [d.copy() for d in (core.COLORS, core.MARKERS, core.LINESTYLES)]
    try:
        core.COLORS.update(COLORS)
        core.MARKERS.update(MARKERS)
        core.LINESTYLES.update(STYLES)
        fig = core.plot_composite(
            source,
            output,
            font_file=font_file,
            models=MODELS,
            intervals=ticks - 1,
            ranges=ranges,
            save_figure=False,
        )
    finally:
        for target, snapshot in zip(
            (core.COLORS, core.MARKERS, core.LINESTYLES), snapshots
        ):
            target.clear()
            target.update(snapshot)

    plt.rcParams.update(
        {"font.size": BODY_FONT_SIZE, "legend.fontsize": LEGEND_FONT_SIZE}
    )
    fig.set_size_inches(20, 14.8)
    fig.subplots_adjust(
        left=0.055, right=0.945, top=0.815, bottom=0.085, wspace=0.38, hspace=0.85
    )
    audit_path = output / "composite_radar_coordinates.tsv"
    audit = pd.read_csv(audit_path, sep="\t")
    audit = audit.rename(columns={"tick_step": "linear_bound_tick_step"})
    if axis_labels:
        audit["axis_label"] = [
            axis_labels[(aspect, group)]
            for aspect, group in zip(audit.aspect, audit.bin)
        ]
    audit["linear_radius"] = audit["radius"]
    audit["radial_power"] = radial_power
    audit["scale"] = (
        "axis_independent_power" if scale_scope == "axis" else "panel_shared_power"
    )
    if radial_transform == "density":
        audit["scale"] = "panel_shared_bounded_density"
        audit["radial_power"] = np.nan
    tick_records = []
    mapping_records = []
    for i, ax in enumerate(fig.axes):
        for text in list(ax.texts):
            text.remove()
        ax.set_xticklabels([])
        aspect = ("BP", "CC", "MF")[i % 3]
        metric = "fmax" if i < 3 else "smin_ia"
        mask = audit.aspect.eq(aspect) & audit.metric.eq(metric)
        panel = audit.loc[mask]
        transform = radial_power
        if radial_transform == "density":
            lower, upper = panel.iloc[0][["axis_min", "axis_max"]]
            u = nonlinear_radius(panel.value.to_numpy(), lower, upper, metric, 1.0)
            transform = BoundedDensityMap(u, stretch_limit)
            mapping_records.append(
                dict(
                    aspect=aspect,
                    metric=metric,
                    normalized_raw_knots=transform.x.tolist(),
                    radius_knots=transform.y.tolist(),
                    slopes=transform.slopes.tolist(),
                )
            )
        for group in core.DEPTH_FREQUENCY_BINS:
            axis_mask = mask & audit.bin.eq(group)
            lower, upper = (
                axis_bounds(audit.loc[axis_mask, "value"], metric)
                if scale_scope == "axis"
                else panel.iloc[0][["axis_min", "axis_max"]]
            )
            audit.loc[axis_mask, "axis_min"] = lower
            audit.loc[axis_mask, "axis_max"] = upper
            audit.loc[axis_mask, "linear_radius"] = nonlinear_radius(
                audit.loc[axis_mask, "value"].to_numpy(), lower, upper, metric, 1.0
            )
            audit.loc[axis_mask, "radius"] = nonlinear_radius(
                audit.loc[axis_mask, "value"].to_numpy(),
                lower,
                upper,
                metric,
                transform,
            )
        # Rebuild all data artists so line, marker and fill use the exact same map.
        for artist in list(ax.lines) + list(ax.collections) + list(ax.patches):
            artist.remove()
        ax.set_ylim(0, 1)
        angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        closed = np.r_[angles, angles[0]]
        for model in ("DPFunc", "InterLabelGO+", "DIAMOND-only", "OntoGAR"):
            label = core.DISPLAY_NAMES.get(model, model)
            data = (
                audit.loc[mask & audit.model.eq(label)]
                .set_index("bin")
                .reindex(core.DEPTH_FREQUENCY_BINS)
            )
            r = data.radius.to_numpy()
            own = model == "OntoGAR"
            ax.fill(
                closed,
                np.r_[r, r[0]],
                color=COLORS[model],
                alpha=0.025 if own else 0.005,
                zorder=1,
            )
            ax.plot(
                closed,
                np.r_[r, r[0]],
                color=COLORS[model],
                linestyle=STYLES[model],
                linewidth=2.4 if own else 1.2,
                label=label,
                zorder=4 if own else 3,
                clip_on=False,
            )
            ax.scatter(
                angles,
                r,
                marker=MARKERS[model],
                s=28 if own else 19,
                facecolors=COLORS[model] if own else "white",
                edgecolors=COLORS[model],
                linewidths=0.9,
                zorder=7 if own else 6,
                clip_on=False,
            )
        # Equally spaced physical rings represent NON-equally spaced raw values.
        ring_radii = np.linspace(1 / ticks, 1.0, ticks)
        ax.set_yticks(ring_radii, [""] * ticks)
        # Reference-style sparse labels: two raw-value ticks on EACH spoke.
        labeled_radii = (ring_radii[1], ring_radii[-2])
        for theta, group in zip(angles, core.DEPTH_FREQUENCY_BINS):
            lower, upper = audit.loc[
                mask & audit.bin.eq(group), ["axis_min", "axis_max"]
            ].iloc[0]
            digits = 3 if metric == "fmax" else 2
            while (
                digits < 8
                and len(
                    {
                        f"{float(inverse_radius(r, lower, upper, metric, transform)):.{digits}f}"
                        for r in labeled_radii
                    }
                )
                < 2
            ):
                digits += 1
            rotation = (-np.degrees(theta) + 90) % 180 - 90
            for radius in ring_radii:
                value = float(inverse_radius(radius, lower, upper, metric, transform))
                tick_records.append(
                    dict(
                        aspect=aspect,
                        metric=metric,
                        bin=group,
                        radius=radius,
                        raw_value=value,
                        labeled=(
                            (group == core.DEPTH_FREQUENCY_BINS[0])
                            if scale_scope == "panel"
                            else radius in labeled_radii
                        ),
                        label_angle_deg=(
                            22.5 if scale_scope == "panel" else float(np.degrees(theta))
                        ),
                    )
                )
                if scale_scope == "panel" or radius not in labeled_radii:
                    continue
                ax.text(
                    theta,
                    radius,
                    f"{value:.{digits}f}",
                    ha="center",
                    va="center",
                    rotation=rotation,
                    rotation_mode="anchor",
                    color="#53636E",
                    fontsize=BODY_FONT_SIZE,
                    zorder=10,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.4),
                )
        ax.spines["polar"].set_color("#C5CFD8")
        ax.spines["polar"].set_linewidth(0.55)
        ax.xaxis.grid(True, color="#CED6DC", linewidth=0.6, linestyle="-")
        ax.yaxis.grid(True, color="#C3CED6", linewidth=0.6, linestyle="--")
        if scale_scope == "panel":
            lower, upper = panel.iloc[0][["axis_min", "axis_max"]]
            values = inverse_radius(ring_radii, lower, upper, metric, transform)
            digits = 3 if metric == "fmax" else 2
            while digits < 8 and len({f"{value:.{digits}f}" for value in values}) < len(
                values
            ):
                digits += 1
            ax.set_yticks(ring_radii, [f"{value:.{digits}f}" for value in values])
        ax.set_rlabel_position(22.5 if scale_scope == "panel" else 15)
        ax.tick_params(axis="y", colors="#53636E", labelsize=BODY_FONT_SIZE, pad=3)
        for label in ax.get_yticklabels():
            label.set_zorder(10)
            label.set_bbox(
                dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.4)
            )
        # Ring and labels use normalized axis radii so real-data limits remain
        # exactly as computed. Each segment is centered on its original axis.
        for theta, group in zip(
            np.linspace(0, 2 * np.pi, 6, endpoint=False), core.DEPTH_FREQUENCY_BINS
        ):
            ax.bar(
                theta,
                0.13,
                width=np.pi / 3,
                bottom=1.025,
                transform=ax.get_xaxis_transform(),
                color=RING_COLORS[group],
                edgecolor="white",
                linewidth=0.8,
                align="center",
                clip_on=False,
                zorder=0,
            )
            rotation = -np.degrees(theta)
            if rotation < -90:
                rotation += 180
            if rotation < -90:
                rotation += 180
            axis_label = axis_labels.get((aspect, group), RING_LABELS[group])
            if group.startswith("Freq-"):
                axis_label = axis_label.replace(">=", "≥").replace("-", "–")
            ax.text(
                theta,
                1.09,
                axis_label,
                transform=ax.get_xaxis_transform(),
                rotation=rotation,
                rotation_mode="anchor",
                ha="center",
                va="center",
                fontsize=BODY_FONT_SIZE,
                clip_on=False,
                zorder=11,
            )
        ax.text(
            -0.1,
            1.47,
            f"({chr(97+i)})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=PANEL_FONT_SIZE,
            fontfamily="Arial",
            fontweight="bold",
            color="#111111",
            clip_on=False,
            zorder=12,
        )
        if i < 3:
            ax.text(
                0.5,
                1.47,
                ("BP", "CC", "MF")[i],
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=HEADING_FONT_SIZE,
                fontweight="bold",
            )
        # Keep the established metric wording without adding a scale footnote.
        ax.text(
            0.5,
            1.24,
            "Fmax" if i < 3 else "Smin",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=AXIS_FONT_SIZE,
        )

    for legend in list(fig.legends):
        legend.remove()
    canonical = ["DPFunc", "InterLabelGO+", "DIAMOND-only", "OntoGAR"]
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[m],
            marker=MARKERS[m],
            linestyle=STYLES[m],
            linewidth=2.4 if m == "OntoGAR" else 1.2,
            markersize=7,
            markerfacecolor=COLORS[m] if m == "OntoGAR" else "white",
            label=core.DISPLAY_NAMES.get(m, m),
        )
        for m in canonical
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        handlelength=2.5,
        columnspacing=2.4,
    )
    stem = output / "models_radar"
    audit.to_csv(audit_path, sep="\t", index=False)
    pd.DataFrame(tick_records).to_csv(
        output / "radial_tick_values.tsv", sep="\t", index=False
    )
    (output / "radial_scale.json").write_text(
        json.dumps(
            dict(
                type=(
                    "panel_shared_bounded_density"
                    if radial_transform == "density"
                    else (
                        "axis_independent_power"
                        if scale_scope == "axis"
                        else "panel_shared_monotonic_power"
                    )
                ),
                power=radial_power if radial_transform == "power" else None,
                max_local_stretch=(
                    stretch_limit if radial_transform == "density" else None
                ),
                mappings=mapping_records,
                tick_label_layout=(
                    "one shared radial label column at 22.5 degrees"
                    if scale_scope == "panel"
                    else "per-spoke labels"
                ),
                source=str(Path(source).resolve()),
                fmax=(
                    "r=monotone_piecewise_map((value-min)/(max-min))"
                    if radial_transform == "density"
                    else "r=((value-min)/(max-min))**power"
                ),
                smin=(
                    "r=monotone_piecewise_map((max-value)/(max-min))"
                    if radial_transform == "density"
                    else "r=((max-value)/(max-min))**power"
                ),
                labels=(
                    "inverse transform in original units; each axis has its own range"
                    if scale_scope == "axis"
                    else "inverse transform in original units; shared panel range"
                ),
                limits=(
                    "all four methods, 10% raw-span padding and outward rounding"
                    if scale_scope == "axis"
                    else "panel pooled"
                ),
                raw_scores_changed=False,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    if save_outputs:
        from common import save_publication

        save_publication(
            fig,
            output,
            "models_radar",
            dpi=max(int(png_dpi), 300),
            extra_formats=("svg", "png"),
            close=True,
        )
        print(f"Saved publication TIFF/EPS/PDF (+SVG/PNG) in {output.resolve()}")
    return fig
