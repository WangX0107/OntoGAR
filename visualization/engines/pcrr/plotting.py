"""Arial rendering for the approved layout; consumes computed tables only."""

from pathlib import Path
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE = "#327B9C"
ORANGE = "#E58B4C"
GREEN = "#3D9D92"
RED = "#B96777"
INK = "#263D47"
GRID = "#E7ECEF"
ASPECTS = ("MF", "BP", "CC")
STAGES = ("stage1", "stage3")
NAMES = ("w/o PCRR", "OntoGAR")


def font_setup(path=None):
    path = path or os.environ.get("PCRR_ARIAL_FONT")
    candidates = (
        [Path(path)]
        if path
        else [
            Path(__file__).parent / "fonts/arial.ttf",
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("/usr/share/fonts/truetype/msttcorefonts/Arial.ttf"),
        ]
    )
    for p in candidates:
        if p.is_file():
            if fm.FontProperties(fname=str(p)).get_name() != "Arial":
                raise ValueError("Font file is not Arial: " + str(p))
            fm.fontManager.addfont(str(p))
            bold = p.with_name("arialbd.ttf")
            if bold.is_file():
                fm.fontManager.addfont(str(bold))
            break
    try:
        actual = fm.findfont(
            fm.FontProperties(family="Arial"), fallback_to_default=False
        )
    except ValueError as exc:
        raise RuntimeError(
            "Arial not found. Supply --font-file /actual/path/arial.ttf or PCRR_ARIAL_FONT. No font substitution."
        ) from exc
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 16,
            "axes.labelsize": 18,
            "axes.titlesize": 19,
            "legend.fontsize": 19,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.1,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.formatter.useoffset": False,
        }
    )
    return actual


def render(data, out, font_file=None, dpi=300):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    font = font_setup(font_file)
    fig = plt.figure(figsize=(20, 12.5), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.065,
        right=0.977,
        bottom=0.075,
        top=0.94,
        wspace=0.26,
        hspace=0.40,
        height_ratios=[1, 1.05],
    )
    from case_layout import plan, draw

    cb = gs[1, 0].get_position(fig)
    top = gs[0, 0].get_position(fig)
    case_plan = plan(
        data["case"]["nodes"], cb.width * 20 * 72, fig.canvas.get_renderer(), fig.dpi
    )
    top_inches = top.height * 12.5
    bottom_inches = max(cb.height * 12.5, case_plan["height"] / 72)
    gap_inches = (top.y0 - cb.y1) * 12.5
    top_margin = (1 - top.y1) * 12.5
    bottom_margin = cb.y0 * 12.5
    figure_height = top_margin + top_inches + gap_inches + bottom_inches + bottom_margin
    fig.set_size_inches(20, figure_height)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.065,
        right=0.977,
        bottom=bottom_margin / figure_height,
        top=1 - top_margin / figure_height,
        wspace=0.26,
        hspace=gap_inches / ((top_inches + bottom_inches) / 2),
        height_ratios=[top_inches, bottom_inches],
    )

    def panel(spec, label):
        b = spec.get_position(fig)
        fig.text(
            b.x0 - 0.036,
            b.y1 + 0.023,
            label,
            fontsize=26,
            fontweight="bold",
            va="bottom",
        )

    def style(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.9)
        ax.tick_params(pad=6)

    panel(gs[0, 0], "a")
    inner = gs[0, 0].subgridspec(1, 3, wspace=0.48)
    for j, a in enumerate(ASPECTS):
        ax = fig.add_subplot(inner[0, j])
        style(ax)
        values = [
            [r["fw"] for r in data["bootstrap"] if r["aspect"] == a and r["stage"] == s]
            for s in STAGES
        ]
        box = ax.boxplot(
            values,
            positions=[0, 1],
            widths=0.51,
            patch_artist=True,
            medianprops={"color": INK, "linewidth": 1.9},
            whiskerprops={"color": "#8297A0"},
            capprops={"color": "#8297A0"},
            flierprops={
                "marker": "o",
                "markersize": 2,
                "markeredgecolor": "#A3B1B7",
                "alpha": 0.3,
            },
        )
        for patch, c in zip(box["boxes"], [BLUE, ORANGE]):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
            patch.set_edgecolor(c)
        observed = [
            next(
                r["fw"]
                for r in data["observed"]
                if r["aspect"] == a and r["stage"] == s
            )
            for s in STAGES
        ]
        ax.scatter(
            [0, 1],
            observed,
            marker="D",
            s=46,
            color=INK,
            edgecolor="white",
            lw=0.8,
            zorder=6,
        )
        ax.set(xticks=[0, 1], xticklabels=NAMES, xlim=(-0.6, 1.6), title=a)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
        if j == 0:
            ax.set_ylabel(r"$F_w$")
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    panel(gs[0, 1], "b")
    inner = gs[0, 1].subgridspec(1, 3, wspace=0.43)
    smin_mode = data.get("b_mode") == "smin"
    depth_mode = data.get("b_mode", "prefix") in ("depth", "smin")
    for j, a in enumerate(ASPECTS):
        ax = fig.add_subplot(inner[0, j])
        style(ax)
        for s, c, ls in zip(STAGES, [BLUE, ORANGE], [(0, (5, 3)), "-"]):
            xkey, ykey = (
                ("depth", "smin")
                if smin_mode
                else ("depth", "fw") if depth_mode else ("k", "sw")
            )
            key = (
                "depth_smin"
                if smin_mode
                else "depth_curves" if depth_mode else "curves"
            )
            rows = sorted(
                [r for r in data[key] if r["aspect"] == a and r["stage"] == s],
                key=lambda r: r[xkey],
            )
            ax.plot(
                [r[xkey] for r in rows],
                [r[ykey] for r in rows],
                color=c,
                ls=(0, (4, 2.5)) if s == "stage1" else "-",
                lw=1.55,
                marker="o" if depth_mode else None,
                ms=3.2,
                mew=0.85,
                mec=c,
                mfc="white" if s == "stage1" else c,
                zorder=4 if s == "stage1" else 3,
            )
        ax.set_xlabel(f"GO depth ({a})" if depth_mode else f"k ({a})")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FormatStrFormatter("%.2f" if depth_mode else "%.1f")
        )
        if j == 0:
            ax.set_ylabel(
                r"$wS_{\min}$"
                if smin_mode and data.get("smin_column") == "s_w"
                else (
                    "Smin"
                    if smin_mode
                    else "Weighted F" if depth_mode else "Weighted semantic distance"
                )
            )
    bb = gs[0, 1].get_position(fig)
    fig.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=1.55, ls=(0, (4, 2.5)), label=NAMES[0]),
            Line2D([0], [0], color=ORANGE, lw=1.55, label=NAMES[1]),
        ],
        loc="lower center",
        bbox_to_anchor=((bb.x0 + bb.x1) / 2, bb.y1 + 0.006),
        ncol=2,
        frameon=False,
        fontsize=19,
        borderaxespad=0,
    )
    panel(gs[1, 0], "c")
    case_ax = fig.add_subplot(gs[1, 0])
    case_texts, case_arrows = draw(
        case_ax, case_plan, data["case"]["edges"], (BLUE, GREEN, RED, INK)
    )
    panel(gs[1, 1], "d")
    ax = fig.add_subplot(gs[1, 1])
    style(ax)
    ax.axvline(0, color="#8E9DA4", lw=1.1, ls=(0, (4, 3)))
    rng = np.random.default_rng(730)
    for a, y in zip(ASPECTS, [3, 2, 1]):
        rows = [r for r in data["samples"] if r["aspect"] == a]
        v = np.array([r["correction_percent"] for r in rows])
        yy = y + rng.uniform(-0.22, 0.22, len(v))
        for mask, c, alpha in [
            (v == 0, "#AEBCC2", 0.2),
            (v < 0, RED, 0.4),
            (v > 0, GREEN, 0.44),
        ]:
            ax.scatter(v[mask], yy[mask], s=10, c=c, alpha=alpha, lw=0)
    ax.set(
        xlim=(-105, 105),
        ylim=(0.5, 3.5),
        yticks=[3, 2, 1],
        yticklabels=ASPECTS,
        xticks=[-100, -50, 0, 50, 100],
        xlabel="PCRR correction (%)",
        ylabel="Ontology",
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    db = gs[1, 1].get_position(fig)
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color=c, lw=0, markersize=6, label=l)
            for c, l in [
                (RED, "PCRR loss"),
                ("#AEBCC2", "Neutral"),
                (GREEN, "PCRR gain"),
            ]
        ],
        loc="lower center",
        bbox_to_anchor=((db.x0 + db.x1) / 2, db.y1 + 0.009),
        ncol=3,
        frameon=False,
        fontsize=19,
        handlelength=0.8,
        borderaxespad=0,
    )
    if data.get("synthetic"):
        fig.text(
            0.5,
            0.006,
            "VALIDATION FIXTURE — NOT EXPERIMENTAL RESULTS",
            ha="center",
            fontsize=12,
            color=RED,
        )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    case_audit = []
    for text, go, kind in case_texts:
        b = case_plan["boxes"][go]
        left = b["x"] - b["width"] / 2
        right = b["x"] + b["width"] / 2
        low = b["y"] - b["height"] / 2
        high = b["y"] + b["height"] / 2
        if kind == "id":
            low = high - b["header"]
        else:
            high -= b["header"]
        lo = case_ax.transData.transform((left, low))
        hi = case_ax.transData.transform((right, high))
        actual = text.get_window_extent(renderer)
        tol = 1.5 * fig.dpi / 72
        fits = (
            actual.x0 >= lo[0] - tol
            and actual.x1 <= hi[0] + tol
            and actual.y0 >= lo[1] - tol
            and actual.y1 <= hi[1] + tol
        )
        if not fits:
            raise RuntimeError("GO text does not fit its box: " + go + "/" + kind)
        case_audit.append(
            dict(
                go_id=go,
                kind=kind,
                original_name=b["row"]["name"],
                display=text.get_text(),
                fits=True,
            )
        )
    import json

    (out / "case_layout_audit.json").write_text(
        json.dumps(
            dict(
                text=case_audit,
                arrows=case_arrows,
                notes="Full labels; underscores displayed as spaces; child-to-parent arrows with separate input ports; no term or edge changes.",
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    from common import save_publication

    save_publication(
        fig,
        out,
        "pcrr_abcd",
        dpi=max(int(dpi), 300),
        extra_formats=("png", "svg"),
        close=False,
    )
    # Source boxes for composition from NEW results: GO label/graph height can
    # differ from the archived figure. Use actual axes bounds, not old pixels.
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    height_pt = fig.get_size_inches()[1] * 72
    bounds = {}
    for label, axes in [("bootstrap", fig.axes[:3]), ("case", [case_ax])]:
        box = Bbox.union([axis.get_tightbbox(renderer) for axis in axes])
        factor = 72 / fig.dpi
        bounds[label] = [
            box.x0 * factor - 8,
            height_pt - box.y1 * factor - 8,
            box.width * factor + 16,
            box.height * factor + 16,
        ]
    (out / "panel_bounds.json").write_text(
        json.dumps(bounds, indent=2), encoding="utf-8"
    )
    fig.savefig(out / "preview.png", dpi=110, facecolor="white")
    from matplotlib.transforms import Bbox

    cb = case_ax.get_position()
    width, height = fig.get_size_inches()
    case_crop = Bbox.from_extents(
        max(0, cb.x0 - 0.04) * width,
        max(0, cb.y0 - 0.01) * height,
        min(1, cb.x1 + 0.01) * width,
        min(1, cb.y1 + 0.06) * height,
    )
    save_publication(
        fig,
        out,
        "case_go_network",
        dpi=max(int(dpi), 300),
        extra_formats=("png", "svg"),
        bbox_inches=case_crop,
        close=False,
    )
    # Verify rendered font families and export all visible text and actual sizes.
    from matplotlib.text import Text

    rows = []
    for t in fig.findobj(match=Text):
        if not t.get_visible() or not t.get_text():
            continue
        face = fm.findfont(t.get_fontproperties(), fallback_to_default=False)
        if fm.FontProperties(fname=face).get_name() != "Arial":
            raise RuntimeError("Non-Arial font found")
        rows.append(dict(text=t.get_text(), size=t.get_fontsize(), font=face))
    import pandas as pd

    pd.DataFrame(rows).to_csv(out / "font_audit.tsv", sep="\t", index=False)
    plt.close(fig)
    return font
