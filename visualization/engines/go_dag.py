import re
import shlex
import subprocess
import textwrap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.path import Path as PlotPath

METHODS = (
    "OntoGAR",
    "DIAMOND",
    "BLAST",
    "DPFunc",
    "DeepGOSE",
    "DeepGOPlus",
    "InterLabelGO+",
)
COLORS = ("#143e63", "#187bbb", "#7aa6d9", "#87bd3b", "#b1d85a", "#ffdc68", "#ff941b")
BADGE_TEXT_COLORS = ("white", "white", "white", "white", "#1a1a1a", "#1a1a1a", "white")


def render_case(case, out, font, dpi):
    """Reference style: crisp Arial 15 pt node text, clear Methods badges, generous box padding."""
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font, "Arial", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    props = FontProperties(family=font, size=15)
    header_props = FontProperties(family=font, size=15, weight="bold")
    measurer = TextToPath()
    width = lambda s, p=props: measurer.get_text_width_height_descent(s, p, False)[0] / 72
    nodes = case["nodes"]
    edges = case["edges"]
    labels = {}
    sizes = {}
    header_h = 0.38
    methods_h = 0.38
    badge_step = 0.295
    methods_gap = 0.12
    for g, n in nodes.items():
        label = "\n".join(textwrap.wrap(n["name"].replace("_", " "), 28))
        lines = label.splitlines()
        header = f"{g} ({n['ia']:.2f})"
        row_width = (
            width("Methods:") + methods_gap + len(n["methods"]) * badge_step
            if n["methods"]
            else width("Methods: No predictions")
        )
        w = max(
            width(header, header_props),
            max(width(line) for line in lines),
            row_width,
        ) + 0.36
        h = header_h + methods_h + len(lines) * 0.26 + 0.18
        labels[g] = label
        sizes[g] = (w, h)
    dot = [
        'digraph G { graph [rankdir=BT,nodesep=.22,ranksep=.38,splines=true]; node [shape=box,fixedsize=true,label=""];'
    ]
    dot += [f'"{g}" [width={w},height={h}];' for g, (w, h) in sizes.items()]
    dot += [f'"{c}" -> "{p}";' for c, p, r in edges]
    dot += ["}"]
    plain = subprocess.run(
        ["dot", "-Tplain"],
        input="\n".join(dot),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    positions = {}
    paths = {}
    for line in plain.splitlines():
        kind, *v = shlex.split(line)
        if kind == "graph":
            gw, gh = map(float, v[1:3])
        elif kind == "node":
            positions[v[0]] = list(map(float, v[1:5]))
        elif kind == "edge":
            coords = list(map(float, v[3 : 3 + 2 * int(v[2])]))
            paths[v[0], v[1]] = list(zip(coords[::2], coords[1::2]))
    legend_w = 2.9
    margin = 0.18
    h = max(gh, 3.8) + 2 * margin
    fig = plt.figure(figsize=(gw + legend_w + 2 * margin, h), facecolor="white")
    ax = fig.add_axes(
        [0, 0, 1, 1], xlim=(-legend_w - margin, gw + margin), ylim=(-margin, h - margin)
    )
    ax.set_axis_off()
    for c, p, relation in edges:
        pts = paths[c, p]
        path = PlotPath(pts, [PlotPath.MOVETO] + [PlotPath.CURVE4] * (len(pts) - 1))
        ax.add_patch(
            FancyArrowPatch(
                path=path,
                arrowstyle="-|>",
                mutation_scale=14,
                lw=0.9,
                color="black",
                linestyle="--" if relation == "part_of" else "-",
                zorder=1,
            )
        )
    for g, (x, y, w, h0) in positions.items():
        n = nodes[g]
        left, bottom, top = x - w / 2, y - h0 / 2, y + h0 / 2
        ax.add_patch(
            Rectangle(
                (left, bottom),
                w,
                h0,
                fc="white",
                ec="black",
                lw=2.2 if n.get("focal") else 0.85,
                zorder=6 if n.get("focal") else 2,
                fill=not n.get("focal"),
            )
        )
        ax.add_patch(
            Rectangle(
                (left, top - header_h), w, header_h, fc="#00759a", ec="black", lw=0.85, zorder=3
            )
        )
        ax.add_patch(
            Rectangle(
                (left, bottom + methods_h),
                w,
                h0 - header_h - methods_h,
                fc="#fffbd0",
                ec="black",
                lw=0.85,
                zorder=3,
            )
        )
        ax.text(
            x,
            top - header_h / 2,
            f"{g} ({n['ia']:.2f})",
            ha="center",
            va="center",
            color="white",
            fontsize=15,
            fontweight="bold",
            fontfamily=font,
            zorder=4,
        )
        ax.text(
            x,
            (top - header_h + bottom + methods_h) / 2,
            labels[g],
            ha="center",
            va="center",
            fontsize=15,
            fontfamily=font,
            linespacing=1.12,
            zorder=4,
        )
        hits = n["methods"]
        row_y = bottom + methods_h / 2
        if not hits:
            ax.text(
                x,
                row_y,
                "Methods: No predictions",
                ha="center",
                va="center",
                fontsize=14,
                fontfamily=font,
                zorder=4,
            )
        else:
            label_w = width("Methods:")
            span = label_w + methods_gap + badge_step * len(hits)
            start = x - span / 2
            ax.text(
                start,
                row_y,
                "Methods:",
                ha="left",
                va="center",
                fontsize=14.5,
                fontweight="bold",
                fontfamily=font,
                color="#222222",
                zorder=4,
            )
            for j, m in enumerate(hits):
                i = METHODS.index(m)
                ax.text(
                    start + label_w + methods_gap + (j + 0.5) * badge_step,
                    row_y,
                    chr(65 + i),
                    fontsize=12,
                    fontweight="bold",
                    fontfamily=font,
                    color=BADGE_TEXT_COLORS[i],
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="circle,pad=.17", fc=COLORS[i], ec="#222222", lw=0.6
                    ),
                    zorder=5,
                )
    for i, m in enumerate(METHODS):
        y = max(gh, 3.8) - 0.18 - 0.38 * i
        ax.text(
            -legend_w + 0.16,
            y,
            chr(65 + i),
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            fontfamily=font,
            color=BADGE_TEXT_COLORS[i],
            bbox=dict(boxstyle="circle,pad=.18", fc=COLORS[i], ec="#222222", lw=0.6),
        )
        ax.text(-legend_w + 0.38, y, m, fontsize=13, fontfamily=font, va="center")
    for i, (rel, style) in enumerate((("is_a", "-"), ("part_of", "--"))):
        y = max(gh, 3.8) - 3.15 - 0.32 * i
        ax.plot(
            [-legend_w + 0.03, -legend_w + 0.49], [y, y], style, color="black", lw=0.95
        )
        ax.text(-legend_w + 0.60, y, rel, fontsize=12, fontfamily=font, va="center")
    gene = (
        re.sub(r"[^A-Za-z0-9_.-]+", "_", case["gene"]).strip("_.") or case["protein_id"]
    )
    stem = f"{gene}_{case['aspect']}"
    try:
        from common import save_publication

        save_publication(
            fig, out, stem, dpi=max(int(dpi), 300), extra_formats=("png", "svg"), close=True
        )
    finally:
        plt.close(fig)
    return stem
