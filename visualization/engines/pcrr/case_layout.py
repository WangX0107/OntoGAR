"""Physical-size GO boxes: complete labels at Arial 16 pt and visible arrow gaps."""

import numpy as np
from matplotlib import font_manager as fm


def wrap_name(name, max_width_pt, renderer, dpi):
    text = " ".join(name.replace("_", " ").split())
    prop = fm.FontProperties(family="Arial", size=16)

    def width(s):
        return (
            renderer.get_text_width_height_descent(s, prop, ismath=False)[0] * 72 / dpi
        )

    lines = []
    current = ""
    for word in text.split():
        trial = (current + " " + word).strip()
        if width(trial) <= max_width_pt:
            current = trial
            continue
        if current:
            lines.append(current)
            current = ""
        for ch in word:
            if current and width(current + ch) > max_width_pt:
                lines.append(current)
                current = ""
            current += ch
    if current:
        lines.append(current)
    return lines or [""]


def plan(nodes, width_pt, renderer, dpi):
    levels = sorted({r["level"] for r in nodes})
    max_columns = max(sum(r["level"] == l for r in nodes) for l in levels)
    padding = 14.0
    gap_x = 20.0
    box_width = min(
        184.0, (width_pt - 2 * padding - gap_x * (max_columns - 1)) / max_columns
    )
    if box_width < 104:
        raise ValueError(
            "Too many GO nodes per row for Arial 16 pt; use a smaller case subgraph."
        )
    boxes = {}
    heights = {}
    for r in nodes:
        lines = wrap_name(r["name"], box_width - 18, renderer, dpi)
        body_h = max(30.0, len(lines) * 19.5 + 12.0)
        boxes[r["go_id"]] = dict(
            row=r,
            lines=lines,
            width=box_width,
            height=24.0 + body_h,
            header=24.0,
            body=body_h,
        )
    for l in levels:
        heights[l] = max(boxes[r["go_id"]]["height"] for r in nodes if r["level"] == l)
    gap_y = 30.0
    total = 28.0 + sum(heights.values()) + gap_y * (len(levels) - 1)
    top = total - 14.0
    for l in levels:
        row = sorted([r for r in nodes if r["level"] == l], key=lambda r: r["go_id"])
        xs = (
            [width_pt / 2]
            if len(row) == 1
            else np.linspace(
                padding + box_width / 2, width_pt - padding - box_width / 2, len(row)
            )
        )
        center_y = top - heights[l] / 2
        for x, r in zip(xs, row):
            boxes[r["go_id"]].update(x=float(x), y=center_y)
        top -= heights[l] + gap_y
    return dict(boxes=boxes, width=width_pt, height=total)


def draw(ax, layout, edges, colors):
    from matplotlib.patches import Rectangle, FancyArrowPatch
    from matplotlib.path import Path
    import matplotlib.patheffects as effects

    blue, green, red, ink = colors
    ax.set(xlim=(0, layout["width"]), ylim=(0, layout["height"]))
    ax.axis("off")
    boxes = layout["boxes"]
    incoming = {}
    for child, parent in edges:
        incoming.setdefault(parent, []).append(child)
    arrows = []
    for parent, children in incoming.items():
        children = sorted(children, key=lambda g: boxes[g]["x"])
        pb = boxes[parent]
        ports = (
            np.linspace(-pb["width"] * 0.29, pb["width"] * 0.29, len(children))
            if len(children) > 1
            else [0.0]
        )
        for rank, (child, port) in enumerate(zip(children, ports)):
            cb = boxes[child]
            start = (cb["x"], cb["y"] + cb["height"] / 2 + 2.5)
            end = (pb["x"] + float(port), pb["y"] - pb["height"] / 2 - 3.5)
            if end[1] <= start[1] + 12:
                raise ValueError("GO arrow gap is too small; layout must be expanded.")
            middle = start[1] + (end[1] - start[1]) * (
                0.35 + 0.3 * (rank / (len(children) - 1) if len(children) > 1 else 0.5)
            )
            vertices = [start, (start[0], middle), (end[0], middle), end]
            path = Path(vertices, [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO])
            patch = FancyArrowPatch(
                path=path,
                arrowstyle="-|>",
                mutation_scale=13,
                lw=1.45,
                color=ink,
                zorder=1,
                capstyle="round",
                joinstyle="round",
            )
            patch.set_path_effects(
                [effects.Stroke(linewidth=3.5, foreground="white"), effects.Normal()]
            )
            ax.add_patch(patch)
            arrows.append(dict(child=child, parent=parent, vertices=vertices))
    texts = []
    for go, b in boxes.items():
        row = b["row"]
        state = row["state"]
        good = state in ("added_supported", "deleted_unsupported")
        bad = state in ("added_unsupported", "deleted_supported")
        edge = green if good else red if bad else ink
        header = "#99CFC5" if good else "#E6BCC4" if bad else "#AFCFE5"
        x, y, w, h = b["x"], b["y"], b["width"], b["height"]
        lower = y - h / 2
        upper = y + h / 2
        ax.add_patch(
            Rectangle((x - w / 2, lower), w, h, fc="white", ec="none", zorder=3)
        )
        ax.add_patch(
            Rectangle(
                (x - w / 2, upper - b["header"]),
                w,
                b["header"],
                fc=header,
                ec="none",
                zorder=4,
            )
        )
        ax.plot(
            [x - w / 2, x + w / 2],
            [upper - b["header"]] * 2,
            color=edge,
            lw=1,
            zorder=5,
        )
        ax.add_patch(
            Rectangle(
                (x - w / 2, lower),
                w,
                h,
                fc="none",
                ec=edge,
                lw=1.35,
                ls="--" if state.startswith("deleted") else "-",
                zorder=6,
            )
        )
        texts.append(
            (
                ax.text(
                    x,
                    upper - b["header"] / 2,
                    go,
                    ha="center",
                    va="center",
                    fontsize=16,
                    zorder=7,
                ),
                go,
                "id",
            )
        )
        texts.append(
            (
                ax.text(
                    x,
                    lower + b["body"] / 2,
                    "\n".join(b["lines"]),
                    ha="center",
                    va="center",
                    fontsize=16,
                    linespacing=1.2,
                    zorder=7,
                ),
                go,
                "name",
            )
        )
    return texts, arrows
