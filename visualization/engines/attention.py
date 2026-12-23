"""Render sealed Full attention matrices and their original GO positions."""

from __future__ import annotations

import csv
from pathlib import Path
import textwrap

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

from biology_common import Ontology, dump, sha, read_json

ASPECT_ORDER = ("BP", "MF", "CC")
COLORS = dict(BP="#7560A9", MF="#2B83BA", CC="#B7812C")
KIND = "full_go_attention_v1"


def write_table(path, rows, columns):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_collection(folder):
    manifest = read_json(folder / "collection_manifest.json")
    if (
        manifest.get("kind") != KIND
        or manifest.get("status") != "complete"
        or manifest.get("synthetic")
    ):
        raise ValueError("Require completed real Full attention collection")
    for name, expected in manifest["outputs"].items():
        if sha(folder / name) != expected:
            raise ValueError("Modified collection output: " + name)
    if sha(manifest["obo_path"]) != manifest["obo_sha256"]:
        raise ValueError("Collected ontology changed")
    cases = []
    for aspect in manifest["cases"]:
        case = read_json(folder / (aspect + "_case.json"))
        with np.load(
            folder / (aspect + "_attention.npz"), allow_pickle=False
        ) as archive:
            case["arrays"] = {key: archive[key].copy() for key in archive.files}
        cases.append(case)
    return manifest, cases, Ontology(manifest["obo_path"])


def attention_edges(case, top_k):
    """Fixed per-query sparsification for display only. No new normalization."""
    matrix = case["arrays"]["attention"]
    visible = case["arrays"]["visible"]
    edges = []
    for q in range(len(matrix)):
        candidates = range(len(matrix)) if case.get("aggregate") else range(q)
        keys = [k for k in candidates if k != q and visible[q, k] and matrix[q, k] > 0]
        keys.sort(key=lambda k: (-float(matrix[q, k]), k))
        for k in keys[:top_k] if top_k else keys:
            edges.append((q, k, float(matrix[q, k])))
    return edges


def configure_font(font_path, size):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    if not font_path.is_file():
        raise FileNotFoundError(
            "Font file missing; provide --font-file. No silent font substitution: "
            + str(font_path)
        )
    font_manager.fontManager.addfont(str(font_path))
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": size,
            "axes.labelsize": size,
            "xtick.labelsize": size,
            "ytick.labelsize": size,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )
    return family


def node_label(node, mode, wrap=32):
    if mode == "none":
        return ""
    # Positions disambiguate repeated GO IDs and match TSV/NPZ identities.
    identity = (
        f"{node['position']}  {node['go_id']}" if "position" in node else node["go_id"]
    )
    return (
        identity
        if mode == "id"
        else identity + "\n" + textwrap.fill(node["name"], wrap, break_long_words=False)
    )


def save_figure(fig, folder, stem, args):
    from common import save_publication

    extra = tuple(
        ext for ext in args.formats if ext not in ("pdf", "eps", "tiff", "tif")
    )
    save_publication(
        fig,
        folder,
        stem,
        dpi=max(int(args.dpi), 300),
        extra_formats=extra,
        bbox_inches="tight",
        pad_inches=0.16,
        close=True,
    )


def draw_heatmap(case, out, vmax, args):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    matrix = np.where(
        case["arrays"]["visible"], case["arrays"]["attention"] * 100, np.nan
    )
    labels = [node_label(node, args.labels) for node in case["nodes"]]
    line_n = max((len(label.splitlines()) for label in labels), default=1)
    cell = max(0.52, line_n * args.font_size * 1.2 / 72 + 0.08)
    side = max(3, len(matrix) * cell)
    fig, ax = plt.subplots(figsize=(side + 1.5, side + 0.5))
    cmap = LinearSegmentedColormap.from_list(
        "red_blue_attention", ["#2166AC", "#F7F7F7", "#B2182B"]
    ).with_extremes(bad="#E8EAEE")
    image = ax.imshow(
        matrix, cmap=cmap, norm=Normalize(0, vmax * 100), interpolation="none"
    )
    if args.labels == "none":
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_xticks(range(len(matrix)), labels, rotation=90)
        ax.set_yticks(range(len(matrix)), labels)
        ax.tick_params(length=0, pad=7, labelsize=args.font_size)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if args.cell_values:
        for q in range(len(matrix)):
            for k in range(len(matrix)):
                if not np.isfinite(matrix[q, k]):
                    continue
                value = matrix[q, k]
                ax.text(
                    k,
                    q,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=args.font_size,
                    color=(
                        "white" if value > 80 * vmax or value < 20 * vmax else "#18334F"
                    ),
                )
    if not args.no_colorbar:
        cb = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.05)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=args.font_size)
        # Values are in percent; the unit is documented in rendering_manifest.json.
    save_figure(fig, out, "attention_" + case["aspect"], args)


def draw_chord(cases, ontology, out, stem, vmax, args):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, FancyArrowPatch
    from matplotlib.path import Path as MPath

    nodes = []
    for group_index, case in enumerate(cases):
        count = len(case["nodes"])
        sector = 360 / len(cases)
        span = sector - min(18, sector * 0.12)
        angles = np.deg2rad(
            np.linspace(
                150 - group_index * sector, 150 - group_index * sector - span, count
            )
        )
        for i, (node, angle) in enumerate(zip(case["nodes"], angles)):
            nodes.append(
                dict(node, group=group_index, local=i, x=np.cos(angle), y=np.sin(angle))
            )
    max_side = max(
        sum((node["x"] < 0) == side for node in nodes) for side in (False, True)
    )
    label_lines = max(
        (len(node_label(node, args.labels, 34).splitlines()) for node in nodes),
        default=1,
    )
    height = max(10, max_side * (label_lines * args.font_size * 1.25 / 72 + 0.18))
    fig, ax = plt.subplots(figsize=(height * 1.65, height))
    ax.set_aspect("equal")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-1.45, 1.45)
    ax.axis("off")
    for group_index, case in enumerate(cases):
        sector = 360 / len(cases)
        span = sector - min(18, sector * 0.12)
        start = 150 - group_index * sector
        ax.add_patch(
            Arc(
                (0, 0),
                2.18,
                2.18,
                theta1=start - span - 4,
                theta2=start + 4,
                color=COLORS[case["aspect"]],
                lw=5,
            )
        )
        group = [node for node in nodes if node["group"] == group_index]
        if not args.no_ontology_edges:
            for child in group:
                for parent in group:
                    relations = [
                        r
                        for go, r in ontology.nodes[child["canonical_go_id"]]["parents"]
                        if go == parent["canonical_go_id"]
                    ]
                    if relations:
                        ax.add_patch(
                            FancyArrowPatch(
                                (child["x"], child["y"]),
                                (parent["x"], parent["y"]),
                                connectionstyle="arc3,rad=.15",
                                arrowstyle="-",
                                lw=0.8,
                                color="#9BA3AB",
                                alpha=0.6,
                                linestyle="--" if "part_of" in relations else "-",
                                zorder=1,
                            )
                        )
        for q, k, value in attention_edges(case, args.top_k):
            x, y = group[q]["x"], group[q]["y"]
            u, v = group[k]["x"], group[k]["y"]
            dx, dy = 0.0, 0.0
            if case.get("aggregate") and case["arrays"]["visible"][k, q]:
                # Reciprocal population-level pairs can exist even though each
                # individual prefix is causal. Separate the two directed arcs.
                distance = max(np.hypot(u - x, v - y), 1e-8)
                dx, dy = -0.16 * (v - y) / distance, 0.16 * (u - x) / distance
            path = MPath(
                [
                    (0.94 * x, 0.94 * y),
                    (0.08 * x + dx, 0.08 * y + dy),
                    (0.08 * u + dx, 0.08 * v + dy),
                    (0.94 * u, 0.94 * v),
                ],
                [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4],
            )
            ax.add_patch(
                FancyArrowPatch(
                    path=path,
                    arrowstyle="-|>",
                    mutation_scale=11,
                    lw=0.5 + 5 * value / vmax,
                    color=COLORS[case["aspect"]],
                    alpha=0.65,
                    zorder=2,
                )
            )
    for side in (-1, 1):
        group = sorted(
            [node for node in nodes if (node["x"] < 0) == (side < 0)],
            key=lambda r: -r["y"],
        )
        for node, ly in zip(group, np.linspace(1.25, -1.25, len(group))):
            x, y = node["x"], node["y"]
            if args.labels != "none":
                ax.plot(
                    [1.06 * x, side * 1.22, side * 1.34],
                    [1.06 * y, ly, ly],
                    color=COLORS[node["aspect"]],
                    lw=0.65,
                    alpha=0.7,
                    zorder=0,
                )
                ax.text(
                    side * 1.38,
                    ly,
                    node_label(node, args.labels, 34),
                    va="center",
                    ha="right" if side < 0 else "left",
                    fontsize=args.font_size,
                    color=COLORS[node["aspect"]],
                )
            ax.scatter(
                x,
                y,
                s=200,
                color=COLORS[node["aspect"]],
                edgecolors="white",
                linewidths=1.2,
                zorder=5,
            )
    save_figure(fig, out, stem, args)


def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    manifest, cases, ontology = load_collection(args.output)
    family = configure_font(args.font_file, args.font_size)
    out = args.figure_dir or args.output / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if args.vmax is None:
        vmax = max(float(case["arrays"]["attention"].max()) for case in cases)
    else:
        vmax = args.vmax
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("Attention upper limit must be positive")
    edge_ledger = []
    for case in cases:
        draw_heatmap(case, out, vmax, args)
        draw_chord([case], ontology, out, "chord_" + case["aspect"], vmax, args)
        for q, k, value in attention_edges(case, args.top_k):
            edge_ledger.append(
                dict(
                    aspect=case["aspect"],
                    query_position=case["nodes"][q]["position"],
                    key_position=case["nodes"][k]["position"],
                    attention=value,
                )
            )
    if len(cases) > 1:
        draw_chord(cases, ontology, out, "chord_all_aspects", vmax, args)
    write_table(
        out / "drawn_attention_edges.tsv",
        edge_ledger,
        ["aspect", "query_position", "key_position", "attention"],
    )
    dump(
        out / "rendering_manifest.json",
        dict(
            kind=KIND,
            synthetic=False,
            collection_manifest_sha256=sha(args.output / "collection_manifest.json"),
            font=family,
            font_file_sha256=sha(args.font_file),
            font_size_pt=args.font_size,
            color_scale=[0, vmax],
            colorbar_unit="percent",
            color="blue low, white middle, red high; no sign interpretation",
            gray_cells="causal mask; not zero",
            top_k_per_query=args.top_k,
            label_mode=args.labels,
            decorations="no title, panel letter, legend, axis title, aspect heading or explanatory text",
            chord_scope="within-aspect attention only; no cross-aspect chords",
            chord_width="0.5 + 5 * original_attention / shared_vmax; arrow is query to key",
            ontology_edges="direct is_a solid gray / part_of dashed gray; not attention",
            outputs={
                path.name: sha(path)
                for path in sorted(out.iterdir())
                if path.suffix[1:] in args.formats
            },
        ),
    )
    print("Separate plots saved: " + str(out), flush=True)
