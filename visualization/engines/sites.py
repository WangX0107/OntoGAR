"""Presentation-only Rab3 figure: unchanged scores, matched views and pocket zooms."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from biology_common import dump, read_json, sha
from biology_plots import draw_structure, pdb_geometry


def ligand_coordinates(path):
    xyz = []
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("HETATM", "ATOM  ")) and line[16] in " A":
            xyz.append(np.array([float(line[i : i + 8]) for i in (30, 38, 46)]))
    if not xyz:
        raise ValueError("Selected ligand has no coordinates")
    return xyz


def projected_pixels(axis, coordinates):
    from mpl_toolkits.mplot3d import proj3d

    xy = np.array(
        proj3d.proj_transform(*np.asarray(coordinates).T, axis.get_proj())[:2]
    ).T
    return axis.transData.transform(xy)


def matched_source_circle(overview, lens, coordinates, lens_center, lens_radius):
    """Invert the actual orthographic zoom, rather than guessing an ROI circle."""
    source = projected_pixels(overview, coordinates)
    enlarged = projected_pixels(lens, coordinates)
    a = source - source.mean(0)
    b = enlarged - enlarged.mean(0)
    scale = float(np.sum(a * b) / np.sum(a * a))
    offset = enlarged.mean(0) - scale * source.mean(0)
    error = float(np.linalg.norm(enlarged - (scale * source + offset), axis=1).max())
    if scale <= 1 or error > 0.05:
        raise ValueError(
            f"Inconsistent magnifier projection: scale={scale}, error={error}px"
        )
    return (np.asarray(lens_center) - offset) / scale, lens_radius / scale, scale, error


def verified_download(path):
    source = read_json(path.with_suffix(path.suffix + ".source.json"))
    if sha(path) != source["sha256"]:
        raise ValueError("Official download changed: " + str(path))
    return path


def residue_atoms(path, chain):
    from Bio.PDB import PDBParser, MMCIFParser

    parser = MMCIFParser(QUIET=True) if path.suffix == ".cif" else PDBParser(QUIET=True)
    model = parser.get_structure("atoms", str(path))[0][chain]
    result = {}
    for residue in model:
        key = (str(residue.id[1]), residue.id[2].strip())
        result[key] = [
            (atom.name, atom.coord.astype(float))
            for atom in residue
            if atom.element not in ["H", "D"] and atom.get_altloc() in [" ", "A"]
        ]
    return result


def template_geometry(detail, hit, reference):
    original = Path(detail["template_path"])
    if original.exists():
        if sha(original) != hit["template_sha256"]:
            raise ValueError("BioLiP receptor changed")
        ca, oxygen, _ = pdb_geometry(original, hit["template"][4:])
        return (ca, oxygen, {}), "original BioLiP receptor"
    # A local copy may retain inaccessible server paths. The original official
    # deposit uses the same author chain/residue keys. Do not modify frozen JSON.
    from Bio.PDB import MMCIFParser

    pdb = hit["template"][:4].upper()
    path = verified_download(reference / "official_sources" / pdb / (pdb + ".cif"))
    chain = MMCIFParser(QUIET=True).get_structure(pdb, str(path))[0][
        hit["template"][4:]
    ]
    wanted = {tuple(k) for k in detail["template_keys"]}
    ca, oxygen = {}, {}
    for residue in chain:
        key = (str(residue.id[1]), residue.id[2].strip())
        if key not in wanted or "CA" not in residue:
            continue
        ca[key] = residue["CA"].coord.astype(float)
        if "O" in residue:
            oxygen[key] = residue["O"].coord.astype(float)
    if set(ca) != wanted:
        raise ValueError("Official deposit does not reproduce aligned residue keys")
    return (ca, oxygen, {}), "verified official mmCIF, author coordinates"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="P25228_GO_0005525 OGAD edge-attribution result directory",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Original P25228_GO_0005525 directory with official_sources",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--elevation", type=float)
    parser.add_argument("--azimuth", type=float)
    parser.add_argument(
        "--font-dir",
        type=Path,
        help="Directory containing Arial regular/bold TTF files",
    )
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    case = read_json(args.input / "selected_case.json")
    manifest = read_json(args.input / "activation_manifest.json")
    if case["protein_id"] != "P25228" or case["go_id"] != "GO:0005525":
        raise ValueError("This presentation is for the frozen Rab3/GTP case")
    if (
        sha(args.input / "selected_case.json") != manifest["case_sha256"]
        or sha(args.input / "activation.tsv") != manifest["scores_sha256"]
    ):
        raise ValueError("Frozen case or attribution changed")
    frame = pd.read_csv(args.input / "activation.tsv", sep="\t").set_index(
        "sequence_position"
    )
    mapping = {int(k): tuple(v) for k, v in case["query"]["mapping"].items()}
    query_path = Path(case["query"]["structure"])
    if not query_path.exists():
        query_path = args.reference / "official_sources/P25228_AlphaFold.pdb"
    if sha(query_path) != case["query"]["structure_sha256"]:
        raise ValueError("Query coordinate hash mismatch")
    ca, oxygen, _ = pdb_geometry(query_path, case["query"]["chain"])
    query_geom = (ca, oxygen, {})
    sites = set(case["consensus_positions"])
    top = (
        frame.sort_values("activation", ascending=False)
        .head(int(np.ceil(len(frame) * 0.1)))
        .index.tolist()
    )
    labels = sorted(sites, key=lambda p: (-float(frame.loc[p, "activation"]), p))[:3]
    query_pos = {v: k for k, v in mapping.items()}
    panels = [
        dict(
            name="P25228",
            geometry=query_geom,
            transfer=query_pos,
            source="sequence-verified AlphaFold query",
            atoms=residue_atoms(query_path, case["query"]["chain"]),
        )
    ]
    alignments = read_json(args.input / "alignments.json")
    for hit in case["templates"]:
        detail = alignments["P25228|" + hit["template"]]
        geom, source = template_geometry(detail, hit, args.reference)
        ligand = args.input / "ligands" / hit["ligand_file"]
        info = read_json(ligand.with_suffix(".source.json"))
        if sha(ligand) != info["sha256"]:
            raise ValueError("Ligand changed")
        geom[2][("GTP", "selected", "")] = ligand_coordinates(ligand)
        rotation, translation = np.array(detail["rotation"]), np.array(
            detail["translation"]
        )
        transform = lambda x: (np.asarray(x) - translation) @ rotation
        geom = (
            {k: transform(v) for k, v in geom[0].items()},
            {k: transform(v) for k, v in geom[1].items()},
            {k: [transform(x) for x in values] for k, values in geom[2].items()},
        )
        transfer = {
            tuple(detail["template_keys"][j]): query_pos[tuple(detail["query_keys"][i])]
            for i, j in detail["pairs"]
            if tuple(detail["query_keys"][i]) in query_pos
        }
        atom_path = Path(detail["template_path"])
        if not atom_path.exists():
            pdb = hit["template"][:4].upper()
            atom_path = verified_download(
                args.reference / "official_sources" / pdb / (pdb + ".cif")
            )
        atoms = {
            k: [(name, transform(xyz)) for name, xyz in values]
            for k, values in residue_atoms(atom_path, hit["template"][4:]).items()
        }
        panels.append(
            dict(
                name=f"{hit['template']}   TM = {hit['tm_query']:.2f}",
                geometry=geom,
                transfer=transfer,
                source=source,
                atoms=atoms,
            )
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle, ConnectionPatch
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    cmap = LinearSegmentedColormap.from_list(
        "activation", ["#2646b4", "#f4f2f2", "#bb232c"]
    )
    norm = Normalize(0, 1)
    from matplotlib import font_manager

    if args.font_dir:
        for font in sorted(args.font_dir.glob("*.ttf")):
            font_manager.fontManager.addfont(str(font))
    # Fail explicitly rather than silently substituting another font on servers.
    font_manager.findfont("Arial", fallback_to_default=False)
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 16,
            "axes.titlesize": 19,
            "axes.titleweight": "bold",
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 19,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    site_xyz = np.array([ca[mapping[p]] for p in sites])
    ligand_xyz = np.concatenate(
        [np.asarray(v) for p in panels[1:] for v in p["geometry"][2].values()]
    )
    # Detail panels focus on the three already disclosed labeled pocket residues.
    # The camera remains determined by the experimental GTP position.
    focus = np.mean([ca[mapping[p]] for p in labels], axis=0)
    core = np.array(list(ca.values())).mean(0)
    direction = ligand_xyz.mean(0) - core
    direction /= np.linalg.norm(direction)
    elev = (
        args.elevation
        if args.elevation is not None
        else np.degrees(np.arcsin(direction[2]))
    )
    azim = (
        args.azimuth
        if args.azimuth is not None
        else np.degrees(np.arctan2(direction[1], direction[0]))
    )
    pocket_radius = max(
        np.max(np.abs(np.array([ca[mapping[p]] for p in labels]) - focus)) + 3, 8
    )
    fig = plt.figure(figsize=(12, 7.5))
    ax = fig.add_axes([0.085, 0.785, 0.89, 0.165])
    ax.fill_between(
        frame.index, 0, frame.activation, color="#3b80ad", alpha=0.23, linewidth=0
    )
    ax.plot(
        frame.index,
        frame.activation,
        color="#3b80ad",
        linewidth=1.15,
        label="OGAD contribution score",
        zorder=3,
    )
    ax.axhline(
        float(frame.activation.mean()),
        color="#a7a7a7",
        linestyle="--",
        linewidth=0.75,
        zorder=2,
    )
    ax.scatter(
        sorted(sites),
        [float(frame.loc[p, "activation"]) for p in sorted(sites)],
        marker="o",
        s=30,
        facecolors="#d51e41",
        edgecolors="#202020",
        linewidths=0.85,
        label="BioLiP consensus site",
        zorder=5,
    )
    ax.set(
        xlabel="Residue index",
        ylabel="Activation",
        ylim=(-0.035, 1.10),
        xlim=(0, len(frame) + 1),
    )
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_yticklabels([f"{v:.1f}" for v in np.arange(0, 1.01, 0.2)])
    ax.set_xticks(np.arange(0, 221, 25))
    ax.tick_params(labelsize=16, width=0.65, length=3)
    ax.xaxis.label.set_size(18)
    ax.yaxis.label.set_size(18)
    ax.xaxis.labelpad = 10
    for spine in ax.spines.values():
        spine.set_linewidth(0.65)
    for spine in ax.spines.values():
        spine.set_color("#c8c8c8")
    fig.text(0.015, 0.958, "(a)", fontsize=19, fontweight="bold", va="bottom")
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#d0d0d0",
        fontsize=19,
        handlelength=1.5,
        labelspacing=0.3,
        borderpad=0.35,
        framealpha=0.95,
    )
    ax.text(
        0.012,
        0.85,
        "P25228 (Rab3)",
        transform=ax.transAxes,
        fontsize=19,
        color="#111111",
        fontweight="bold",
    )
    magnifiers = []
    for i, panel in enumerate(panels):
        geom = panel["geometry"]
        transfer = panel["transfer"]
        reverse = {pos: k for k, pos in transfer.items()}
        rows = pd.DataFrame(
            [
                dict(
                    pdb_residue=k[0],
                    insertion_code=k[1],
                    score=float(frame.loc[p, "activation"]),
                    is_site=False,
                )
                for k, p in transfer.items()
                if p in frame.index
            ]
        )
        axes = []
        for level in range(2):
            ax3 = fig.add_axes(
                [
                    0.025 + i * 0.325,
                    0.445 if level == 0 else 0.085,
                    0.315,
                    0.265 if level == 0 else 0.315,
                ],
                projection="3d",
                computed_zorder=False,
            )
            axes.append(ax3)
            draw_geom = geom
            # Render the very same full geometry in both axes. The lens is
            # clipped in 2D after projecting, so it is an exact source zoom.
            draw_structure(
                ax3,
                rows,
                dict(ligand_name="GTP", elevation=elev, azimuth=azim),
                cmap,
                norm,
                geometry=draw_geom,
                zoom=1.05,
                ligand_color="#e7b416",
                ligand_point_size=14,
            )
            # All top-decile positions are shown, regardless of site membership.
            for pos in top:
                if pos not in reverse or reverse[pos] not in draw_geom[0]:
                    continue
                xyz = geom[0][reverse[pos]]
                value = float(frame.loc[pos, "activation"])
                ax3.scatter(
                    *xyz,
                    s=14 + 22 * value,
                    c=[cmap(norm(value))],
                    edgecolors="white",
                    linewidths=0.35,
                    depthshade=False,
                    zorder=7,
                )
            available = [
                p for p in sites if p in reverse and reverse[p] in draw_geom[0]
            ]
            xyz = np.array([geom[0][reverse[p]] for p in available])
            ax3.scatter(
                *xyz.T,
                s=12 if level == 0 else 23,
                facecolors="none",
                edgecolors="#303030",
                linewidths=0.7,
                depthshade=False,
                zorder=8,
            )
            if level == 0:
                # Full-chain overview retains the entire structure, including tail.
                # Headers are placed after projection, next to the actual
                # structure extent rather than the empty 3-D axes boundary.
                pass
            else:
                for setter, c in zip([ax3.set_xlim, ax3.set_ylim, ax3.set_zlim], focus):
                    setter(c - pocket_radius, c + pocket_radius)
                for pos in labels:
                    if pos in reverse and reverse[pos] in draw_geom[0]:
                        point = geom[0][reverse[pos]]
                        atoms = panel["atoms"].get(reverse[pos], [])
                        bonds = [
                            [a, b]
                            for j, (name, a) in enumerate(atoms)
                            for other, b in atoms[j + 1 :]
                            if 0.8 < np.linalg.norm(a - b) < 1.9
                            and (
                                name not in ["N", "C", "O"]
                                and other not in ["N", "C", "O"]
                            )
                        ]
                        color = cmap(norm(float(frame.loc[pos, "activation"])))
                        if bonds:
                            ax3.add_collection3d(
                                Line3DCollection(
                                    bonds, colors=[color], linewidths=3.5, zorder=10
                                )
                            )
                        ax3.text(
                            *point,
                            f" {frame.loc[pos,'amino_acid']}{pos}",
                            fontsize=16,
                            color="#222222",
                            zorder=12,
                            bbox=dict(
                                facecolor="white", edgecolor="none", alpha=0.65, pad=0.3
                            ),
                        )
            ax3.set_box_aspect((1, 1, 1), zoom=1.35 if level == 0 else 1.6)
        magnifiers.append((axes[0], axes[1], panel))
    # Compute source circles in projected display coordinates, so each outline
    # actually encloses the pocket seen in the original view.
    fig.canvas.draw()
    width, height = fig.bbox.width, fig.bbox.height
    roi_audit = []
    header_y = (
        max(
            float(
                projected_pixels(
                    overview, np.array(list(panel["geometry"][0].values()))
                )[:, 1].max()
                / height
            )
            for overview, _, panel in magnifiers
        )
        + 0.012
    )
    for i, (overview, lens, panel) in enumerate(magnifiers):
        transfer = panel["transfer"]
        geom = panel["geometry"]
        xyz = np.array(list(geom[0].values()))
        col_x0 = 0.025 + i * 0.325
        col_w = 0.315
        fig.text(
            col_x0 + 0.022,
            header_y,
            f"({'bcd'[i]})",
            fontsize=18,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
        fig.text(
            col_x0 + col_w / 2 + 0.015,
            header_y,
            panel["name"],
            fontsize=18,
            fontweight="bold",
            va="bottom",
            ha="center",
        )
        bounds = lens.get_position()
        cx, cy = bounds.x0 + bounds.width / 2, bounds.y0 + bounds.height / 2
        lens_radius = min(bounds.width * width, bounds.height * height) * 0.465
        midpoint, radius, scale, error = matched_source_circle(
            overview, lens, xyz, np.array([cx * width, cy * height]), lens_radius
        )
        center = fig.transFigure.inverted().transform(midpoint)
        half_width = bounds.width * 0.465
        half_height = bounds.height * 0.465
        source_width = 2 * half_width / scale
        source_height = 2 * half_height / scale
        source = Rectangle(
            (center[0] - source_width / 2, center[1] - source_height / 2),
            source_width,
            source_height,
            transform=fig.transFigure,
            fill=False,
            edgecolor="#222222",
            linewidth=1.0,
            linestyle=(0, (4, 3)),
            zorder=25,
        )
        fig.add_artist(source)
        rim = Rectangle(
            (cx - half_width, cy - half_height),
            2 * half_width,
            2 * half_height,
            transform=fig.transFigure,
            facecolor="none",
            edgecolor="#c1c7cb",
            linewidth=0.6,
            zorder=30,
        )
        for artist in list(lens.collections) + list(lens.texts):
            artist.set_clip_path(rim)
        fig.add_artist(rim)
        for sign in [-1, 1]:
            start = (center[0] + sign * source_width / 2, center[1] - source_height / 2)
            end = (cx + sign * half_width, cy + half_height)
            fig.add_artist(
                ConnectionPatch(
                    start,
                    end,
                    "figure fraction",
                    "figure fraction",
                    axesA=overview,
                    axesB=lens,
                    color="#555555",
                    linewidth=0.8,
                    zorder=0.5,
                )
            )
        roi_audit.append(
            dict(
                panel=panel["name"],
                magnification=scale,
                projection_error_pixels=error,
                source_center_pixels=midpoint.tolist(),
                source_width_pixels=source_width * width,
                source_height_pixels=source_height * height,
            )
        )
    cax = fig.add_axes([0.385, 0.032, 0.23, 0.015])
    fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal"
    )
    from common import save_publication

    save_publication(
        fig, out, "rab3_main_case", dpi=300, extra_formats=("png", "svg"), close=True
    )
    dump(
        out / "presentation_manifest.json",
        dict(
            case_sha256=sha(args.input / "selected_case.json"),
            scores_sha256=sha(args.input / "activation.tsv"),
            layout="blue line/area profile with red consensus-site dots; dashed source rectangles linked to rectangular close-ups with selected side-chain sticks",
            rendering_script_sha256=sha(__file__),
            typography=dict(
                family="Arial",
                title_pt=19,
                legend_pt=19,
                axis_label_pt=18,
                tick_annotation_pt=16,
                panel_label_pt=19,
                titles_bold=True,
                reference="scripts/visualization/plot_interlabelgo_combined.py",
            ),
            magnifier_projection_audit=roi_audit,
            score_transform="unchanged maximum-normalized positive OGAD edge contribution",
            elevation=float(elev),
            azimuth=float(azim),
            pocket_center=focus.tolist(),
            pocket_radius=float(pocket_radius),
            labeled_query_positions=labels,
            top_decile_query_positions=top,
            geometry_sources=[p["source"] for p in panels],
            selection="Presentation only; original frozen templates and sites retained",
        ),
    )
    (out / "figure_caption.txt").write_text(
        "Rab3 (P25228), GO:0005525. (a) Original normalized positive OGAD edge contributions shown as a blue line and area fill. "
        "Red circles with dark outlines indicate BioLiP consensus transferred sites at their actual score values. "
        "The horizontal dashed line denotes mean activation over all plotted residues. "
        "(b-d) Full-chain structures in a common query coordinate frame, each linked to a rectangular pocket close-up by dashed source boxes. "
        "Colors and 0-1 scale are unchanged. Filled colored markers show all top-decile query positions; hollow dark rings show transferred consensus sites. "
        "Labels mark the three highest-scoring consensus positions, using query numbering in all panels. "
        "GTP is yellow and appears only in template experimental coordinates; no ligand is added to the predicted query. "
        "Template colors are mapped query attribution, not independent template model outputs. "
        "Selected side-chain heavy-atom bonds are shown as sticks with unchanged attribution colors in close-ups. "
        "Pocket close-ups are exact orthographic enlargements of the marked source rectangles with identical backbone geometry, "
        "clipped only at the detail boundary. The camera is defined by template GTP coordinates; "
        "the detail center is the mean CA position of the three labeled query residues. "
        "Projection consistency and magnification factors are recorded in the presentation manifest.\n",
        encoding="utf-8",
    )
    print(out / "rab3_main_case.png", flush=True)


if __name__ == "__main__":
    main()
