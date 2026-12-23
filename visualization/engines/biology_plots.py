from pathlib import Path
import numpy as np

RED = "#C52136"


def structure_core():
    import rab3_residues as residues

    return residues


def pdb_geometry(path, chain):
    ca = {}
    oxygen = {}
    ligands = {}
    if Path(path).suffix.lower() not in [".pdb", ".ent"]:
        raise ValueError(
            "Default structure renderer requires PDB coordinates; explicitly convert mmCIF first"
        )
    protein_residues = structure_core().structure_residues(path)
    for line in Path(path).read_text(encoding="utf-8", errors="strict").splitlines():
        if line.startswith("ENDMDL"):
            break
        if (
            not line.startswith(("ATOM  ", "HETATM"))
            or line[21:22].strip() != chain
            or line[16:17] not in [" ", "A"]
        ):
            continue
        key = (line[22:26].strip(), line[26:27].strip())
        atom = line[12:16].strip()
        name = line[17:20].strip()
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        if (chain, *key) in protein_residues:
            if atom == "CA":
                ca[key] = xyz
            if atom == "O":
                oxygen[key] = xyz
        elif line.startswith("HETATM") and name not in ["HOH", "WAT"]:
            ligands.setdefault((name, *key), []).append(xyz)
    return ca, oxygen, ligands


def draw_structure(
    ax,
    selected,
    case,
    cmap,
    norm,
    *,
    geometry=None,
    site_color=RED,
    ligand_color="#4B9B60",
    radius=None,
    zoom=1.35,
    ligand_point_size=7
):
    from scipy.interpolate import CubicSpline
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

    ca, oxygen, ligands = (
        geometry
        if geometry is not None
        else pdb_geometry(case["structure"], case["chain"])
    )
    keys = sorted(ca, key=lambda k: (int(k[0]), k[1]))
    xyz = np.array([ca[k] for k in keys])
    score_map = {
        (str(r.pdb_residue), str(r.insertion_code)): float(r.score)
        for r in selected.itertuples()
    }
    site_keys = {
        (str(r.pdb_residue), str(r.insertion_code))
        for r in selected.itertuples()
        if str(r.is_site).lower() in ["true", "1"]
    }
    # Gaps are broken. Missing CA residues are never invented; unscored regions stay gray.
    jumps = [
        i
        for i in range(1, len(keys))
        if np.linalg.norm(xyz[i] - xyz[i - 1]) > 4.6
        or int(keys[i][0]) - int(keys[i - 1][0]) > 1
    ]
    polys = []
    colors = []
    for indices in np.split(np.arange(len(keys)), jumps):
        if len(indices) < 3:
            continue
        coords = xyz[indices]
        t = np.arange(len(indices))
        fine = np.linspace(0, len(indices) - 1, len(indices) * 5)
        spline = CubicSpline(t, coords, axis=0)
        center = spline(fine)
        tangent = spline(fine, 1)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
        normals = []
        for k, ix in enumerate(indices):
            v = oxygen.get(keys[ix], xyz[ix] + [1, 0, 0]) - xyz[ix]
            tt = spline(float(k), 1)
            tt /= max(np.linalg.norm(tt), 1e-8)
            v -= np.dot(v, tt) * tt
            v /= max(np.linalg.norm(v), 1e-8)
            if normals and np.dot(v, normals[-1]) < 0:
                v = -v
            normals.append(v)
        normal = CubicSpline(t, np.array(normals), axis=0)(fine)
        normal -= np.sum(normal * tangent, axis=1)[:, None] * tangent
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        left = center + 0.58 * normal
        right = center - 0.58 * normal
        side = np.cross(tangent, normal)
        values = np.array([score_map.get(keys[ix], np.nan) for ix in indices])
        light = np.array([0.3, -0.2, 1.0])
        light /= np.linalg.norm(light)
        for k, u in enumerate(fine[:-1]):
            l = int(np.floor(u))
            r = min(l + 1, len(values) - 1)
            value = values[l] * (1 - (u - l)) + values[r] * (u - l)
            color = (
                np.array(cmap(norm(value)))
                if np.isfinite(value)
                else np.array([0.78, 0.78, 0.78, 1.0])
            )
            color[:3] *= 0.68 + 0.32 * abs(np.dot(side[k], light))
            polys.append([left[k], right[k], right[k + 1], left[k + 1]])
            colors.append(color)
    coll = Poly3DCollection(polys, facecolors=colors, edgecolors="none", zorder=1)
    coll.set_rasterized(True)
    ax.add_collection3d(coll)
    for (name, residue, ins), values in ligands.items():
        if case.get("ligand_name") != name:
            continue
        values = np.array(values)
        bonds = [
            [a, b]
            for i, a in enumerate(values)
            for b in values[i + 1 :]
            if 0.8 < np.linalg.norm(a - b) < 1.9
        ]
        if bonds:
            ax.add_collection3d(
                Line3DCollection(bonds, colors=ligand_color, linewidths=2.6, zorder=4)
            )
        ax.scatter(
            *values.T, s=ligand_point_size, c=ligand_color, depthshade=False, zorder=5
        )
    site_xyz = np.array([ca[k] for k in keys if k in site_keys])
    if len(site_xyz):
        ax.scatter(
            *site_xyz.T,
            s=20,
            c=site_color,
            edgecolors="#222222",
            lw=0.5,
            depthshade=False,
            zorder=6
        )
    mid = (xyz.max(0) + xyz.min(0)) / 2
    radius = (
        radius
        if radius is not None
        else max((xyz.max(0) - xyz.min(0)).max() / 2, 1) + 1
    )
    for setter, c in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], mid):
        setter(c - radius, c + radius)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.view_init(
        elev=float(case.get("elevation", 18)), azim=float(case.get("azimuth", 120))
    )
    ax.set_proj_type("ortho")
    ax.set_axis_off()
