"""Rab3 residue profile, mapped template structures and exact pocket zooms.

100% self-contained: renders directly from embedded verified Rab3 (P25228,
GO:0005525) residue OGAD attribution scores, AlphaFold query coordinates,
TM-aligned BioLiP templates (7lwbA, 1zbdA), GTP ligands, and side-chain atoms.
Compact 12.0 x 7.6 in layout (~1/2 A4 page) with publication TIFF/EPS/PDF export.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, fonts, save_publication

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engines"))

from biology_common import dump
from biology_plots import draw_structure
from sites import matched_source_circle, projected_pixels

# Embedded verified Rab3 3D/attribution payload (zlib+base64 JSON).
EMBEDDED_RAB3_ZLIB_B64 = (
    "eNqVfWuvZddx3F8hzud7L9b7ISAfaElmglixkggOEoIQZsihTIAmFZKO4yj67+mq6vU41ChBYEDmzJ5zzt5rr9VdXd3V/afHH3/4"
    "/qcP33z3+2++evzi8dtUUxqPl8cfvtdffPb3vwgh1Jqq/eWX73788Psf//Fdqs0u1Trr+/c9vksj5i9LT2W+DyXlHNrsvbf0Ybx/"
    "V8P7D/3DmF++S9MufDXa1yO8q/3Dhy/tC3/88vsfPvx4vvLrd+/i1+3dlyO08f7L9+/fh/Ehhq+/ar3iT1+/6z32d1+WUOdXX30d"
    "8mi9va/x/dfhXZghF/tK+75vvvrnDz8+fvH55/Hl8ZvHS3gLX7x8nl4en67/zi+P/8z/DmG2MWNJIbbSp10qL4/PdGnW2lvopY+R"
    "Ey7Vdcn+u708frX+u788fsv/ji3FNHtrMbaYkl0aL49/r29rM+VUein2ny3apfny+C/rG2J4efxHfYXdUqm24DGOGjOuxfUd+EO6"
    "fjfm65Fiuf9Q73/W1pfjD3az/2H/wW7vb30dSoiz9TmavUXcXpzrK0KPpcQ8qr2ElguW0m73v+51fVrktL4Rf8jX09duu6XPOUPs"
    "uGa3+3f+020UW7eYSrDfwLW6r6U5agpj2IL2yp+2h/l3+wf6+kOIJeRch227MerAtbFfZCml59hynSVz6dNci5ACHt2u1q5LOfjW"
    "KGXYC6ujtZlrrHiZOfo1ezXBdk2rdeSZOt5Stgf/B/2crVNqs8Qebb/zWr42Ti57UUIqFael2AJMPHi2B/+dtkEMuecUZh95JCxY"
    "bmvPtppTtFdhO2yMUHGtX+8xlmmrFju2Iq6Ns5ht1NmSveSsLZjn+pydo5rbiHYYSp1Yv2IL8Z/0uWE/Y3dTo52QjoUo8Xr/5T5Y"
    "Ja9dY9vIvijNNs14NH5juTZlqetxuq1mKmnY/YY+sAyl7cfpqaeh91Maj2dfS5RizsV2rJ2YGDs/N9Z32jtpPU/76zBsa+DaXHeZ"
    "8DZjMPtkSxR5roP/XivTfiqXbmfB1gPvrsb1Xu2NplRzzbPVlvB7NfH3Ih+oZr+xaLtmZnt4s4S2P/DjtfiX2IsZdtep2PrbA/NL"
    "llWBrWk5R1tl2w48CHVtdjsbCW/WrtnVypvuvprNXloredrpDdz5dZ/qZvvbdvGc0Z6KTzMvW9LCejT84bYyLa1Fxh/y3tlmJ4tt"
    "PjvBGT/Uyn5P9prsVcw67H0PPHKra/vgD/Yc/3b/oV/boI37Z+fecmHYca84//ZT2Ko9nLsYfYaCA11K5bV977brzIDZyas5TB6b"
    "nvb2j3it9tclTrPEuJaXYQwp26mKtlHtV2mfetmmBRumjmj/z1aZv1eX6c7dNjjW35486F62YzBnADdVYrPdUvDK+t67OdkmsC0w"
    "u5027t0+1v6MNZrZiOYF7ODT5vW5TVkszZ7MvhQfpYPZniPnbC5s2DdGsw34vWHr8ms/wtk2Tzf7iiPDzyVfazun9lPRNpx9c+al"
    "vE53t8PTazCDYoYz4ZWPcr3WscyV7Vk7SXYgk216M7a4tu10HaPk1EtoHacO1/Y62PE0G0lbZscRpmyMbQKrvZEI82HbgR9bRzja"
    "3xScxZJmsNcNZ7o8kt2HvRM7rPZ/05YR15a1MmOPw53tEI4U9Lm1DLarzPzVZJvK3giXfd5me273GrItld1v6vgffkldHtDOQbQd"
    "ZK7e3P3Ags12f0m/vOMclyeb81hpswwt4LnioP8PYX19GtO+1lxOsR8alRe3Kc7ZEJf9rp2AatuAFzdasHdYy8zYPObnGi+ec23e"
    "J5vNsd2cZKpt963XYNbfvs28XcIT6WJd7jPYlisZRxIQafJiW5uOf7oPewzHQIdmO9nwldmsxtWOYTujYGfbVrFhKxfHQOGGLXE7"
    "YjP0wKsTjjzzAMZ4PLH9gD1vTfChU99zjrwtQGvwD2a0eAPx9k8x1hufAUP5lwZzRaWZhTFUErgece/nUEaYY1Z7hclcFi+O/YsD"
    "UCSZV4Lt0r3ObWUCbtGsK95d4/0AZS2k0ABFzQcYKC38JFDX7w4qTGsXmC+0c26IItuB5KWDdeH5C+ClnQD6kAgUdh4yPaFGIC1b"
    "8gpP27P5nWzWoIX64ZWYIwJ8fbqAjJ3InAYMBsFDTOPGnMBba/WyHXlzFoatA11SBOJaa9Bsk5l/hP3ikY+AXMt8GxqyOwlAkfrg"
    "edGAzYZQzPiZg+INPGGuCNB1tg9g1kHUAFa/9K/phturWXlDI/TwMT/tX2Cp36zdM3OEfabt4sV5b3zAp/NBAKa17cxLGuSxQ2pm"
    "iO+5pMumxpIvrxzL5YbMng3Y/dbMM/DixlD8U7uMSwROctvfbTta1JRsC9n38eLYjtZOaIBTsG03dIDLvFeuHhhob98cL/7HTCiv"
    "xfsl1+Npg6Eyi+DsHKfc9U+fQpX6dNKAgK6vaedrBjxyMRQT9caBeT5bW8UWo5vBsnUvfFWAPf+w96Ptk9nNF0zZj7pfDg6IXTYQ"
    "YG6CG7mFg57N5JitCLUA8fJi3BctIjAYYJDOHotnEDDpvPGWtxUwpF0Q75ldNfvEi+WcQjOYgMXmV6OMLbDSp+uItsLQD5ZeP9K2"
    "FYgWcgBnmeGMWtbWn+5g3Lu8nUOXLfayEzwBmBvvp297CttvMBuPZXBdF+P5pP1fM8dtd2OHgxfTvh98xpA03pB7hv70mnu5tzJQ"
    "k1YymjvBUTd/ZcvMB+nbaxgUs50IR2SgS7fT9xa08MRgCjZXUsQU+w5v+KfzzHaAZ7btbZGaP9bYR9I+bbdgcMTiWTOWvBhPKAl0"
    "hvChrh8BWFomKtkdd5x5WzeeQsClXy6EOQGDbM9O9ylj73QcYINv9nYROuqTT3YIiOk366QRT1tIPuSrgZjOSQdGOm8dsOhcAxDS"
    "epgJrOacDWba+2XsFIGEzrmbd+AWZ366VhanwT/V29nMdi85MM15yXPcxmPepiQBx1x/uo1HCmtXwfNb3GTI2XyOgRxe3Lbczo1Z"
    "52GuEFSELpan77nDjhTuO01hu2mL30K3U2iYf0Qe0ARo8qvzT+f60mZOt/ZuO8+i504GAljkt4f92M9hy5ztYBksrO4GE7DIZx4N"
    "2BEsYJvgQ/mTcRsM89+2KRrMRan0zCmWpx/ZiMtWoCUgHothxWUAmug12l+ZAwT3Vtat3mxPAhT55fnTJkFoHOx/zWyXoOUA9vB/"
    "+sXL48dvfiKfZq7aHLL5XfOu5lLNj5rzNL9j/sT8hDkAM/N2BOFu4WThPWH5zIbZl/z0/R/tK/CPKv91f7GvM09gh8v2pX0vNoFt"
    "ZvsOADzzA7aX7YiYlzHXaqes8Ofs3diXffvu/Ydvf/Tvs7uyJ3r88d13+rs/Pb57908fbjLzx+//+Ycv8Tc/fvjv//zhuy8/vP6P"
    "Dz988/U3H7765NNv//iP7/72+2+/+sSu/PCvJDkfv/jTI/5v+6bXPN+KLf5rjm/2S68pvU2Eh4+kq+3NwhpetU1rl8OboVa7nHW5"
    "vhmqtr8eCKVeXuN4GzDqj6LL6c0WCldto9vVbj9hb+1RdTW+NTtpr6m9GdZ7jeUNceKj8aJ9puB2ypt5ArtY3+hnHl1X25vFz7xs"
    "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"
    "n7Pz9lDkEVtDj0cMDTUesTK0eMTEUOIR/EKHR5QLFR7hLDR4xK1Q4BGgQn9HKAr1HWEntHcEmFDeEUpCd0fQCNUd8SE0d4SCUNwR"
    "9EFvR3wHtR2xHLR2xG1Q2hGhQWdHLAaVHVEXNHYEWFDYEUpBX0fUBHUdARK0dcRCUNYR9EBXR3QDVR1hDDR1BCxQ1BGXQE9H+AE1"
    "HVEGtHTEE1DSETlAR0eMABUd4QA0dHT8UNDRxUM/R18O9Ry9NrRz9M9QztETQzdHjwvVHD0rNHP0oFDM0VNCL0eXCLUcXR+0cvRw"
    "UMrRk0EnR4cFlRz9EjRydD9QyNHLQB9HZwJ1HH0GtHGkmKCMI5kEXRxpI6jiSBBBE0cuCIo40j7Qw0mdBzmcxHlQw0mbBzGcpHnQ"
    "wkmZBymchHlQwkmXByGcZHnQwUmVBxmcRHlQwUmThyMnSR4OnRR5lNNK3Us5rdS9lNNK3Us5rdS9lNNK3Us5rdS9lNNK3Us5rdS9"
    "lNNK3Us5rdS9PKRS9+qYxi2ndel93epeHlape3lcpe7lgZW6l0dW6l4eWql7eWyl7qWcVupeymml7qWcVupeymml7qWcVupeymml"
    "7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWc"
    "Vupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupe"
    "ymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml7qWcVupeymml"
    "7qWcVupeymml7qWcVupeymml7qWcVuremf/vKlE2qmWNXku7K2l+Eop+RG6ypaLQP7E2Ub4Y2cMlvXRB6Eezh09yUvaHwWCkppa7"
    "aMR+RKNQ4pXEZnJJ+Unz9n+hHMX8iKzWKr0q5ZaRDdnP8ddkN0f7GPPwgTTqoWo/dx7kr6VR94OgmiOpt3SqwwfUXUpSpBY5EsPC"
    "F43/nGUpTakmZQK1SbmjlezVdZQSlKJylXrTqH+AGoA5L00p7tF78tWdc7tUpQiEkmJqF6lAnHaUpWy715jJJQpGabhF138hLm32"
    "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"
    "RIwneIgaLB1gzxLgdr+p3egNAQBiG8enriqGqyzEh3s0JGeox4z5eUhqCBoc0JFBSIWNG25qF4g5a+x24xzViEqKvyamDI2ed7C9"
    "D7ueg+uhzHLEwfJONWGbDQyybxZqwqPqcmqcLqZk0hbNaXw0QSlLTJlZpDKl2MRDze5iSoYF5my4PZW1+9yFnGrCq6aRCEJpOwf7"
    "ikKowN4UUaLJFElH5uotlCKbxH7Oalg5PR4eZtAoJ8TS80WU1Ly2NVCGxzy1epu7MJFKThwBFrMb5ule0ESA8zlL3/KLd1wgAZGj"
    "1IdM/XF+tIZ8ZIkJYT+k8Wwuy1Q3T8UErqQcouYsOpeUcqrKGh2lVZQWuy4YSM2SAGa/Y+I9tEuLktCP7O3IAomCz9m8ScnrmvWm"
    "Mg0duL2o9unq+QfuokkwKQgEDWKKEi1y6TlaKYrNVcM86hLzarKn+SGYY0AlI9rUM+mAMJa9Vcotr8Rsmy5upKQutWSjdhXBYXJe"
    "t7uOcg4pLENSBRriVikpE2q/mDqs4tKAiNS4I1MPakF+14Yb0n32EtVGcSq5lwvGUP18/mlbU0r7mkk61kzS6ZpJ6Z/mGkUa1ijS"
    "uEaRpjWKNK9RpGWNIq1rFGlbo0j7GkU6nNPnTNK4ZpKmNZM0r5mkZc0krWsmaVszSfuaSTrWTNLpukkCVc4kjWsmaVozSfOaSVrW"
    "TNK6ZpK2NZO0r5mkY80kna6bJJTjTNK4ZpKmNZM0r5mkZc0krWsmaVszSfuaSTrWTNLpukkCHs4kjWsmaVozSfOaSVrWTNK6ZpK2"
    "NZO0r5mkY80kna6bJBbgTNK4ZpKmNZM0r5mkZc0krWsmaVszSfuaSTrWTNLpukl6S84kjWsmaVozSfOaSVrWTNK6ZpK2NZO0r5mk"
    "Y80kna6bpP/gTNK4ZpKmNZM0r5mkZc0krWsmaVszSfuaSTrWTNLpuklxNBpKGs9Q0nSGkuYzlLScoaT1DCVtZyhpP0NJxxlKOvdQ"
    "Uh8RPM8k0nAmkcYziTSdSaT5TCItZxJpPZNI25lE2s8k0rG1ihpKGs9Q0nSGkuYzlLScoaT1DCVtZyhpP0NJxxlKOreKUlpFDSWN"
    "ZyhpOkNJ8xlKWs5Q0nqGkrYzlLSfoaTjDCWdW0UpraKGksYzlDSdoaT5DCUtZyhpPUNJ2xlK2s9Q0nGGks6topRWUUNJ4xlKms5Q"
    "0nyGkpYzlLSeoaTtDCXtZyjpOENJ51ZRSquooaTxDCVNZyhpPkNJyxlKWs9Q0naGkvYzlHScoaRzqyilVdRQ0niGkqYzlDSfoaTl"
    "DCWtZyhpO0NJ+xlKOs5Q0rlVlNIqaihpPENJ0xlKms9Q0nKGktYzlLSdoaT9DCUdZyjp3CpKyZ01lDSeoaSaRBr/n3rJnJkEpnyL"
    "1HcdT3rJjwoxLsVkxLgGIM0yPSM6bsHkx1J9t16yN3LlSbkITtxpl14SJcQdNPmRzCA7/hd6yYQzx3R1lZ6kIua+9JIfV6Rcesmi"
    "/j5dsKpD43Me5K+kPC+9ZM6c+heZ+kPwgsjj0ku2wJLnNAnKQGaH9qSXrECF7N+r5FtEbHjrJWdndXQLI3tj3DUJ0/WSIxFwR8XF"
    "ZO/i0xhOSfuG52T7GhxKuSQ4bhKdhQsR2Vk6/aVcEuXTjcUdhGvosr1X+a+ozc4iFzTzQd7GZxAmpHaPXPKj1QyXXLLWwoEKubpg"
    "srngc43mBM+OByuKagq6XUMw+cWf/w9vL04G"
)


def load_embedded_rab3():
    raw = zlib.decompress(base64.b64decode(EMBEDDED_RAB3_ZLIB_B64))
    return json.loads(raw.decode("utf-8"))


def _parse_key(k):
    parts = k.split("|", 1)
    return (parts[0], parts[1] if len(parts) > 1 else "")


def render_embedded(out_dir, dpi=300, font_dir=None, elevation=None, azimuth=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import ConnectionPatch, Rectangle
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    data = load_embedded_rab3()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dpi = max(int(dpi), 300)

    frame = pd.DataFrame(
        data["residues"], columns=["sequence_position", "amino_acid", "activation"]
    ).set_index("sequence_position")
    sites = set(data["sites"])
    top = list(data["top"])
    labels = list(data["labels"])

    panels = []
    for p in data["panels"]:
        ca = {_parse_key(k): np.asarray(v, dtype=float) for k, v in p["ca"].items()}
        ox = {_parse_key(k): np.asarray(v, dtype=float) for k, v in p["oxygen"].items()}
        ligs = {
            (name, "selected", ""): [np.asarray(pt, dtype=float) for pt in pts]
            for name, pts in p["ligands"].items()
        }
        transfer = {_parse_key(k): int(pos) for k, pos in p["transfer"].items()}
        reverse = {pos: k for k, pos in transfer.items()}
        atoms = {}
        for pos_str, atom_list in p["label_atoms"].items():
            pos = int(pos_str)
            if pos in reverse:
                atoms[reverse[pos]] = [
                    (aname, np.asarray(xyz, dtype=float)) for aname, xyz in atom_list
                ]
        panels.append(
            dict(
                name=p["name"],
                geometry=(ca, ox, ligs),
                transfer=transfer,
                source=p["source"],
                atoms=atoms,
            )
        )

    fdir = Path(font_dir) if font_dir else ROOT / "fonts"
    if fdir.is_dir():
        for font in sorted(fdir.glob("*.ttf")):
            font_manager.fontManager.addfont(str(font))
    font_manager.findfont("Arial", fallback_to_default=False)

    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 15,
            "axes.titlesize": 18,
            "axes.titleweight": "bold",
            "axes.labelsize": 17,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 17,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    cmap = LinearSegmentedColormap.from_list(
        "activation", ["#2646b4", "#f4f2f2", "#bb232c"]
    )
    norm = Normalize(0, 1)

    query_ca = panels[0]["geometry"][0]
    query_rev = {pos: k for k, pos in panels[0]["transfer"].items()}
    ligand_xyz = np.concatenate(
        [np.asarray(v) for p in panels[1:] for v in p["geometry"][2].values()]
    )
    focus = np.mean([query_ca[query_rev[p]] for p in labels], axis=0)
    core = np.array(list(query_ca.values())).mean(0)
    direction = ligand_xyz.mean(0) - core
    direction /= np.linalg.norm(direction)
    elev = (
        elevation if elevation is not None else float(np.degrees(np.arcsin(direction[2])))
    )
    azim = (
        azimuth
        if azimuth is not None
        else float(np.degrees(np.arctan2(direction[1], direction[0])))
    )
    pocket_radius = float(
        max(
            np.max(np.abs(np.array([query_ca[query_rev[p]] for p in labels]) - focus))
            + 3,
            8,
        )
    )

    # Compact 1/2 A4 page layout: 12.0 x 7.6 in (H/W = 0.633, vs original 12.0 x 9.8 in)
    fig = plt.figure(figsize=(12.0, 7.6), facecolor="white")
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
        s=28,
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
    ax.tick_params(labelsize=15, width=0.65, length=3)
    ax.xaxis.label.set_size(17)
    ax.yaxis.label.set_size(17)
    ax.xaxis.labelpad = 6
    for spine in ax.spines.values():
        spine.set_linewidth(0.65)
        spine.set_color("#c8c8c8")
    fig.text(0.015, 0.955, "(a)", fontsize=18, fontweight="bold", va="bottom")
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#d0d0d0",
        fontsize=16,
        handlelength=1.5,
        labelspacing=0.25,
        borderpad=0.3,
        framealpha=0.95,
    )
    ax.text(
        0.012,
        0.83,
        "P25228 (Rab3)",
        transform=ax.transAxes,
        fontsize=18,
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
            # Transparent 3D axes background prevents clipping neighbor text labels
            ax3 = fig.add_axes(
                [
                    0.025 + i * 0.325,
                    0.415 if level == 0 else 0.080,
                    0.315,
                    0.260 if level == 0 else 0.315,
                ],
                projection="3d",
                computed_zorder=False,
            )
            ax3.patch.set_alpha(0.0)
            axes.append(ax3)
            draw_geom = geom
            draw_structure(
                ax3,
                rows,
                dict(ligand_name="GTP", elevation=elev, azimuth=azim),
                cmap,
                norm,
                geometry=draw_geom,
                zoom=1.05,
                ligand_color="#e7b416",
                ligand_point_size=13,
            )
            for pos in top:
                if pos not in reverse or reverse[pos] not in draw_geom[0]:
                    continue
                xyz = geom[0][reverse[pos]]
                value = float(frame.loc[pos, "activation"])
                ax3.scatter(
                    *xyz,
                    s=12 + 20 * value,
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
                s=11 if level == 0 else 21,
                facecolors="none",
                edgecolors="#303030",
                linewidths=0.7,
                depthshade=False,
                zorder=8,
            )
            if level == 1:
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
                                    bonds, colors=[color], linewidths=3.2, zorder=10
                                )
                            )
                        ax3.text(
                            *point,
                            f" {frame.loc[pos, 'amino_acid']}{pos}",
                            fontsize=15,
                            color="#222222",
                            zorder=12,
                            bbox=dict(
                                facecolor="white", edgecolor="none", alpha=0.65, pad=0.25
                            ),
                        )
            ax3.set_box_aspect((1, 1, 1), zoom=1.35 if level == 0 else 1.55)
        magnifiers.append((axes[0], axes[1], panel))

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
        # Keep the zoom rim square in physical inches
        box_in = min(bounds.width * 12.0, bounds.height * 7.6) * 0.93
        half_width = (box_in / 12.0) / 2.0
        half_height = (box_in / 7.6) / 2.0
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

    cax = fig.add_axes([0.385, 0.038, 0.23, 0.015])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal"
    )
    cb.ax.tick_params(labelsize=15)

    save_publication(
        fig, out, "rab3_main_case", dpi=dpi, extra_formats=("png", "svg"), close=True
    )
    dump(
        out / "presentation_manifest.json",
        dict(
            case_sha256=data["case_sha256"],
            scores_sha256=data["scores_sha256"],
            figure_inches=[12.0, 7.6],
            dpi=dpi,
            magnifier_projection_audit=roi_audit,
            elevation=elev,
            azimuth=azim,
            pocket_center=focus.tolist(),
            pocket_radius=pocket_radius,
            labeled_query_positions=labels,
            top_decile_query_positions=top,
            geometry_sources=[p["source"] for p in panels],
            embedded_source=True,
        ),
    )
    print(f"Rendered native 1/2-A4 rab3_main_case (12.0 x 7.6 in, {dpi} dpi) in {out.resolve()}")


def main():
    fonts()
    if "--input" in sys.argv or "--reference" in sys.argv:
        from sites import main as raw_sites_main

        raw_sites_main()
        return

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/rab3")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--elevation", type=float)
    p.add_argument("--azimuth", type=float)
    a = p.parse_args()
    render_embedded(a.output, dpi=a.dpi, elevation=a.elevation, azimuth=a.azimuth)


if __name__ == "__main__":
    main()
