"""Explicit paths, shared fonts and export; no result-directory discovery."""

from pathlib import Path
import json
import sys
import hashlib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engines"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def config(path):
    p = Path(path).resolve()
    c = read(p)

    def resolve(v):
        q = Path(v)
        return str(q if q.is_absolute() else (p.parent / q).resolve())

    for k in ("obo", "ia", "truth", "train_truth", "identity", "term_groups"):
        if c.get(k):
            c[k] = resolve(c[k])
    for m in c.get("models", []):
        for k in ("predictions", "metrics"):
            if m.get(k):
                m[k] = resolve(m[k])
        if isinstance(m.get("thresholds"), str):
            m["thresholds"] = resolve(m["thresholds"])
    return c


def fonts():
    from matplotlib import font_manager

    for p in (ROOT / "fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(p))


def save_tiff_from_png_bytes(png_bytes, tiff_path, dpi):
    import io
    from PIL import Image

    dpi = max(int(dpi), 300)
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgb = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            rgba = img.convert("RGBA")
            rgb.paste(rgba, mask=rgba.split()[3])
        else:
            rgb = img.convert("RGB")
        rgb.save(
            Path(tiff_path),
            format="TIFF",
            compression="tiff_lzw",
            dpi=(float(dpi), float(dpi)),
        )


def export_tiff_from_png(png_path, tiff_path, dpi):
    save_tiff_from_png_bytes(Path(png_path).read_bytes(), tiff_path, dpi)


def export_eps_from_pdf(pdf_path, eps_path):
    import shutil
    import subprocess

    pdftops = shutil.which("pdftops")
    if not pdftops:
        return False
    subprocess.run(
        [pdftops, "-eps", str(pdf_path), str(eps_path)],
        check=True,
        capture_output=True,
    )
    return True


def save_publication(
    fig,
    out,
    stem,
    dpi=300,
    extra_formats=("svg", "png"),
    bbox_inches=None,
    pad_inches=None,
    close=True,
):
    import io
    import warnings
    import matplotlib
    import matplotlib.pyplot as plt

    dpi = max(int(dpi), 300)
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kwargs = dict(dpi=dpi, facecolor="white")
    if bbox_inches is not None:
        kwargs["bbox_inches"] = bbox_inches
    if pad_inches is not None:
        kwargs["pad_inches"] = pad_inches

    fig.savefig(out / f"{stem}.pdf", **kwargs)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The PostScript backend does not support transparency.*",
        )
        fig.savefig(out / f"{stem}.eps", **kwargs)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", **kwargs)
    png_bytes = buf.getvalue()
    save_tiff_from_png_bytes(png_bytes, out / f"{stem}.tiff", dpi)

    for ext in extra_formats:
        if ext == "png":
            (out / f"{stem}.png").write_bytes(png_bytes)
        elif ext not in ("pdf", "eps", "tiff", "tif"):
            fig.savefig(out / f"{stem}.{ext}", **kwargs)

    if close:
        plt.close(fig)


def save(fig, out, stem, dpi=300):
    save_publication(fig, out, stem, dpi=dpi, extra_formats=("svg", "png"), close=True)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
