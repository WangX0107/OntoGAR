"""End-to-end test: render all 8 embedded figure scripts and verify TIFF/PDF/EPS outputs."""

import subprocess
import sys
from pathlib import Path
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
VIS = ROOT / "visualization"


def main():
    subprocess.run([sys.executable, str(VIS / "render_all_figures.py")], check=True)
    sub = VIS / "outputs/submission_figures"
    stems = sorted({p.stem for p in sub.iterdir() if p.is_file()})
    assert len(stems) == 23, f"Expected 23 standalone figures, got {len(stems)}: {stems}"
    for stem in stems:
        tiff = sub / f"{stem}.tiff"
        pdf = sub / f"{stem}.pdf"
        eps = sub / f"{stem}.eps"
        assert tiff.is_file() and pdf.is_file() and eps.is_file(), f"Missing format for {stem}"
        assert pdf.read_bytes()[:5] == b"%PDF-", f"Invalid PDF header: {stem}"
        assert eps.read_bytes()[:11] == b"%!PS-Adobe-", f"Invalid EPS header: {stem}"
        with Image.open(tiff) as im:
            dx, dy = float(im.info["dpi"][0]), float(im.info["dpi"][1])
            assert dx >= 300 and dy >= 300, f"DPI < 300 for {stem}: {(dx, dy)}"
            assert im.mode == "RGB", f"TIFF not RGB for {stem}: {im.mode}"
    print(f"[PASS] All {len(stems)} standalone figures (69 TIFF/PDF/EPS files) generated and verified!")


if __name__ == "__main__":
    main()
