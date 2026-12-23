"""Compose editable SVG panels: all-aspect chord, attention, PCRR Fig5 a/c.

Presentation only. Source SVGs and all scientific values stay unchanged.
PNG and vector PDF export uses an installed headless Chrome/Edge (no pip needed).
"""

from __future__ import annotations
import argparse
import base64
import copy
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XLINK)


def tag(name):
    return "{" + SVG + "}" + name


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_panel(path, axes=None):
    root = ET.parse(path).getroot()
    if axes is not None:
        container = ET.Element(tag("g"))
        for node in root:
            if node.tag == tag("defs"):
                container.append(copy.deepcopy(node))
        found = []
        for node in root.iter(tag("g")):
            if node.get("id") in axes:
                container.append(copy.deepcopy(node))
                found.append(node.get("id"))
        if set(found) != set(axes):
            raise ValueError("PCRR SVG axes changed: " + str(found))
    else:
        container = ET.Element(tag("g"))
        for node in root:
            if node.tag not in [tag("metadata")]:
                container.append(copy.deepcopy(node))
    return root, container


def vectorize_pixelated_images(group):
    """CairoSVG ignores CSS pixelated rendering: replace heatmap pixels by exact cells."""
    from PIL import Image

    converted = []
    for parent in list(group.iter()):
        for index, node in list(enumerate(list(parent))):
            if node.tag != tag("image") or not any(
                word in node.get("style", "") for word in ("pixelated", "crisp-edges")
            ):
                continue
            href = node.get("{" + XLINK + "}href", node.get("href", ""))
            if not href.startswith("data:image/png;base64,"):
                raise ValueError("Pixelated heatmap must use an embedded PNG")
            with Image.open(
                io.BytesIO(base64.b64decode(href.split(",", 1)[1]))
            ) as image:
                if max(image.size) > 256:
                    raise ValueError(
                        "Unexpected high-resolution pixelated image; inspect source before vectorizing"
                    )
                pixels = image.convert("RGBA")
                w, h = pixels.size
                x = float(node.get("x", 0))
                y = float(node.get("y", 0))
                cw = float(node.get("width", w)) / w
                ch = float(node.get("height", h)) / h
                attributes = {
                    k: v
                    for k, v in node.attrib.items()
                    if k
                    not in ("x", "y", "width", "height", "href", "{" + XLINK + "}href")
                }
                attributes["shape-rendering"] = "crispEdges"
                cells = ET.Element(tag("g"), attributes)
                for row in range(h):
                    for col in range(w):
                        r, g, b, a = pixels.getpixel((col, row))
                        if a == 0:
                            continue
                        attrs = dict(
                            x=str(x + col * cw),
                            y=str(y + row * ch),
                            width=str(cw),
                            height=str(ch),
                            fill=f"#{r:02x}{g:02x}{b:02x}",
                        )
                        if a != 255:
                            attrs["fill-opacity"] = str(a / 255)
                        ET.SubElement(cells, tag("rect"), attrs)
            parent.remove(node)
            parent.insert(index, cells)
            converted.append(
                dict(
                    image_id=node.get("id"),
                    pixel_width=w,
                    pixel_height=h,
                    cell_n=len(cells),
                    method="exact RGBA pixels to vector rectangles; unchanged transform",
                )
            )
    return converted


def namespace_ids(group, prefix):
    ids = {
        node.get("id"): prefix + node.get("id")
        for node in group.iter()
        if node.get("id")
    }
    for node in group.iter():
        if node.get("id"):
            node.set("id", ids[node.get("id")])
        for key, value in list(node.attrib.items()):
            value = re.sub(
                r"url\(#([^)]+)\)", lambda m: "url(#" + ids.get(m[1], m[1]) + ")", value
            )
            if value.startswith("#") and value[1:] in ids:
                value = "#" + ids[value[1:]]
            node.set(key, value)


def style_fonts(group, scale, body, heading):
    for node in group.iter():
        if node.tag not in [tag("text"), tag("tspan")]:
            continue
        style = node.get("style", "")
        match = re.search(r"font-size:\s*([\d.]+)", style)
        original = float(match[1]) if match else 16
        size = (
            heading
            if original >= 19
            else body * (0.8 if node.tag == tag("tspan") and original < 15 else 1)
        )
        style = re.sub(r"font-family:[^;]+;?", "", style)
        style = re.sub(r"font-size:[^;]+;?", "", style)
        # Source transforms scale geometry; inverse scale keeps final point sizes equal.
        node.set(
            "style",
            style.rstrip(";")
            + f";font-family:Arial,Helvetica,sans-serif;font-size:{size/scale:.6f}px",
        )


def place(root, group, source_box, target_box, prefix, args):
    sx, sy, sw, sh = source_box
    x, y, w, h = target_box
    scale = min(w / sw, h / sh)
    tx = x + (w - sw * scale) / 2 - sx * scale
    ty = y + (h - sh * scale) / 2 - sy * scale
    namespace_ids(group, prefix)
    style_fonts(group, scale, args.font_size, args.heading_size)
    wrapper = ET.SubElement(
        root,
        tag("g"),
        {
            "id": prefix + "panel",
            "transform": f"translate({tx:.6f} {ty:.6f}) scale({scale:.8f})",
        },
    )
    wrapper.append(group)
    return dict(scale=scale, source_box=source_box, target_box=target_box)


def text(root, x, y, value, size=16, weight="normal"):
    node = ET.SubElement(
        root,
        tag("text"),
        {
            "x": str(x),
            "y": str(y),
            "style": f"font-family:Arial,Helvetica,sans-serif;font-size:{size}px;font-weight:{weight};fill:#111111",
        },
    )
    node.text = value


def browser_path(explicit):
    candidates = [
        explicit,
        shutil.which("chromium"),
        shutil.which("google-chrome"),
        shutil.which("microsoft-edge"),
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    ]
    return next((str(p) for p in candidates if p and Path(p).is_file()), None)


def configure_server_fonts(out, font_dir):
    if font_dir is None:
        return
    font_dir = font_dir.resolve(strict=True)
    config = out / "fontconfig.xml"
    config.write_text(
        '<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">'
        '<fontconfig><include ignore_missing="yes">/etc/fonts/fonts.conf</include>'
        "<dir>"
        + html.escape(str(font_dir))
        + "</dir><cachedir>"
        + html.escape(str(out / "font_cache"))
        + "</cachedir></fontconfig>",
        encoding="utf-8",
    )
    os.environ["FONTCONFIG_FILE"] = str(config)


def render_cairo(root, out, args):
    configure_server_fonts(out, args.font_dir)
    import cairosvg

    markup = ET.tostring(root, encoding="utf-8")
    cairosvg.svg2pdf(bytestring=markup, write_to=str(out / "ogad_pcrr_panel.pdf"))
    for name, dpi in [("preview.png", 65), ("ogad_pcrr_panel.png", args.dpi)]:
        cairosvg.svg2png(
            bytestring=markup,
            write_to=str(out / name),
            output_width=round(args.width * dpi / 72),
            output_height=round(args.height * dpi / 72),
        )


def export_jpg(out, dpi, quality=95):
    """Preserve PNG dimensions, composite transparency over white, disable subsampling."""
    from PIL import Image

    with Image.open(out / "ogad_pcrr_panel.png") as source:
        rgba = source.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
        rgb.save(
            out / "ogad_pcrr_panel.jpg",
            format="JPEG",
            quality=quality,
            subsampling=0,
            optimize=True,
            dpi=(dpi, dpi),
        )


def render(root, out, args):
    if args.renderer == "cairosvg" or (args.renderer == "auto" and os.name != "nt"):
        try:
            render_cairo(root, out, args)
            return "cairosvg"
        except (ImportError, OSError) as error:
            if args.renderer == "cairosvg" or not browser_path(args.browser):
                raise RuntimeError(
                    "SVG saved. Install requirements.txt; CairoSVG also requires "
                    "system libcairo (Ubuntu/Debian: libcairo2). --svg-only needs no renderer."
                ) from error
    browser = browser_path(args.browser)
    if not browser:
        raise RuntimeError(
            "SVG saved. Install Chrome/Edge or use --svg-only; --browser accepts its executable path."
        )
    markup = ET.tostring(root, encoding="unicode")
    profile = out / "browser_profile"
    common = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--hide-scrollbars",
        f"--user-data-dir={profile.resolve()}",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        "--disable-dev-shm-usage",
    ]

    # A fresh task-specific profile avoids touching the user's normal browser.
    def run(flags, document):
        process = subprocess.run(
            common + flags + [document.resolve().as_uri()],
            capture_output=True,
            timeout=120,
        )
        with (out / "render.log").open("ab") as stream:
            stream.write(process.stdout + process.stderr)
        if process.returncode:
            raise RuntimeError(
                "Headless rendering failed; SVG is available; see render.log"
            )

    document = out / "panel_print.html"
    document.write_text(
        f"<html><head><style>@page{{size:{args.width}pt {args.height}pt;margin:0}}"
        "html,body{margin:0;padding:0}svg{display:block}</style></head><body>"
        + markup
        + "</body></html>",
        encoding="utf-8",
    )
    run([f'--print-to-pdf={(out/"ogad_pcrr_panel.pdf").resolve()}'], document)
    for name, dpi in [("preview.png", 65), ("ogad_pcrr_panel.png", args.dpi)]:
        w = round(args.width * dpi / 72)
        h = round(args.height * dpi / 72)
        doc = out / (name + ".html")
        doc.write_text(
            "<html><head><style>html,body{margin:0;padding:0;background:white}svg{display:block;"
            f"width:{w}px;height:{h}px"
            + "}</style></head><body>"
            + markup
            + "</body></html>",
            encoding="utf-8",
        )
        run(
            [
                f"--screenshot={(out/name).resolve()}",
                f"--window-size={w},{h}",
                "--force-device-scale-factor=1",
                "--virtual-time-budget=1500",
            ],
            doc,
        )
        if not (out / name).is_file():
            raise RuntimeError("Screenshot was not created; see render.log")
    return "browser"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pcrr-dir", type=Path, required=True)
    p.add_argument("--attention-dir", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("reference.png"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--aspect", choices=["BP", "MF", "CC"], default="BP")
    p.add_argument("--width", type=float, default=1800)
    p.add_argument("--height", type=float, default=1460)
    p.add_argument("--font-size", type=float, default=16)
    p.add_argument("--heading-size", type=float, default=19)
    p.add_argument("--panel-size", type=float, default=26)
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument(
        "--jpg-quality",
        type=int,
        default=95,
        help="JPEG quality, 1..100; no chroma subsampling",
    )
    p.add_argument("--browser")
    p.add_argument(
        "--renderer", choices=["auto", "cairosvg", "browser"], default="auto"
    )
    p.add_argument(
        "--font-dir",
        type=Path,
        help="Arial font directory; embedded into SVG and used by Linux fontconfig",
    )
    p.add_argument("--svg-only", action="store_true")
    args = p.parse_args()
    if (
        min(
            args.width,
            args.height,
            args.font_size,
            args.heading_size,
            args.panel_size,
            args.dpi,
        )
        <= 0
    ):
        p.error("Sizes must be positive")
    if not 1 <= args.jpg_quality <= 100:
        p.error("--jpg-quality must be 1..100")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = [
        args.attention_dir / "chord_all_aspects.svg",
        args.attention_dir / f"attention_{args.aspect}.svg",
        args.pcrr_dir / "pcrr_abcd.svg",
    ]
    hashes = {str(path.resolve()): sha(path) for path in sources}
    root = ET.Element(
        tag("svg"),
        {
            "width": f"{args.width}pt",
            "height": f"{args.height}pt",
            "viewBox": f"0 0 {args.width} {args.height}",
            "version": "1.1",
        },
    )
    ET.SubElement(
        root, tag("rect"), {"width": "100%", "height": "100%", "fill": "white"}
    )
    title = ET.SubElement(root, tag("title"))
    title.text = "Full-model GO attention and PCRR analysis"
    if args.font_dir is not None:
        definitions = ET.SubElement(root, tag("defs"))
        rules = []
        for name, weight in [("arial.ttf", "normal"), ("arialbd.ttf", "bold")]:
            path = args.font_dir / name
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            rules.append(
                "@font-face{font-family:Arial;font-style:normal;font-weight:"
                + weight
                + ";src:url(data:font/ttf;base64,"
                + encoded
                + ") format('truetype');}"
            )
        ET.SubElement(definitions, tag("style")).text = "\n".join(rules)
    W, H = args.width, args.height
    boxes = [
        (0.025 * W, 0.045 * H, 0.56 * W, 0.40 * H),
        (0.60 * W, 0.045 * H, 0.375 * W, 0.42 * H),
        (0.035 * W, 0.54 * H, 0.48 * W, 0.415 * H),
        (0.57 * W, 0.54 * H, 0.40 * W, 0.415 * H),
    ]
    audit = []
    heatmap_conversion = []
    for i, path in enumerate(sources[:2]):
        src, group = load_panel(path)
        if i == 1:
            heatmap_conversion = vectorize_pixelated_images(group)
        box = [float(v) for v in src.get("viewBox").split()]
        audit.append(place(root, group, box, boxes[i], f"{chr(97+i)}_", args))
    # Select actual vector axes rather than raster crop: omit PCRR b/d and old letters.
    bounds_path = args.pcrr_dir / "panel_bounds.json"
    bounds = (
        json.loads(bounds_path.read_text(encoding="utf-8"))
        if bounds_path.exists()
        else {}
    )
    if bounds:
        hashes[str(bounds_path.resolve())] = sha(bounds_path)
    _, group = load_panel(sources[2], ["axes_1", "axes_2", "axes_3"])
    audit.append(
        place(
            root,
            group,
            bounds.get("bootstrap", [28, 29, 660, 412]),
            boxes[2],
            "c_",
            args,
        )
    )
    _, group = load_panel(sources[2], ["axes_7"])
    audit.append(
        place(
            root, group, bounds.get("case", [100, 510, 570, 475]), boxes[3], "d_", args
        )
    )
    for i, (x, y) in enumerate(
        [
            (0.018 * W, 0.032 * H),
            (0.59 * W, 0.032 * H),
            (0.018 * W, 0.51 * H),
            (0.55 * W, 0.51 * H),
        ]
    ):
        text(root, x, y, "(" + chr(97 + i) + ")", args.panel_size, "bold")
    # Necessary legends, kept outside scientific glyphs, as in the reference.
    for offset, color, label in [
        (0, "#7560A9", "BP"),
        (100, "#2B83BA", "MF"),
        (200, "#B7812C", "CC"),
    ]:
        ET.SubElement(
            root,
            tag("line"),
            {
                "x1": str(0.18 * W + offset),
                "x2": str(0.18 * W + offset + 25),
                "y1": str(0.485 * H),
                "y2": str(0.485 * H),
                "stroke": color,
                "stroke-width": "4",
            },
        )
        text(root, 0.18 * W + offset + 33, 0.485 * H + 6, label, args.font_size)
    text(root, 0.77 * W, 0.485 * H, "Attention (%)", args.font_size)
    for offset, color, label in [
        (0, "#b1d0e2", "Retained"),
        (215, "#e9bcc6", "Added, unsupported"),
        (465, "#9bd0c7", "Removed, unsupported"),
    ]:
        x = 0.57 * W + offset
        y = 0.979 * H
        ET.SubElement(
            root,
            tag("rect"),
            {
                "x": str(x),
                "y": str(y - 12),
                "width": "16",
                "height": "12",
                "fill": color,
            },
        )
        text(root, x + 22, y, label, args.font_size)
    caption = (
        f"Figure. GO attention patterns and PCRR evaluation. (a) All-aspect GO chord diagram from the supplied Full-model case; "
        "purple, blue and ochre denote BP, MF and CC. Colored arrows point from query to history key, with width encoding "
        "attention; gray lines denote direct GO ontology relations. "
        f"(b) {args.aspect} GO attention for the same supplied case. Rows are query positions and columns are key positions. "
        "Colors show joint protein/GO-softmax attention in percent; gray cells are causally masked. "
        "(c) PCRR Fig.5 original panel (a), showing the unchanged bootstrap distributions of weighted F score "
        "(F_w) for w/o PCRR and OntoGAR in MF, BP and CC; diamonds retain the source point estimates. "
        "(d) PCRR Fig.5 original panel (c), retaining the selected case ontology subgraph and source node styling: "
        "blue, retained terms; pink, added unsupported terms; green with dashed outlines, removed unsupported terms. "
        "Panels (a,b) are case-level illustrations, whereas (c) summarizes the PCRR evaluation; no scientific values were recomputed."
    )
    (out / "caption.txt").write_text(caption + "\n", encoding="utf-8")
    ET.ElementTree(root).write(
        out / "ogad_pcrr_panel.svg", encoding="utf-8", xml_declaration=True
    )
    renderer = "svg-only" if args.svg_only else render(root, out, args)
    if not args.svg_only:
        from common import export_tiff_from_png, export_eps_from_pdf

        export_jpg(out, args.dpi, args.jpg_quality)
        export_tiff_from_png(
            out / "ogad_pcrr_panel.png",
            out / "ogad_pcrr_panel.tiff",
            max(int(args.dpi), 300),
        )
        export_eps_from_pdf(out / "ogad_pcrr_panel.pdf", out / "ogad_pcrr_panel.eps")
    if any(sha(path) != hashes[str(path.resolve())] for path in sources):
        raise RuntimeError("Source changed while composing")
    manifest = dict(
        source_hashes=hashes,
        reference=str(args.reference),
        reference_sha256=sha(args.reference) if args.reference.is_file() else None,
        mapping=dict(
            a="chord_all_aspects",
            b="attention_" + args.aspect,
            c="PCRR original a",
            d="PCRR original c",
        ),
        source_scope="supplied case-level attention export, not a whole-test aggregate",
        typography=dict(
            family="Arial",
            body_pt=args.font_size,
            heading_pt=args.heading_size,
            panel_pt=args.panel_size,
        ),
        renderer=renderer,
        embedded_fonts=args.font_dir is not None,
        heatmap_conversion=heatmap_conversion,
        jpg=(
            None
            if args.svg_only
            else dict(
                file="ogad_pcrr_panel.jpg",
                quality=args.jpg_quality,
                background="white",
                color_mode="RGB",
                chroma_subsampling=0,
                dpi=args.dpi,
            )
        ),
        svg_composition=True,
        source_embedded_raster_n=sum(
            len(list(ET.parse(path).getroot().iter(tag("image")))) for path in sources
        ),
        no_whole_figure_rasterization=True,
        no_reanalysis=True,
        geometry=audit,
    )
    (out / "composition_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(out)


if __name__ == "__main__":
    main()
