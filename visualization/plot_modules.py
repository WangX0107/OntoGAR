"""Compose OGAD attention, PCRR bootstrap and GO revision panels from embedded outputs."""

import sys
from pathlib import Path
from common import ROOT, fonts
from module_panel import main as compose_main


def main():
    fonts()
    if len(sys.argv) == 1:
        att_dir = ROOT / "outputs/attention"
        pcrr_dir = ROOT / "outputs/pcrr"
        if not (att_dir / "chord_all_aspects.svg").is_file():
            import plot_attention

            plot_attention.plot_embedded(att_dir, dpi=350)
        if not (pcrr_dir / "pcrr_abcd.svg").is_file():
            import plot_pcrr

            sys.argv = ["plot_pcrr.py", "--output", str(pcrr_dir), "--dpi", "300"]
            plot_pcrr.main()
        sys.argv = [
            "plot_modules.py",
            "--attention",
            str(att_dir),
            "--pcrr",
            str(pcrr_dir),
            "--output",
            str(ROOT / "outputs/modules"),
            "--font-dir",
            str(ROOT / "fonts"),
            "--dpi",
            "300",
        ]
    compose_main()


if __name__ == "__main__":
    main()
