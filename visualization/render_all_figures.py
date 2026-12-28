"""Run all self-contained visualization scripts and collect standalone submission figures."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SCRIPTS = [
    "plot_performance.py",
    "plot_homology.py",
    "plot_radar.py",
    "plot_radar_homology.py",
    "plot_go_cases.py",
    "plot_attention.py",
    "plot_pcrr.py",
    "plot_modules.py",
    "plot_sites.py",
]

OUTPUT_DIRS = [
    ROOT / "outputs/performance",
    ROOT / "outputs/homology",
    ROOT / "outputs/radar",
    ROOT / "outputs/radar_homology",
    ROOT / "outputs/go_cases",
    ROOT / "outputs/attention",
    ROOT / "outputs/pcrr",
    ROOT / "outputs/modules",
    ROOT / "outputs/rab3",
]


def collect_submission_figures():
    sub = ROOT / "outputs/submission_figures"
    sub.mkdir(parents=True, exist_ok=True)
    count = 0
    for folder in OUTPUT_DIRS:
        if not folder.is_dir():
            continue
        for ext in ("tiff", "pdf", "eps"):
            for f in sorted(folder.glob(f"*.{ext}")):
                shutil.copy2(f, sub / f.name)
                count += 1
    print(f"Collected {count} standalone publication files in {sub.resolve()}")


def main():
    for script in SCRIPTS:
        print(f"=== Running {script} ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / script)], check=True)
    collect_submission_figures()


if __name__ == "__main__":
    main()
