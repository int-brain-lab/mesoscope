#!/usr/bin/env python3
"""Assemble and compile the v7 LaTeX report in report_v7/.

report_v7/main.tex is the single source of the text and refers to figures by
label (\\ref{fig:<key>}). For every figure below this script copies the
panels PDF to report_v7/figures/ and writes figures/<key>.tex, the figure
environment with the caption written by the plotting script, so numbering and
cross-references come from LaTeX. Compiles main.pdf with tectonic; the web
page shows this same PDF.

Usage: python build_report_v7.py
"""
import argparse
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
MATCHED = OUT / "v7_matched"
WD2 = HERE.parent / "wheel_decoding2" / "output"
REPORT = HERE / "report_v7"

FIGURES = {  # key in main.tex: output stem (path without suffix)
    "windows": MATCHED / "dorsal_windows",
    "counts": MATCHED / "v2_counts",
    "tuning": MATCHED / "v2_tuning",
    "decoding_all": MATCHED / "v2_decoding_all",
    "decoding_top10": MATCHED / "v2_decoding_top10",
    "region_variance": MATCHED / "region_variance",
    "summary": MATCHED / "v2_summary",
    "meso_size_scaling": MATCHED / "meso_size_scaling",
    "meso_fixed_200_regions": MATCHED / "meso_fixed_200_regions",
    "depth": MATCHED / "si_depth_profile",
    "depth_mos": MATCHED / "si_depth_mos_profile",
    "mos_selection": MATCHED / "si_mos_selection",
    "pca_meso_maps": MATCHED / "pca_meso_maps" / "pca_meso_maps",
    "pca_meso_shared_basis": MATCHED / "pca_meso_maps" / "pca_meso_shared_basis",
    "depth_coverage": MATCHED / "si_depth_coverage",
    "layer_depth": MATCHED / "si_layer_depth",
    "rasters": WD2 / "fig1_rasters",
    "checks": WD2 / "fig2_checks",
    "population": MATCHED / "fig3_population",
    "null_randomization": MATCHED / "randomization",
    "mannwhitney_tuning": MATCHED / "mannwhitney_tuning",
    "responsiveness": MATCHED / "responsiveness" / "responsiveness",
    "regional_peth": MATCHED / "regional_peth" / "regional_peth",
}
WHEEL_FIGURES = {"rasters", "checks"}
OPTIONAL_FIGURES = {"pca_meso_maps", "pca_meso_shared_basis", "responsiveness", "regional_peth"}


def caption_of(stem):
    tex = stem.with_suffix(".tex").read_text()
    return re.search(r"\\caption\{(.*)\}\s*\n\s*\\label", tex, re.S).group(1)


def width_of(stem):
    tex = stem.with_suffix(".tex").read_text()
    return float(re.search(r"\\begin\{minipage\}\{([\d.]+)in\}", tex).group(1))


def figure_tex(key, stem):
    w = width_of(stem)
    w = "\\linewidth" if w > 6.9 else f"{w:.2f}in"
    return (f"\\begin{{figure}}[!htbp]\n  \\centering\n"
            f"  \\includegraphics[width={w},height=0.8\\textheight,keepaspectratio]{{figures/{key}.pdf}}\n"
            f"  \\caption{{{caption_of(stem)}}}\n  \\label{{fig:{key}}}\n\\end{{figure}}\n")


def build(decoding_only=False, figures=None):
    fig_dir = REPORT / "figures"
    keys = ("decoding_all", "decoding_top10") if decoding_only else (
        figures or [key for key in FIGURES if key not in WHEEL_FIGURES
                    and (key not in OPTIONAL_FIGURES
                         or FIGURES[key].with_name(f"{FIGURES[key].name}_panels.pdf").is_file())]
    )
    with TemporaryDirectory(prefix="report-v7-") as tmp:
        stage = Path(tmp)
        staged_figures = stage / "figures"
        shutil.copytree(fig_dir, staged_figures)
        shutil.copy(REPORT / "main.tex", stage / "main.tex")
        for key in keys:
            stem = FIGURES[key]
            shutil.copy(stem.parent / f"{stem.name}_panels.pdf", staged_figures / f"{key}.pdf")
            (staged_figures / f"{key}.tex").write_text(figure_tex(key, stem), encoding="utf-8")
        for name in ("headline.tex", "region_results.tex"):
            if (MATCHED / name).is_file():
                shutil.copy(MATCHED / name, staged_figures / name)
        subprocess.run(["tectonic", "-X", "compile", "main.tex"], cwd=stage, check=True)
        for key in keys:
            for ext in ("pdf", "tex"):
                shutil.copy(staged_figures / f"{key}.{ext}", fig_dir / f"{key}.{ext}")
        for name in ("headline.tex", "region_results.tex"):
            shutil.copy(staged_figures / name, fig_dir / name)
        shutil.copy(stage / "main.pdf", REPORT / "main.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--decoding-only", action="store_true",
                       help="Replace both decoding maps and reuse the other report panels.")
    group.add_argument("--figure", action="append", choices=FIGURES,
                       help="Replace a named figure. Repeat to select multiple figures.")
    args = parser.parse_args()
    build(decoding_only=args.decoding_only, figures=args.figure)
