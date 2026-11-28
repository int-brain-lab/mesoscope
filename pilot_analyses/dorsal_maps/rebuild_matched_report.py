"""Build the matched-window report from extracted features."""
from pathlib import Path
import subprocess
import sys

import numpy as np

from common import FEATURE_ROOT, REPORT_OUT, feature_dir
from decode_bwm_depth import REGION_OPTIONS, score_path
from decode_probe import probe_output
from decode_top10 import centroid_output, top10_output
from decode_v2 import REPORT_HEX_SIZE, out_name
from make_bwm_depth import STREAMLINE_MODALITY
from sessions import LABEL_KEYS


HERE = Path(__file__).resolve().parent
WHEEL = HERE.parent / "wheel_decoding2"


def validate_features():
    original = {p.name: p for p in (FEATURE_ROOT / "bwm").glob("*.npz")}
    matched = {p.name: p for p in feature_dir("bwm").glob("*.npz")}
    if not original or original.keys() != matched.keys():
        raise ValueError(f"Matched extraction incomplete: {len(matched)} matched, {len(original)} original probes")
    for pid, path in matched.items():
        with np.load(original[pid]) as old, np.load(path) as new:
            for key in ("eid", "atlas_id", "xyz", "X_wheel", "wheel_y", *LABEL_KEYS):
                np.testing.assert_array_equal(new[key], old[key], err_msg=f"{pid}: {key}")
            if new["X_task"].shape != old["X_task"].shape:
                raise ValueError(f"{pid}: task feature shape changed")
    print(f"Validated unit identities, trials and identical wheel features across {len(matched)} probes", flush=True)


def run(script, *args, cwd=HERE):
    subprocess.run([sys.executable, "-u", script, *args], cwd=cwd, check=True)


def main():
    validate_features()
    REPORT_OUT.mkdir(exist_ok=True)
    run("make_bwm_depth.py")
    if not out_name("meso", REPORT_HEX_SIZE).exists():
        run("decode_v2.py", "meso")
    for modality in ("bwm", STREAMLINE_MODALITY):
        if not probe_output(modality).exists():
            run("decode_probe.py", modality)
    for modality in ("meso", "bwm", STREAMLINE_MODALITY):
        if not top10_output(modality).exists():
            run("decode_top10.py", modality)
    for modality in ("bwm", STREAMLINE_MODALITY):
        if not centroid_output(modality).exists():
            run("decode_top10.py", "--centroids-only", modality)
    for modality in ("meso", "bwm"):
        if not (REPORT_OUT / f"tuning_{modality}.pqt").exists():
            run("report_tuning.py", modality)
    run("maps_v2.py")
    run("depth_coverage.py")
    run("decode_region.py")
    run("decode_region.py", "--shuffle")
    regional = ("region_variance_stats.csv", "region_variance_per_mouse.csv")
    region_flags = ["--reuse-meso-fit"] if all((REPORT_OUT / name).exists() for name in regional) else []
    run("region_variance.py", *region_flags)
    run("meso_size_scaling.py")
    run("meso_fixed_200_regions.py")
    for region, areas in REGION_OPTIONS.items():
        for modality in ("bwm", "meso"):
            if not score_path(modality, areas).exists():
                flags = ("--meso-reference",) if modality == "meso" else ()
                run("decode_bwm_depth.py", "--region", region, *flags)
        run("depth_profile.py", "--region", region)
    run("depth_profile.py", "--selection-map")
    if not (REPORT_OUT / "wheel_population.pqt").exists():
        run("population.py", cwd=WHEEL)
    run("fig_population.py", cwd=WHEEL)
    run("randomization_figure.py")
    run("mannwhitney_figure.py")
    run("build_report_v7.py")


if __name__ == "__main__":
    main()
