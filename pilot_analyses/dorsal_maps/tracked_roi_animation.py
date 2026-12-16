"""Render registered chronic ROI footprints on a fixed orthographic view."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from common import HERE
from conditional_tuning import POOLED_CCU_VERSION
from mannwhitney_figure import EXAMPLES_DIR
from tracked_neuron_examples import read_tracking
from tracked_roi_footprints import load_roi_masks


SUBJECT = "SP072"
N_FOVS = 8
# Small relative to the ~700 µm FOV width, allowing modest repositioning.
FOV_MATCH_UM = 100
TILT_DEG = 22
ANGLE = np.deg2rad(TILT_DEG)
AZIMUTH = np.deg2rad(13)
CAMERA = (np.array([[1, 0, 0], [0, np.cos(ANGLE), np.sin(ANGLE)], [0, -np.sin(ANGLE), np.cos(ANGLE)]])
          @ np.array([[np.cos(AZIMUTH), -np.sin(AZIMUTH), 0],
                      [np.sin(AZIMUTH), np.cos(AZIMUTH), 0], [0, 0, 1]]))
OUTPUT = EXAMPLES_DIR / POOLED_CCU_VERSION / "SP072_f28166af_tracked" / "tracked_roi_animation"


def grid_path(fov):
    available = [p for name in ("mlapdv", "mlapdv_estimate")
                 if (p := fov / f"mpciMeanImage.{name}.npy").is_file()]
    if not available:
        raise FileNotFoundError(f"No registered pixel grid in {fov}")
    return available[0]


def repeated_sessions(subjects):
    canonical = {entry.strip() for entry in (HERE.parents[1] / "canonical_sessions.txt").read_text().split(",")}
    cohorts = []
    for path in sorted((subjects / SUBJECT).glob("20*/[0-9][0-9][0-9]")):
        fovs = sorted((path / "alf").glob("FOV_*"))
        if len(fovs) != N_FOVS or not all((f / "mpciROIs.clusterUIDs.csv").is_file() for f in fovs):
            continue
        outlines = []
        for fov in fovs:
            grid = np.load(grid_path(fov), mmap_mode="r")
            corners = grid[[0, 0, -1, -1], [0, -1, 0, -1]]
            if not np.isfinite(corners).all():
                raise ValueError(f"Nonfinite registered FOV corners in {fov}")
            outlines.append(corners)
        outlines = np.stack(outlines)
        session = (path, outlines)
        for cohort in cohorts:
            distances = cdist(cohort[0][1].reshape(N_FOVS, -1), outlines.reshape(N_FOVS, -1)) / 2
            left, right = linear_sum_assignment(distances)
            if np.max(distances[left, right]) <= FOV_MATCH_UM:
                cohort.append(session)
                break
        else:
            cohorts.append([session])
    if not cohorts:
        raise ValueError(f"No complete {N_FOVS}-FOV tracking sessions for {SUBJECT}.")
    cohort = max(cohorts, key=lambda group: len({path.parent.name for path, _ in group}))
    by_day = {}
    for path, outlines in cohort:
        day = path.parent.name
        relpath = path.relative_to(subjects).as_posix()
        if day not in by_day or relpath in canonical:
            by_day[day] = (path, outlines)
    return [by_day[day] for day in sorted(by_day)]


def registered_points(tracking, colors):
    """Read sparse mask pixels in image order, with opacity relative to each ROI peak."""
    positions, styles = [], []
    used = set()
    n_rois = 0
    for fov, ids in tracking.items():
        keep = np.array([uid in colors for uid in ids])
        grid_file = grid_path(fov)
        grid = np.load(grid_file, mmap_mode="r")
        masks = load_roi_masks(fov).asformat("coo")
        if masks.shape != (len(ids), *grid.shape[:2]) or grid.shape[-1] != 3:
            raise ValueError(f"Tracking, mask and MLAPDV grid shapes disagree for {fov}.")
        include = keep[masks.coords[0]] & (masks.data > 0)
        roi, y, x = masks.coords[:, include]
        weight = masks.data[include]
        if not len(weight):
            continue
        if not np.isfinite(weight).all():
            raise ValueError(f"Nonfinite ROI weights in {fov}.")
        unique, lookup = np.unique(roi, return_inverse=True)
        if not np.array_equal(unique, np.flatnonzero(keep)):
            raise ValueError(f"Selected tracked ROIs lack positive mask pixels in {fov}.")
        peaks = np.zeros(len(unique), dtype=weight.dtype)
        np.maximum.at(peaks, lookup, weight)
        xyz = grid[y, x]
        if not np.isfinite(xyz).all():
            raise ValueError(f"Nonfinite registered ROI pixels in {fov}.")
        rgb = np.array([colors[ids[i]] for i in unique])
        styles.append(np.column_stack([rgb[lookup], weight / peaks[lookup]]))
        positions.append(xyz)
        used.update(ids[i] for i in unique)
        n_rois += len(unique)
    return np.concatenate(positions), np.concatenate(styles), used, n_rois


def render_frame(positions, rgba, limits, day):
    projected = positions @ CAMERA.T
    depth_order = np.argsort(projected[:, 2], kind="stable")
    fig = plt.figure(figsize=(9, 7), dpi=180, facecolor="white")
    ax = fig.add_axes((0.025, 0.025, 0.95, 0.95))
    ax.set(xlim=limits[0], ylim=limits[1], aspect="equal")
    ax.set_axis_off()
    # Approximate the projected native pixel footprint at the export scale.
    ax.scatter(projected[depth_order, 0], projected[depth_order, 1], c=rgba[depth_order],
               marker="s", s=0.10, linewidths=0)
    fig.text(0.95, 0.94, day, ha="right", va="top", fontsize=18, fontweight="bold")
    triad = fig.add_axes((0.055, 0.065, 0.118, 0.12))
    for direction, label, xoff, yoff in zip(CAMERA[:2].T, ("ML", "AP", "DV"), (0.07, 0.06, -0.07),
                                            (0, 0.04, -0.01)):
        x, y = direction
        triad.annotate("", xy=(x, y), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": "0.35"})
        triad.text(x + xoff, y + yoff, label, fontsize=7, va="center",
                   ha="right" if label == "DV" else "left", color="0.25")
    triad.set(xlim=(-0.45, 1.4), ylim=(-0.24, 1.2), aspect="equal")
    triad.set_axis_off()
    fig.canvas.draw()
    result = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return result


def save_gif(images, output):
    # Use one palette throughout so a cluster is not recolored when the frame changes.
    sample = Image.new("RGB", (360, 280 * len(images)), "white")
    for i, image in enumerate(images):
        sample.paste(image.resize((360, 280), Image.Resampling.NEAREST), (0, i * 280))
    palette = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    colors = palette.getpalette()[:765] + [255, 255, 255]
    palette.putpalette(colors)
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    pending = output.with_name(f"{output.stem}_staged.gif")
    frames[0].save(pending, save_all=True, append_images=frames[1:], duration=550,
                   loop=0, disposal=2, optimize=False, background=255)
    pending.replace(output)


def main(subjects, output):
    sessions = repeated_sessions(subjects)
    daily = [(path, read_tracking(path)[0]) for path, _ in sessions]
    appearances = defaultdict(list)
    for i, (_, fields) in enumerate(daily, 1):
        for uid in {uid for ids in fields.values() for uid in ids if uid}:
            appearances[uid].append(i)
    uids = sorted(uid for uid, days in appearances.items() if 2 * len(days) >= len(daily))
    if not uids:
        raise ValueError("No tracked clusters meet the day coverage threshold.")
    rng = np.random.default_rng(42)
    hsv = np.column_stack([rng.random(len(uids)), rng.uniform(0.68, 0.96, len(uids)),
                           rng.uniform(0.68, 0.94, len(uids))])
    colors = dict(zip(uids, hsv_to_rgb(hsv)))
    print(f"{len(daily)} days; {len(uids)} clusters on at least {(len(daily) + 1)//2} days.", flush=True)
    bounds = np.concatenate([perimeters.reshape(-1, 3) for _, perimeters in sessions]) @ CAMERA[:2].T
    limits = list(zip(bounds.min(axis=0) - 110, bounds.max(axis=0) + 110))
    images, rows, actual = [], [], Counter()
    for i, (path, tracking) in enumerate(daily, 1):
        xyz, rgba, used, n_rois = registered_points(tracking, colors)
        actual.update(used)
        label = f"D{i}"
        images.append(render_frame(xyz, rgba, limits, label))
        rows.append(dict(frame=label, session=path.relative_to(subjects).as_posix(),
                         n_clusters=len(used), n_rois=n_rois))
        print(f"{label} {rows[-1]['session']}: {len(used)} clusters, {len(xyz):,} weighted pixels.",
              flush=True)
    if any(actual[uid] != len(appearances[uid]) for uid in uids):
        raise ValueError("Rendered and tracked day counts disagree.")
    output.mkdir(parents=True, exist_ok=True)
    save_gif(images, output / f"{SUBJECT}_tracked_roi_masks.gif")
    pd.DataFrame(rows).to_csv(output / "frames.csv", index=False)
    pd.DataFrame([dict(cluster_uid=uid, n_days=len(appearances[uid]),
                       days=" ".join(f"D{i}" for i in appearances[uid]),
                       color="#" + "".join(f"{int(round(v*255)):02x}" for v in colors[uid]))
                  for uid in uids]).to_csv(output / "clusters.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main(args.subjects, args.output)
