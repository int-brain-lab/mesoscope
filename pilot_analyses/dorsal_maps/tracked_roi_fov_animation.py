"""Animate SP072's best-tracked FOV in native image pixels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd
from PIL import Image

from tracked_neuron_examples import read_tracking
from tracked_roi_animation import OUTPUT, SUBJECT, save_gif
from tracked_roi_footprints import load_roi_masks


def tracking_by_field(subjects, sessions):
    fields = defaultdict(list)
    geometry = defaultdict(list)
    for session in sessions:
        anchor = subjects / session
        tracking, _ = read_tracking(anchor)
        meta = next(iter(sorted(anchor.glob("raw_imaging_data_*/_ibl_rawImagingData.meta.json"))))
        fovs = json.loads(meta.read_text(encoding="utf-8-sig"))["FOV"]
        for fov, ids in tracking.items():
            index = int(fov.name.rsplit("_", 1)[1])
            corners = fovs[index]["MM"]
            geometry[fov.name].append(np.array([corners[key] for key in
                                                ("topLeft", "topRight", "bottomLeft", "bottomRight")]))
            fields[fov.name].append((fov, ids))
    return {name: days for name, days in fields.items()
            if len(days) == len(sessions)
            and np.max(np.linalg.norm(np.stack(geometry[name]) - geometry[name][0], axis=-1)) <= 0.1}


def select_field(fields, minimum):
    qualified = {}
    for name, days in fields.items():
        appearances = defaultdict(list)
        for i, (_, uids) in enumerate(days, 1):
            for uid in set(uids) - {""}:
                appearances[uid].append(i)
        qualified[name] = {uid: seen for uid, seen in appearances.items() if len(seen) >= minimum}
    if not qualified:
        raise ValueError("No FOV with a stable scan location across all days.")
    best = max(sorted(qualified), key=lambda name: (len(qualified[name]),
                                                    sum(map(len, qualified[name].values()))))
    print("Clusters meeting coverage by FOV:", {name: len(group) for name, group in qualified.items()}, flush=True)
    return best, qualified[best]


def native_frame(fov, ids, colors):
    """Alpha-composite weighted footprints at the stored native mask pixels."""
    masks = load_roi_masks(fov).asformat("coo")
    selected = np.array([uid in colors for uid in ids])
    keep = selected[masks.coords[0]] & (masks.data > 0)
    roi, y, x = masks.coords[:, keep]
    weights = masks.data[keep]
    order = np.argsort(roi, kind="stable")
    roi, y, x, weights = roi[order], y[order], x[order], weights[order]
    unique, starts, counts = np.unique(roi, return_index=True, return_counts=True)
    if not np.array_equal(unique, np.flatnonzero(selected)) or not np.isfinite(weights).all():
        raise ValueError(f"{fov}: missing or invalid selected ROI weights.")
    image = np.ones((*masks.shape[1:], 3), dtype=np.float32)
    # Give overlaps the same stacking order across days, independent of ROI row changes.
    for index in sorted(range(len(unique)), key=lambda i: ids[unique[i]]):
        sl = slice(starts[index], starts[index] + counts[index])
        pixels = y[sl], x[sl]
        data = weights[sl]
        alpha = (data / data.max())[:, None]
        image[pixels] = (1 - alpha) * image[pixels] + alpha * colors[ids[unique[index]]]
    return image, {ids[i] for i in unique}, len(unique)


def label_frame(image, day, field):
    fig = plt.figure(figsize=(6, 6), dpi=180, facecolor="white")
    ax = fig.add_axes((0.115, 0.10, 0.83, 0.83))
    ax.imshow(image, interpolation="nearest", origin="upper")
    ax.set(xlabel="Column (px)", ylabel="Row (px)")
    ax.tick_params(labelsize=8, length=2)
    for spine in ax.spines.values():
        spine.set_color("0.6")
        spine.set_linewidth(0.5)
    fig.text(0.115, 0.975, f"{SUBJECT} · {field}", va="top", fontsize=10)
    fig.text(0.945, 0.975, day, ha="right", va="top", fontsize=15, fontweight="bold")
    fig.canvas.draw()
    frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return frame


def main(subjects, output):
    cohort = pd.read_csv(output / "frames.csv")
    fields = tracking_by_field(subjects, cohort.session)
    best, appearances = select_field(fields, (len(cohort) + 1) // 2)
    old_colors = pd.read_csv(output / "clusters.csv").set_index("cluster_uid").color
    colors = {uid: np.asarray(to_rgb(old_colors[uid]), dtype=np.float32) for uid in appearances}
    images, rows = [], []
    for i, (fov, ids) in enumerate(fields[best]):
        frame, session = cohort.iloc[i][["frame", "session"]]
        image, used, n_rois = native_frame(fov, ids, colors)
        expected = {uid for uid, seen in appearances.items() if i + 1 in seen}
        if used != expected:
            raise ValueError(f"{session}: rendered and tracked clusters disagree.")
        images.append(label_frame(image, frame, best))
        rows.append(dict(frame=frame, session=session, fov=best, n_clusters=len(used), n_rois=n_rois))
        print(f"{frame} {session}: {len(used)} clusters.", flush=True)
    stem = f"{SUBJECT}_{best}_raw_masks"
    save_gif(images, output / f"{stem}.gif")
    pd.DataFrame(rows).to_csv(output / f"{stem}_frames.csv", index=False)
    pd.DataFrame([dict(cluster_uid=uid, n_days=len(seen), days=" ".join(f"D{i}" for i in seen),
                       color=old_colors[uid]) for uid, seen in sorted(appearances.items())]).to_csv(
        output / f"{stem}_clusters.csv", index=False)
    print(f"{best}: {len(appearances):,} clusters over {len(images)} frames.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main(args.subjects, args.output)
