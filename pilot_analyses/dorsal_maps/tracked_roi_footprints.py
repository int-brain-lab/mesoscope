"""Read centroid-centered footprints and preview renderings for tracked ROIs."""

import argparse
from datetime import date
import json
from pathlib import Path
from uuid import UUID

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd
import sparse

from mannwhitney_figure import save_figure_exports
from tracked_neuron_examples import read_tracking


CROP_UM = 40


def session_pixel_sizes(session_path):
    """Read native row and column microns per pixel from the acquisition FOVs."""
    files = sorted(session_path.glob("raw_imaging_data_*/_ibl_rawImagingData.meta.json"))
    if not files:
        raise FileNotFoundError(f"No imaging metadata for {session_path}")
    fields = json.loads(files[0].read_text(encoding="utf-8-sig"))["FOV"]
    pitches = {}
    for i, field in enumerate(fields):
        nx, ny, _ = field["nXnYnZ"]
        corners = field["MM"]
        origin = np.asarray(corners["topLeft"])
        row = 1000 * np.linalg.norm(np.asarray(corners["bottomLeft"]) - origin) / ny
        column = 1000 * np.linalg.norm(np.asarray(corners["topRight"]) - origin) / nx
        if not np.isfinite([row, column]).all() or min(row, column) <= 0:
            raise ValueError(f"{session_path}: invalid pixel size for FOV {i}.")
        pitches[f"FOV_{i:02d}"] = ((ny, nx), (row, column))
    return pitches


def load_roi_masks(fov):
    masks = sparse.load_npz(fov / "mpciROIs.masks.sparse_npz")
    roi_types = np.load(fov / "mpciROIs.mpciROITypes.npy", mmap_mode="r")
    if masks.ndim != 3 or masks.shape[0] != len(roi_types) or masks.fill_value != 0:
        raise ValueError(f"{fov}: expected a zero-filled ROI × row × column mask array.")
    return masks


def roi_footprint(fov, roi, masks):
    """Read a single ROI in ALF row order, keeping its coordinates and weights sparse."""
    footprint = masks[roi].asformat("coo")
    if not np.isfinite(footprint.data).all() or (footprint.data < 0).any():
        raise ValueError(f"{fov}, ROI {roi}: invalid footprint weights.")
    foreground = footprint.data > 0
    if not foreground.any():
        raise ValueError(f"{fov}, ROI {roi}: empty footprint.")
    return footprint.coords[:, foreground], footprint.data[foreground], footprint.shape


def crop_half_width(footprints):
    radius = max(int(np.abs(pixels - np.rint(pixels.mean(axis=1))[:, None]).max())
                 for pixels in footprints)
    return max(12, radius + 2)


def plot_weighted_overlay(ax, mask, background, *, extent=None, peak=None, scale_bar=False):
    lo, hi = np.nanpercentile(background, [1, 99.5])
    ax.imshow(background, cmap="gray", vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
    rgba = np.empty((*mask.shape, 4))
    rgba[..., :3] = to_rgb("#46e4c1")
    rgba[..., 3] = mask / (mask.max() if peak is None else peak)
    ax.imshow(rgba, extent=extent, interpolation="nearest")
    if extent is not None:
        radius = CROP_UM / 2
        ax.set(xlim=(-radius, radius), ylim=(radius, -radius))
        if scale_bar:
            ax.plot([-17, -7], [17, 17], color="white", linewidth=1, solid_capstyle="butt")
            ax.text(-17, 15, "10 µm", color="white", fontsize=4.5, va="bottom")
    ax.set_axis_off()


def centroid_crop(pixels, weights, half_width, image=None, *, allow_clip=False):
    """Crop around the geometric centroid rounded to the nearest native pixel."""
    center = np.rint(pixels.mean(axis=1)).astype(int)
    origin = center - half_width
    shape = tuple(np.broadcast_to(2 * np.asarray(half_width) + 1, (2,)))
    y, x = pixels - origin[:, None]
    inside = (y >= 0) & (y < shape[0]) & (x >= 0) & (x < shape[1])
    if not allow_clip and not inside.all():
        raise ValueError("The requested crop would clip the footprint.")
    patch = np.zeros(shape, dtype=weights.dtype)
    patch[y[inside], x[inside]] = weights[inside]
    if image is None:
        return patch, None

    # Pad beyond image edges so each row keeps the same crop and scale.
    background = np.full(patch.shape, np.nan, dtype=float)
    y0, x0 = np.maximum(origin, 0)
    y1, x1 = np.minimum(origin + shape, image.shape)
    iy, ix = np.array([y0, x0]) - origin
    background[iy:iy + y1 - y0, ix:ix + x1 - x0] = image[y0:y1, x0:x1]
    return patch, background


def physical_crop(pixels, weights, image, pitch):
    half_width = np.ceil(CROP_UM / (2 * np.asarray(pitch))).astype(int)
    mask, background = centroid_crop(pixels, weights, half_width, image, allow_clip=True)
    dy, dx = (half_width + 0.5) * pitch
    return mask, background, (-dx, dx, dy, -dy), weights.max()


def preview(uid, subjects, gallery):
    row = pd.read_csv(gallery / "examples.csv").set_index("cluster_uid").loc[uid]
    paths = sorted([row.session, *row.tracked_sessions.split("; ")])
    selected = [paths[0], paths[len(paths) // 2], paths[-1]]
    samples = []
    for path in selected:
        fields, _ = read_tracking(subjects / path)
        matches = [(fov, roi) for fov, uids in fields.items() for roi, value in enumerate(uids) if value == uid]
        if len(matches) != 1:
            raise ValueError(f"{path}: expected one ROI for {uid}, found {len(matches)}.")
        (fov, roi), = matches
        pixels, weights, shape = roi_footprint(fov, roi, load_roi_masks(fov))
        image = np.load(fov / "mpciMeanImage.images.npy", mmap_mode="r")
        if image.shape != shape:
            raise ValueError(f"{fov}: mean image and footprint dimensions differ.")
        samples.append((path, pixels, weights, image))
        print(f"{path}: {fov.name}, ROI {roi}, {weights.size} mask pixels.", flush=True)

    half_width = crop_half_width(pixels for _, pixels, _, _ in samples)
    fig, axes = plt.subplots(3, 3, figsize=(4.0, 3.85))
    fig.subplots_adjust(left=0.19, right=0.98, top=0.83, bottom=0.13, wspace=0.20, hspace=0.14)
    title = f"{row.region} · {uid[:8]}"
    fig.suptitle(title, y=0.98, fontsize=11, fontweight="bold")
    for i, (path, pixels, weights, image) in enumerate(samples):
        mask, background = centroid_crop(pixels, weights, half_width, image)
        silhouette, intensity, overlay = axes[i]
        silhouette.imshow(mask > 0, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        relative_weight = mask / mask.max()
        intensity.imshow(relative_weight, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        plot_weighted_overlay(overlay, mask, background)
        day = date.fromisoformat(path.split("/")[1])
        silhouette.text(-0.12, 0.5, f"{day.day} {day:%b}", transform=silhouette.transAxes,
                        ha="right", va="center", fontsize=8)
        for ax in axes[i]:
            ax.set_axis_off()
    for ax, label in zip(axes[0], ("Silhouette", "Mask weights", "Weighted overlay")):
        ax.set_title(label, fontsize=8, fontweight="bold")
    scale = axes[-1, 0]
    y = 2 * half_width + 2.6
    scale.plot([3, 13], [y, y], color="0.2", linewidth=0.9, clip_on=False, scalex=False, scaley=False)
    scale.text(8, y + 1.3, "10 px", ha="center", va="top", fontsize=7)
    fig.text(0.98, 0.038, "Weights shown relative to each mask’s peak", ha="right", fontsize=7)
    output = gallery / "footprint_preview"
    output.mkdir(exist_ok=True)
    save_figure_exports(fig, output / f"{uid[:8]}_footprint_options.svg", title)
    plt.close(fig)


if __name__ == "__main__":
    from tracked_neuron_peth_days import GALLERY

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uid", type=lambda value: str(UUID(value)))
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    parser.add_argument("--gallery", type=Path, default=GALLERY)
    args = parser.parse_args()
    preview(args.uid, args.subjects, args.gallery)
