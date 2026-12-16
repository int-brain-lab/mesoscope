"""Plot each selected cluster's mean-stratified PETHs over its tracked days."""

import argparse
from datetime import date
from pathlib import Path
from uuid import UUID

from iblatlas.regions import BrainRegions
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from conditional_tuning import POOLED_CCU_VERSION
from decode_v2 import BINARY
from fov_decoder_maps import canonical_features
from mannwhitney_figure import (
    EXAMPLES_DIR, PETH_WINDOW, aligned_events, balanced_peth, balanced_peth_groups,
    event_activity, load_example_features, roi_locations, save_figure_exports,
)
from null_targets import NullCatalog
from randomization_figure import ranked_contrast
from sessions import session_files
from tracked_neuron_examples import read_tracking, tracked_trials
from tracked_roi_footprints import load_roi_masks, physical_crop, plot_weighted_overlay, roi_footprint, session_pixel_sizes


GALLERY = EXAMPLES_DIR / POOLED_CCU_VERSION / "SP058_e6331946_tracked"
TITLES = dict(stim="Stimulus", choice="Choice", feedback="Feedback")


def summarize_days(days):
    stimuli = {key: np.concatenate([labels[key] for _, labels, _, _, _ in days])
               for key in ("c_L", "c_R")}
    levels, contrast = ranked_contrast(stimuli)
    summaries = []
    for day, labels, time, peths, cached in days:
        rng = np.random.default_rng(0)
        panels = [[(*balanced_peth(peths[target], masks, rng), color)
                   for masks, color in balanced_peth_groups(labels, target, levels, contrast)]
                  for target in BINARY]
        summaries.append((day, time, panels, cached))
    return summaries


def neuron_ylim(days):
    values = np.concatenate([
        array.ravel() for _, _, panels, _ in days
        for curves in panels for mean, interval, _ in curves
        for array in (mean, interval) if array is not None
    ])
    low, high = min(0., np.nanmin(values)), np.nanmax(values)
    pad = (high - low) * 0.04
    return low - pad, high + pad


def plot_days(title, short_title, days, footprints, stem, ylim, *, targets=BINARY, figsize=(2.1, 7.15)):
    width, figure_height = figsize
    fig, axes = plt.subplots(len(days), 1 + len(targets), figsize=figsize, squeeze=False,
                             width_ratios=[0.7, *([1] * len(targets))])
    fig.subplots_adjust(left=0.28 / width, right=0.985, bottom=0.63 / figure_height,
                        top=1 - 0.586 / figure_height, hspace=0.15, wspace=0.10)
    fig.suptitle(short_title, y=1 - 0.107 / figure_height, fontsize=10, fontweight="bold")
    columns = [BINARY.index(target) for target in targets]
    first_day = date.fromisoformat(days[0][0])
    for i, (day, time, panels, cached) in enumerate(days):
        footprint = axes[i, 0]
        mask, background, extent, peak = footprints[day]
        plot_weighted_overlay(footprint, mask, background, extent=extent, peak=peak,
                              scale_bar=i == len(days) - 1)
        for j, column in enumerate(columns, 1):
            ax = axes[i, j]
            ax.axvline(0, color="0.8", linewidth=0.5, zorder=0)
            for mean, interval, color in panels[column]:
                if interval is not None:
                    ax.fill_between(time, *interval, color=color, alpha=0.2, linewidth=0)
                ax.plot(time, mean, color=color, linewidth=0.65)
            ax.set(xlim=PETH_WINDOW, ylim=ylim)
            ax.set_axis_off()
        relative_day = (date.fromisoformat(day) - first_day).days
        label = f"D{relative_day}" + ("" if cached else "*")
        footprint.text(-0.12, 0.5, label, transform=footprint.transAxes,
                       ha="right", va="center", fontsize=7)
    for ax, target in zip(axes[0, 1:], targets):
        ax.set_title(TITLES[target], fontsize=7, fontweight="bold", pad=4)
    rect = axes[-1, 1].get_position()
    scale = fig.add_axes([rect.x0, 0.243 / figure_height, rect.width, rect.height])
    scale.set(xlim=PETH_WINDOW, ylim=ylim)
    scale.set_axis_off()
    height = max(tick for tick in (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10)
                 if tick <= (ylim[1] - ylim[0]) * 0.65)
    x0, y0 = -0.75, ylim[0]
    scale.plot([x0, x0, x0 + 1], [y0 + height, y0, y0], color="0.15", linewidth=0.85)
    scale.annotate(f"{height:g} norm.", (x0, y0 + height / 2), xytext=(-4, 0),
                   textcoords="offset points", ha="right", va="center", fontsize=7)
    scale.annotate("1 s", (x0 + 0.5, y0), xytext=(0, -3), textcoords="offset points",
                   ha="center", va="top", fontsize=7)
    if any(not cached for _, _, _, cached in days):
        fig.text(0.985, 0.272 / figure_height, "* Raw tracked ROI", ha="right", fontsize=7)
    staging = stem.with_name(f"{stem.name}_staged")
    for path in save_figure_exports(fig, staging.with_suffix(".svg"), title):
        path.replace(stem.with_suffix(path.suffix))
    plt.close(fig)


def main(uids, subjects, *, gallery=GALLERY, manifests=("examples.csv",), first_last=False, both=False):
    examples = pd.concat([pd.read_csv(gallery / manifest) for manifest in manifests]).set_index("cluster_uid")
    if uids:
        examples = examples.loc[uids]
    scheduled = {uid: {row.session, *row.tracked_sessions.split("; ")} for uid, row in examples.iterrows()}
    paths = sorted(set.union(*scheduled.values()))
    subject = examples.session.str.split("/").str[0].unique().item()
    session_ids = {path: feature.stem for path, feature in canonical_features(subject, allow_missing=True)}
    catalog, regions = NullCatalog("meso"), BrainRegions()
    features = session_files("meso", report=True)
    days = {uid: [] for uid in examples.index}
    footprints = {uid: {} for uid in examples.index}
    for path in paths:
        wanted = [uid for uid in days if path in scheduled[uid]]
        sid = session_ids[path]
        session_path = subjects / path
        tracking, _ = read_tracking(session_path)
        source = catalog.session(sid)
        feature, = features[sid]
        session, metadata = load_example_features(sid, feature, source)
        trials, trials_path = tracked_trials(path, session_path, sid, feature, source, metadata)
        events = aligned_events(session_path, metadata["task_collection"], source.labels["acquisition"],
                                session, trials_path)
        task = (trials["intervals_0"].min(), trials["intervals_1"].max())
        if not np.isfinite(task).all() or task[0] >= task[1]:
            raise ValueError(f"{path}: invalid task time range.")
        units = {location: unit for unit, location in enumerate(roi_locations(session_path, session, metadata, regions))}
        hits = {uid: [] for uid in wanted}
        for fov, cluster_uids in tracking.items():
            for roi, uid in enumerate(cluster_uids):
                if uid in hits:
                    hits[uid].append((fov, roi))
        date = path.split("/")[1]
        labels = {key: session[key] for key in ("block", "c_L", "c_R", "choice", "reward")}
        pixel_sizes = session_pixel_sizes(session_path)
        masks_by_fov, images_by_fov = {}, {}
        for uid, matches in hits.items():
            if len(matches) != 1:
                raise ValueError(f"{path}: expected one tracked ROI for {uid}; found {len(matches)}.")
            (fov, roi), = matches
            if fov not in masks_by_fov:
                masks_by_fov[fov] = load_roi_masks(fov)
                images_by_fov[fov] = np.load(fov / "mpciMeanImage.images.npy", mmap_mode="r")
            pixels, weights, shape = roi_footprint(fov, roi, masks_by_fov[fov])
            image = images_by_fov[fov]
            native_shape, pitch = pixel_sizes[fov.name]
            if not image.shape == shape == native_shape:
                raise ValueError(f"{fov}: mean image, footprint, and metadata dimensions differ.")
            footprints[uid][date] = physical_crop(pixels, weights, image, pitch)
            unit = units.get((fov, roi))
            if unit is None:
                print(f"{date}: using the raw tracked ROI for {uid} (outside the cortical feature cache).", flush=True)
            time, peths = event_activity(fov, roi, unit, metadata, events, session, normalize_task=task)
            days[uid].append((date, labels, time, peths, unit is not None))
        print(f"{date}: aligned {len(wanted)} tracked neurons.", flush=True)
    output = gallery / "across_days"
    output.mkdir(exist_ok=True)
    for uid, raw in days.items():
        records = summarize_days(raw)
        patches = footprints[uid]
        ylim = neuron_ylim(records)
        region = examples.at[uid, "region"]
        title, short_title = f"{uid} ({region})", f"{region} · {uid[:8]}"
        stem = output / f"{uid}_meanstratified_across_days"
        if first_last or both:
            selected = records[:5] + records[-2:]
            plot_days(title, short_title, selected, patches, stem.with_name(f"{stem.name}_first5_last2"), ylim,
                      targets=("stim", "feedback"), figsize=(1.65, 3.75))
        if not first_last:
            plot_days(title, short_title, records, patches, stem, ylim)
        print(f"{uid}: exported {len(records)} tracked days with y-limits {ylim[0]:.3f} to {ylim[1]:.3f}.",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uids", nargs="*", type=lambda value: str(UUID(value)))
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    parser.add_argument("--gallery", type=Path, default=GALLERY)
    parser.add_argument("--manifest", action="append", help="Examples CSV in the gallery. May be repeated.")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--first-last", action="store_true",
                        help="Render only stimulus and feedback on the first five and last two tracked days.")
    layout.add_argument("--both", action="store_true", help="Render both across-day layouts.")
    args = parser.parse_args()
    if not args.uids and args.gallery == GALLERY and not args.manifest:
        parser.error("Specify the cluster UIDs or pass --gallery to plot all selected examples.")
    main(list(dict.fromkeys(args.uids)), args.subjects, gallery=args.gallery,
         manifests=args.manifest or ("examples.csv",),
         first_last=args.first_last, both=args.both)
