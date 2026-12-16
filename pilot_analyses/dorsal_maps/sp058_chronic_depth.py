"""Estimate pial depth and longitudinal depth variation in SP058's repeated FOVs."""

import argparse
from itertools import combinations
from pathlib import Path

from iblatlas.regions import BrainRegions
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FEATURE_ROOT, feature_dir
from decode_v2 import OUT_V2
from fov_decoder_summary import SUBJECT, load_repeated_scores
from make_bwm_depth import streamline_depth_um
from mannwhitney_figure import roi_locations
from maps_v2 import REPORT_FIGURES
from tracked_neuron_examples import read_tracking


CACHE = OUT_V2 / "fov_decoder_maps" / SUBJECT
DATA = CACHE / "roi_depth_um"
FIGURES = REPORT_FIGURES / "fov_decoder_maps" / SUBJECT / "repeated_fovs"
MIN_TRACKED_DAYS = 3
EXCLUDED_DATES = pd.to_datetime(["2024-06-28", "2024-07-15"])
COORDINATES = ["ml_mm", "ap_mm", "dv_mm"]


def roi_table(subjects):
    scores, fields, _ = load_repeated_scores(CACHE)
    sessions = scores[["session", "session_path", "date"]].drop_duplicates().sort_values("date")
    sessions = sessions.loc[~sessions.date.isin(EXCLUDED_DATES)]
    regions = BrainRegions()
    observations = []
    for row in sessions.itertuples(index=False):
        session_path = subjects / row.session_path
        cached_path = FEATURE_ROOT.parent / "cortexlab" / "Subjects" / row.session_path
        with np.load(feature_dir("meso") / f"{row.session}.npz") as features:
            units = {key: features[key] for key in ("xyz", "atlas_id")}
            metadata = {"xyz_source": str(features["xyz_source"]),
                        "skipped_fovs": {item.split(":", 1)[0] for item in features["skipped_fovs"]}}
        locations = roi_locations(cached_path, units, metadata, regions)
        tracking, _ = read_tracking(session_path, roi_metadata_path=cached_path)
        tracking = {fov.name: uids for fov, uids in tracking.items()}
        table = pd.DataFrame({
            "session": row.session, "date": row.date,
            "fov": [fov.name for fov, _ in locations],
            "roi": [roi for _, roi in locations],
            "cluster_uid": [tracking[fov.name][roi] if fov.name in tracking else None for fov, roi in locations],
        })
        if set(table.fov) != set(fields):
            raise ValueError(f"{row.session_path}: feature FOVs differ from repeated-FOV analysis.")
        table["cluster_uid"] = table.cluster_uid.replace("", None)
        table["xyz_source"] = metadata["xyz_source"]
        table[["ml_mm", "ap_mm", "dv_mm"]] = units["xyz"]
        table["atlas_id"] = units["atlas_id"]
        observations.append(table)
        print(f"{row.session_path}: {len(table):,} ROIs, {len(tracking)}/{len(fields)} tracking files.", flush=True)
    table = pd.concat(observations, ignore_index=True)
    xyz = table[["ml_mm", "ap_mm", "dv_mm"]].to_numpy()
    table["depth_um"] = streamline_depth_um(xyz)
    return table


def unique_tracked_rois(table):
    tracked = table.loc[table.cluster_uid.notna()]
    return tracked.loc[~tracked.duplicated(["session", "cluster_uid"], keep=False)].dropna(subset=["depth_um"])


def longitudinal(table):
    tracked = unique_tracked_rois(table)
    groups = tracked.groupby("cluster_uid", sort=False)
    tracked = tracked.loc[groups.cluster_uid.transform("size").ge(MIN_TRACKED_DAYS)].copy()
    groups = tracked.groupby("cluster_uid", sort=False)
    tracked["offset_um"] = tracked.depth_um - groups.depth_um.transform("median")
    within = groups.agg(n_days=("session", "size"), sd_um=("depth_um", "std"))
    return tracked, within


def distribution(ax, table, dates):
    spacing = 5
    maximum = table.depth_um.max()
    edges = np.arange(0, maximum + spacing * 1.01, spacing)
    groups = table.groupby("date").depth_um
    hist = np.array([np.histogram(groups.get_group(date), bins=edges)[0] for date in dates])
    percent = 100 * hist / hist.sum(axis=1, keepdims=True)
    image = ax.imshow(percent, extent=(edges[0], edges[-1], len(dates) - .5, -.5),
                      aspect="auto", cmap="Blues", vmin=0, interpolation="nearest")
    quantiles = groups.quantile([.25, .5, .75]).unstack().reindex(dates)
    ax.hlines(np.arange(len(dates)), quantiles[.25], quantiles[.75], color="#e0903b", linewidth=1)
    ax.scatter(quantiles[.5], np.arange(len(dates)), s=10, color="#bd5219", zorder=3)
    ax.set_yticks(np.arange(len(dates)), dates.strftime("%d %b"))
    ax.tick_params(axis="y", length=0, labelsize=7)
    return image


def first_day_pairs(table, dates):
    first = unique_tracked_rois(table.loc[table.date.isin(dates[:2])])
    return first.loc[first.groupby("cluster_uid").date.transform("nunique").eq(2)]


def paired_changes(earlier, later):
    """Return matched ROIs with signed depth changes and 3D displacements in microns."""
    matched = earlier.join(later[[*COORDINATES, "depth_um"]], how="inner", rsuffix="_later",
                           validate="one_to_one")
    matched["depth_difference_um"] = matched.depth_um_later - matched.depth_um
    displacement = matched[[f"{key}_later" for key in COORDINATES]].to_numpy() - matched[COORDINATES].to_numpy()
    matched["distance_um"] = 1000 * np.linalg.norm(displacement, axis=1)
    return matched


def pairwise_depth_differences(table, dates):
    tracked = unique_tracked_rois(table)
    by_date = {date: group.set_index("cluster_uid") for date, group in tracked.groupby("date")}
    empty = tracked.iloc[:0].set_index("cluster_uid")
    rows = []
    for earlier, later in combinations(dates, 2):
        matched = paired_changes(by_date.get(earlier, empty), by_date.get(later, empty))
        rows.append(dict(earlier_date=earlier, later_date=later, n_shared_rois=len(matched),
                         mean_difference_um=matched.depth_difference_um.mean(),
                         max_abs_difference_um=matched.depth_difference_um.abs().max(),
                         mean_distance_um=matched.distance_um.mean(), max_distance_um=matched.distance_um.max()))
    return pd.DataFrame(rows)


def plot_pair_matrix(fig, ax, pairs, dates, column, title, signed=False):
    matrix = pairs.pivot(index="earlier_date", columns="later_date", values=column)
    matrix = matrix.reindex(index=dates, columns=dates)
    matrix = matrix.combine_first(-matrix.T if signed else matrix.T).to_numpy()
    limit = max(1., np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 1.
    norm = plt.Normalize(-limit if signed else 0, limit)
    image = ax.imshow(np.ma.masked_invalid(matrix), origin="upper", cmap="RdBu_r" if signed else "magma",
                      norm=norm, interpolation="none")
    day = np.arange(len(dates))
    ax.set_xticks(day, dates.strftime("%d %b"), rotation=90, fontsize=6)
    ax.set_yticks(day, dates.strftime("%d %b"), fontsize=6)
    ax.tick_params(length=0)
    ax.set(xlabel="Comparison day", ylabel="Reference day")
    ax.set_title(title, fontsize=10)
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04, label="Column − row (µm)" if signed else "µm")


def plot(table, first, pairs):
    dates = pd.DatetimeIndex(table.date.unique()).sort_values()
    fig = plt.figure(figsize=(13, 10.2))
    outer = fig.add_gridspec(2, 1, height_ratios=(1, 1.85), left=.07, right=.94, top=.89,
                             bottom=.08, hspace=.27)
    fig.suptitle("SP058 · Chronic ROI depth and displacement", x=.07, ha="left", fontweight="bold")
    fig.text(.07, .932, f"{len(dates)} sessions · {table.depth_um.notna().sum():,} depth estimates", fontsize=9)

    top = outer[0].subgridspec(1, 7, width_ratios=(1, 1, .055, 1, .055, 1, .055), wspace=.31)
    depth_norm = plt.Normalize(first.depth_um.min(), first.depth_um.max())
    ml = (first.ml_mm.min() - .1, first.ml_mm.max() + .1)
    ap = (first.ap_mm.min() - .1, first.ap_mm.max() + .1)
    example = [first.loc[first.date.eq(date)].set_index("cluster_uid") for date in dates[:2]]
    changes = paired_changes(*example)
    fig.text(.07, .907, f"{dates[0]:%d %b} to {dates[1]:%d %b} · {len(changes):,} matched clusters",
             fontsize=10, fontweight="bold")
    for i, date in enumerate(dates[:2]):
        ax = fig.add_subplot(top[i])
        points = example[i]
        scatter = ax.scatter(points.ml_mm, points.ap_mm, c=points.depth_um, norm=depth_norm, cmap="turbo",
                             s=2.5, linewidths=0, rasterized=True)
        ax.set(xlim=ml, ylim=ap, aspect="equal", xlabel="ML (mm)")
        ax.set_title(f"{date:%d %b} · Pial depth", fontsize=11)
        if i == 0:
            ax.set_ylabel("AP (mm)")
        else:
            ax.tick_params(labelleft=False)
    depth_bar = fig.colorbar(scatter, cax=fig.add_subplot(top[2]))
    depth_bar.ax.set_title("µm", fontsize=8)
    depth_bar.ax.invert_yaxis()

    depth_limit = max(1., changes.depth_difference_um.abs().max())
    norms = (plt.Normalize(-depth_limit, depth_limit),
             plt.Normalize(changes.distance_um.min(), changes.distance_um.max()))
    for i, column, title, cmap, norm in zip(
            (3, 5), ("depth_difference_um", "distance_um"),
            ("Pial depth change", "3D displacement"), ("RdBu_r", "magma"), norms):
        ax = fig.add_subplot(top[i])
        scatter = ax.scatter(changes.ml_mm, changes.ap_mm, c=changes[column], norm=norm, cmap=cmap,
                             s=2.5, linewidths=0, rasterized=True)
        ax.set(xlim=ml, ylim=ap, aspect="equal", xlabel=f"ML on {dates[0]:%d %b} (mm)")
        ax.tick_params(labelleft=False)
        ax.set_title(title, fontsize=11)
        bar = fig.colorbar(scatter, cax=fig.add_subplot(top[i + 1]))
        bar.ax.set_title("µm", fontsize=8)
        if column == "depth_difference_um":
            bar.ax.invert_yaxis()

    lower = outer[1].subgridspec(1, 2, width_ratios=(.84, 2.1), wspace=.40)
    heatmap = fig.add_subplot(lower[0])
    image = distribution(heatmap, table, dates)
    bar = fig.colorbar(image, ax=heatmap, fraction=.056, pad=.035)
    bar.set_label("ROIs per bin (%)", fontsize=8)
    heatmap.set_title("Session depth distributions", fontsize=11, loc="left")
    heatmap.set_xlabel("Depth from pia (µm)")

    matrices = lower[1].subgridspec(2, 2, hspace=.47, wspace=.44)
    for i, (column, title) in enumerate((
        ("mean_difference_um", "Mean pial depth difference"),
        ("max_abs_difference_um", "Maximum absolute pial depth difference"),
        ("mean_distance_um", "Mean 3D displacement"),
        ("max_distance_um", "Maximum 3D displacement"),
    )):
        plot_pair_matrix(fig, fig.add_subplot(matrices[i // 2, i % 2]), pairs, dates, column, title, signed=i == 0)
    stem = FIGURES / "SP058_chronic_roi_depth_um"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(subjects):
    table = roi_table(subjects)
    tracked, within = longitudinal(table)
    if within.empty:
        raise ValueError("No clusters passed the longitudinal tracking requirement.")
    dates = pd.DatetimeIndex(table.date.unique()).sort_values()
    first = first_day_pairs(table, dates)
    if first.empty:
        raise ValueError("No unambiguous shared clusters with valid depth on the first two days.")
    DATA.mkdir(parents=True, exist_ok=True)
    table.to_parquet(DATA / "roi_depths.pqt", index=False)
    within.to_csv(DATA / "cluster_depth_variation.csv")
    pairs = pairwise_depth_differences(table, dates)
    pairs.to_csv(DATA / "pairwise_depth_differences.csv", index=False)
    table.groupby("date").agg(n_rois=("roi", "size"), n_depth=("depth_um", "count"),
                              median_um=("depth_um", "median")).join(
        tracked.groupby("date").agg(n_tracked=("cluster_uid", "size"),
                                    median_offset_um=("offset_um", "median"))).to_csv(DATA / "session_depths.csv")
    plot(table, first, pairs)
    print(f"Depth estimates: {table.depth_um.notna().sum():,}/{len(table):,}; {len(within):,} repeated clusters.")
    print(within.sd_um.quantile([.25, .5, .75, .95]).to_string())
    print(f"Shared clusters on the first two days: {first.cluster_uid.nunique():,}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    main(parser.parse_args().subjects)
