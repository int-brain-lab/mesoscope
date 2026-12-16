"""Decode all valid neurons per mesoscope FOV and plot the registered footprints."""

import argparse
from pathlib import Path

from iblatlas.regions import BrainRegions
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from common import FEATURE_ROOT, HERE, OUT, feature_dir, trial_labels, trial_mask
from decode_v2 import BINARY, OUT_V2, TARGETS, apply_coverage, decode_sets, valid_pools
from extract_meso import _REGION_KEYS
from maps import outline
from maps_v2 import CHANCE, REPORT_CMAP, REPORT_FIGURES, TITLE
from pca_timecourses import LocalMeso, save_cache
from responsiveness import check_units
from sessions import LABEL_KEYS, load_session


def canonical_features(subject, *, allow_missing=False):
    """Identify cached sessions by exact agreement with their retained trial labels."""
    def signature(labels):
        return tuple(np.asarray(labels[key], dtype=np.float64).tobytes() for key in LABEL_KEYS)

    subjects = pd.read_csv(OUT / "session_subjects.csv")
    eids = subjects.loc[subjects.modality.eq("meso") & subjects.subject.eq(subject), "session"]
    by_trials = {}
    for eid in eids:
        feature = feature_dir("meso") / f"{eid}.npz"
        with np.load(feature) as z:
            key = signature(z)
            if key in by_trials:
                raise ValueError(f"Duplicate trial signature for {eid}")
            by_trials[key] = feature

    cache = FEATURE_ROOT.parent / "cortexlab" / "Subjects"
    canonical = (HERE.parents[1] / "canonical_sessions.txt").read_text().split(",")
    paths = sorted(p.strip().replace("\\", "/") for p in canonical if p.strip().startswith(f"{subject}/"))
    if not paths:
        raise ValueError(f"No canonical sessions for {subject}")
    for path in paths:
        features = set()
        for table in (cache / path / "alf").glob("task_*/_ibl_trials.table*.pqt"):
            trials = pd.read_parquet(table)
            match = by_trials.get(signature(trial_labels(trials, trial_mask(trials))))
            if match is not None:
                features.add(match)
        if not features and allow_missing:
            continue
        if len(features) != 1:
            raise ValueError(f"{path}: expected one matching feature file, found {len(features)}")
        yield path, features.pop()


def registered_outline(grid):
    """Sample the four edges of the registered mean-image pixel grid, in order."""
    rows = np.linspace(0, grid.shape[0] - 1, 128).round().astype(int)
    cols = np.linspace(0, grid.shape[1] - 1, 128).round().astype(int)
    xy = np.concatenate([grid[0, cols[:-1], :2], grid[rows[:-1], -1, :2],
                         grid[-1, cols[:0:-1], :2], grid[rows[:0:-1], 0, :2]]) / 1000
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite registered FOV boundary")
    xy[:, 0] = np.abs(xy[:, 0])
    return xy


def prepare_geometry(path, feature, subjects, atlas, cache):
    eid = feature.stem
    fallback = FEATURE_ROOT.parent / "cortexlab" / "Subjects" / path
    source = LocalMeso(subjects / path, fallback=fallback)
    fields, perimeters, coords, ids = [], [], [], []
    with np.load(feature) as original:
        xyz = str(original["xyz_source"])
        skipped = {item.split(":", 1)[0] for item in original["skipped_fovs"]}
        for col in source.list_collections(eid, collection="alf/FOV_*"):
            name = Path(col).name
            if name in skipped:
                raise ValueError(f"{path} {name}: cached extraction omitted this FOV")
            names = {Path(p).name for p in source.list_datasets(eid, collection=col)}
            region_key = next(f"mpciROIs.{key}.npy" for key in _REGION_KEYS
                              if f"mpciROIs.{key}.npy" in names)
            region = source.load_dataset(eid, region_key, collection=col)
            neurons = source.load_dataset(eid, "mpciROIs.mpciROITypes.npy", collection=col).astype(bool)
            roi_xyz = source.load_dataset(eid, f"mpciROIs.{xyz}.npy", collection=col)
            file = source.load_dataset(eid, f"mpciMeanImage.{xyz}.npy", collection=col, download_only=True)
            grid = np.load(file, mmap_mode="r")
            pixel = source.load_dataset(eid, "mpciROIs.stackPos.npy", collection=col)
            np.testing.assert_allclose(grid[pixel[neurons, 0], pixel[neurons, 1]], roi_xyz[neurons],
                                       atol=1e-5, rtol=0, err_msg=f"{path} {name}")
            if not (atlas.id2acronym(region[neurons], mapping="Cosmos") == "Isocortex").all():
                raise ValueError(f"{path} {name}: contains neurons outside the cortical feature cache")
            fields.append(name)
            perimeters.append(registered_outline(grid))
            coords.append(roi_xyz[neurons] / 1000)
            ids.append(region[neurons])
        check_units(np.concatenate(coords), np.concatenate(ids), original)
    save_cache(cache, session_path=path, fovs=np.asarray(fields), outlines=np.stack(perimeters),
               counts=np.asarray([len(p) for p in coords]))
    print(f"{path} {eid[:8]}: verified {len(fields)} registered FOVs and {sum(map(len, coords))} neurons.",
          flush=True)


def decode_session(path, feature, geometry):
    eid = feature.stem
    s = apply_coverage(eid, load_session([feature]), "meso")
    n_trials = len(s["choice"])
    if n_trials < 5:
        raise ValueError(f"{path}: fewer than five retained trials")
    bounds = np.r_[0, np.cumsum(geometry["counts"])]
    pools = [np.arange(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    candidates = {t: valid_pools(s, pools, t) for t in TARGETS}
    # Keep all usable predictors in each FOV regardless of pool size.
    scores = decode_sets(s, {t: [p for p in candidates[t] if len(p)] for t in TARGETS})
    rows = []
    for target in TARGETS:
        estimates = iter(scores[target])
        for fov, n, pool in zip(geometry["fovs"], geometry["counts"], candidates[target]):
            rows.append(dict(session=eid, session_path=path, fov=fov, target=target, n_trials=n_trials,
                             n_neurons=len(pool), n_fov_neurons=n,
                             score=next(estimates) if len(pool) else np.nan))
    return pd.DataFrame(rows)


def plot_scores(subject, tables, geometries, destination, *, targets=TARGETS, save_pdf=True,
                color_reference=None):
    all_xy = np.concatenate([g["outlines"].reshape(-1, 2) for g in geometries])
    left, bottom = all_xy.min(axis=0) - 0.12
    right, top = all_xy.max(axis=0) + 0.12
    cmap = plt.get_cmap(REPORT_CMAP).with_extremes(bad="0.78")
    pooled = pd.concat(tables) if color_reference is None else color_reference
    norms = {}
    for target in targets:
        values = pooled.loc[pooled.target.eq(target), "score"]
        lo, hi = min(values.min(), CHANCE[target]), max(values.max(), CHANCE[target])
        norms[target] = Normalize(lo, hi if hi > lo else lo + 0.01)
    nrows = len(tables)
    height = 1.63 * nrows + 1.35
    fig = plt.figure(figsize=(2.1 * len(targets), height))
    grid = fig.add_gridspec(nrows + 1, len(targets), left=0.15, right=0.99, top=1 - 0.68 / height,
                           bottom=0.45 / height, wspace=0.15, hspace=0.14, height_ratios=[1] * nrows + [0.12])
    for row, (scores, geometry) in enumerate(zip(tables, geometries)):
        path = str(geometry["session_path"])
        for col, target in enumerate(targets):
            norm = norms[target]
            ax = fig.add_subplot(grid[row, col])
            values = scores.loc[scores.target.eq(target)].set_index("fov").reindex(geometry["fovs"]).score
            ax.add_collection(PolyCollection(geometry["outlines"], facecolors=cmap(norm(values)),
                                             edgecolors="0.22", linewidths=0.32, zorder=2))
            outline(ax)
            ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.tick_params(labelsize=6, length=2, bottom=row == nrows - 1, labelbottom=row == nrows - 1,
                           left=col == 0, labelleft=col == 0)
            for name in ("top", "right", "bottom", "left"):
                ax.spines[name].set_visible((name == "bottom" and row == nrows - 1) or
                                             (name == "left" and col == 0))
            if row == 0:
                ax.set_title(TITLE[target], fontsize=9)
            if col == 0:
                pos = grid[row, col].get_position(fig)
                fig.text(0.022, (pos.y0 + pos.y1) / 2, path.split("/")[1], va="center", fontsize=8)
    for col, target in enumerate(targets):
        norm = norms[target]
        cax = fig.add_subplot(grid[-1, col])
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                           ticks=[norm.vmin, norm.vmax], format="%.2f")
        bar.ax.tick_params(labelsize=6, length=2)
        bar.set_label("ROC-AUC" if target in BINARY else "Held-out $R^2$", fontsize=7)
    fig.suptitle(f"{subject} | One decoder per mesoscope FOV", y=1 - 0.10 / height, fontsize=13)
    fig.text(0.015, 1 - 0.42 / height, "AP (mm)", fontsize=7)
    fig.text(0.015, 0.48 / height, "ML (mm)", fontsize=7)
    if save_pdf:
        fig.savefig(destination / "fov_decoder_scores.pdf")
    with (destination / "fov_decoder_scores.png").open("wb") as png:
        fig.savefig(png, format="png", dpi=300)
    plt.close(fig)


def plot_repeated_sessions(subject, start_session=None):
    from fov_decoder_summary import load_repeated_scores

    cache = OUT_V2 / "fov_decoder_maps" / subject
    scores, _, _ = load_repeated_scores(cache)
    destination = REPORT_FIGURES / "fov_decoder_maps" / subject
    selected = scores
    if start_session is not None:
        sessions = scores.session.drop_duplicates().reset_index(drop=True)
        matches = sessions.index[sessions.str.startswith(start_session)]
        if len(matches) != 1 or matches[0] + 2 >= len(sessions):
            raise ValueError("Expected a unique session prefix followed by two repeated sessions.")
        start = matches[0]
        selected = scores.loc[scores.session.isin(sessions.iloc[start:start + 3])]
        destination = destination / f"{sessions.iloc[start][:8]}_and_next_two"
        destination.mkdir(parents=True, exist_ok=True)
    tables, geometries = [], []
    for session, table in selected.groupby("session", sort=False):
        with np.load(cache / f"{session}_geometry.npz") as geometry:
            geometries.append(dict(geometry))
        tables.append(table)
    plot_scores(subject, tables, geometries, destination, targets=(*BINARY, "wheel_trial"),
                save_pdf=False, color_reference=scores)


def main(subject, subjects, prepare_only=False):
    cache = OUT_V2 / "fov_decoder_maps" / subject
    cache.mkdir(parents=True, exist_ok=True)
    atlas = BrainRegions()
    geometries, tables = [], []
    for path, feature in canonical_features(subject):
        metadata = cache / f"{feature.stem}_geometry.npz"
        if not metadata.exists():
            prepare_geometry(path, feature, subjects, atlas, metadata)
        with np.load(metadata) as z:
            geometry = dict(z)
        geometries.append(geometry)
        if prepare_only:
            continue
        checkpoint = cache / f"{feature.stem}_scores.csv"
        if checkpoint.exists():
            scores = pd.read_csv(checkpoint)
        else:
            scores = decode_session(path, feature, geometry)
            tmp = checkpoint.with_suffix(".tmp")
            scores.to_csv(tmp, index=False)
            tmp.replace(checkpoint)
        tables.append(scores)
        print(f"{path} {feature.stem[:8]}: {scores.score.notna().sum()}/{len(scores)} FOV scores.", flush=True)
    if prepare_only:
        return
    pd.concat(tables, ignore_index=True).to_csv(cache / "fov_decoder_scores.csv", index=False)
    destination = REPORT_FIGURES / "fov_decoder_maps" / subject
    destination.mkdir(parents=True, exist_ok=True)
    plot_scores(subject, tables, geometries, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default="SP058")
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Cache the registered outline and ROI counts.")
    mode.add_argument("--repeated-only", action="store_true", help="Plot the repeated-session PNG from cached scores.")
    mode.add_argument("--start-session", help="Plot this repeated session and the next two. Accepts a UUID prefix.")
    args = parser.parse_args()
    if args.repeated_only or args.start_session:
        plot_repeated_sessions(args.subject, args.start_session)
    else:
        main(args.subject, args.subjects, args.prepare_only)
