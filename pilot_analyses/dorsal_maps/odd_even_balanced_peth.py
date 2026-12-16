"""Render even-trial class differences ordered by independent odd trials."""
import argparse
from pathlib import Path

from iblatlas.regions import BrainRegions
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from build_report_v7 import REPORT
from common import OUT as ANALYSIS_OUT, REPORT_OUT, WINDOWS, _strata
from extract_meso import SkipFOV, fov_source
from pca_timecourses import save_cache
from plotstyle import NATURE_SINGLE_COL_IN
from regional_peth import CENTERS, EDGES, imaging_bin_means
from responsiveness import OUT as RESPONSIVENESS, check_units, cohort_jobs, meso_source
from sessions import LABEL_KEYS


OUT = REPORT_OUT / "odd_even_balanced_peth"
TARGETS = ("stim", "choice", "feedback")
TITLES = ("Stimulus side\nL − R", "Choice\nCW − CCW", "Feedback\nReward − no reward")
SAMPLE_SIZE = 300
COLOR_LIMIT = 0.40


def split_classes(labels, target, odd, covered, *, stim_contrast=None):
    """Give each retained stratum equal weight within each of the four class/split groups."""
    pairs = _strata(labels, target)
    if target == "stim":
        signed = labels["c_R"] - labels["c_L"]
        magnitudes = ([stim_contrast] if stim_contrast is not None
                      else np.unique(np.abs(signed[signed != 0])))
        candidates = [(j, mag, a & (signed == -mag), b & (signed == mag))
                      for j, (a, b) in enumerate(pairs) for mag in magnitudes]
    else:
        candidates = [(j, np.nan, a, b) for j, (a, b) in enumerate(pairs)]
    weights = np.zeros((len(odd), 2))
    rows = []
    for stratum, contrast, a, b in candidates:
        masks = [c & split & covered for split in (odd, ~odd) for c in (a, b)]
        counts = [int(mask.sum()) for mask in masks]
        kept = all(counts)
        rows.append(dict(target=target, stratum=stratum, contrast=contrast, included=kept,
                         odd_first=counts[0], odd_second=counts[1], even_first=counts[2], even_second=counts[3]))
        if kept:
            for i, (mask, n) in enumerate(zip(masks, counts)):
                weights[mask, i // 2] += (1 if i % 2 == 0 else -1) / n
    n_strata = sum(row["included"] for row in rows)
    if not n_strata:
        detail = f" at {stim_contrast:.0%} contrast" if target == "stim" and stim_contrast is not None else ""
        raise ValueError(f"No complete odd/even strata for {target}{detail}.")
    return weights / n_strata, rows


def session_fields(local, session, original, atlas):
    skipped = {entry.split(":", 1)[0] for entry in original["skipped_fovs"]}
    xyz_key = f"mpciROIs.{original['xyz_source']}.npy"
    fields, coords, ids = [], [], []
    for fov in local.list_collections(session, collection="alf/FOV_*"):
        if fov.rsplit("/", 1)[-1] in skipped:
            continue
        names = {Path(p).name for p in local.list_datasets(session, collection=fov)}
        try:
            signal, name, times, offsets, xyz, atlas_ids, keep = fov_source(
                local, session, fov, names, atlas, xyz_key
            )
        except SkipFOV:
            continue
        if name != "mpci.ROIActivityDeconvolved.npy" or name != str(original["signal"]):
            raise ValueError(f"{fov}: the matched report trace is not deconvolved activity.")
        if not len(keep):
            continue
        if not np.all(np.diff(times) > 0):
            raise ValueError(f"{fov}: imaging times are not strictly increasing.")
        fields.append((signal, times, offsets, keep))
        coords.append(xyz[keep] / 1000)
        ids.append(atlas_ids[keep])
    check_units(np.concatenate(coords), np.concatenate(ids), original)
    return fields


def trial_design(trials, acquisition, labels, fields, *, stim_contrast=None):
    # One set of eligible trials and matched strata for every ROI in the session.
    start = max(times[0] + max(offsets[keep]) for _, times, offsets, keep in fields)
    stop = min(times[-1] + min(offsets[keep]) for _, times, offsets, keep in fields)
    odd = acquisition % 2 == 0  # Acquisition indices are zero-based.
    events, weights, support = [], [], []
    for target in TARGETS:
        times = trials[WINDOWS["meso"][target][0]].to_numpy(dtype=float)[acquisition]
        covered = np.isfinite(times) & (times + EDGES[0] >= start) & (times + EDGES[-1] <= stop)
        design, rows = split_classes(labels, target, odd, covered, stim_contrast=stim_contrast)
        use = (design != 0).any(axis=1)
        events.append(times[use])
        weights.append(design[use])
        support.extend(rows)
    return events, weights, pd.DataFrame(support)


def field_differences(field, events, weights):
    signal, times, offsets, keep = field
    traces = (np.asarray(signal[:, keep], dtype=np.float32) if signal.flags.f_contiguous
              else np.array(signal, dtype=np.float32, copy=True, order="C")[:, keep])
    delta = np.full((len(keep), len(TARGETS), 2, len(CENTERS)), np.nan, dtype=np.float32)
    scale = np.full(len(keep), np.nan)
    for shift in np.unique(offsets[keep]):
        rows = np.flatnonzero(offsets[keep] == shift)
        for start in range(0, len(rows), 32):
            chunk = rows[start:start + 32]
            samples = np.ascontiguousarray(traces[:, chunk].T)
            finite_rows = np.isfinite(samples).all(axis=1)
            if not finite_rows.any():
                continue
            samples = samples[finite_rows]
            p95 = np.percentile(samples, 95, axis=1)
            scale[chunk[finite_rows]] = p95
            use = p95 > 0
            if use.any():
                normalized = np.clip(samples[use] / p95[use, None], 0, 1)
                means = imaging_bin_means(normalized, times + shift, events, False, trial_weights=weights)
                delta[chunk[finite_rows][use]] = np.stack(list(means), axis=1)
    return delta, scale


def render(session, subject, region, responsive, sample, delta, limit, *, stim_contrast=None):
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(NATURE_SINGLE_COL_IN, 5.25), sharey=True)
    matrix_width, gap, left = 0.628, 0.18, 0.53  # inches
    right = left + 3 * matrix_width + 2 * gap
    width = fig.get_figwidth()
    fig.subplots_adjust(left=left / width, right=right / width, top=0.86, bottom=0.12,
                        wspace=gap / matrix_width)
    norm = Normalize(-limit, limit)
    signed_peaks = []
    sorted_units = []
    for i, (ax, target, title) in enumerate(zip(axes, TARGETS, TITLES)):
        odd, even = delta[sample, i, 0], delta[sample, i, 1]
        _, start, stop = WINDOWS["meso"][target]
        window = odd[:, (CENTERS >= start) & (CENTERS < stop)]
        peak = np.take_along_axis(window, np.abs(window).argmax(axis=1)[:, None], axis=1)[:, 0]
        order = np.argsort(-peak, kind="stable")
        signed_peaks.append(peak[order])
        sorted_units.append(sample[order])
        image = ax.imshow(even[order], cmap="RdBu_r", norm=norm, interpolation="nearest", aspect="auto",
                          extent=(EDGES[0], EDGES[-1], SAMPLE_SIZE + 0.5, 0.5))
        ax.axvline(0, color="#777777", linestyle=":", linewidth=0.7)
        if target == "stim" and stim_contrast is not None:
            title = f"Stimulus ({stim_contrast:.0%})\nL − R"
        ax.set_title(title, fontsize=6)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([1, SAMPLE_SIZE // 2, SAMPLE_SIZE])
        ax.tick_params(axis="y", length=0, labelleft=i == 0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Neuron rank from odd trials")
    fig.suptitle(f"{subject} · {region}", y=0.972, fontweight="bold", fontsize=10)
    fig.text(0.5, 0.92, f"{SAMPLE_SIZE} of {responsive:,} responsive neurons · {session[:8]}",
             ha="center", fontsize=7)
    fig.supxlabel("Time from event onset (s)", y=0.049, fontsize=7)
    cax = fig.add_axes([(right + 0.11) / width, 0.28, 0.06 / width, 0.43])
    fig.colorbar(image, cax=cax, label="Even-trial activity difference", extend="both",
                 ticks=np.linspace(-limit, limit, 5))
    return fig, np.stack(sorted_units), np.stack(signed_peaks)


def contrast_suffix(stim_contrast):
    return "" if stim_contrast is None else f"_stim_{100 * stim_contrast:g}pct"


def extract(session, subjects, stim_contrast=None):
    job, = cohort_jobs("meso", subjects, [session])
    _, _, path, _, _, source, metadata = job
    with np.load(path) as feature:
        original = {key: feature[key] for key in ("xyz", "atlas_id", "task_collection", "xyz_source",
                                                  "signal", "skipped_fovs", *LABEL_KEYS)}
    with np.load(source) as saved:
        labels = {key: saved[key] for key in ("acquisition", "feature_index")}
    local, trials = meso_source(session, original, labels, *metadata)
    atlas = BrainRegions()
    fields = session_fields(local, session, original, atlas)
    conditions = {key: original[key][labels["feature_index"]] for key in LABEL_KEYS}
    events, weights, strata = trial_design(trials, labels["acquisition"], conditions, fields,
                                          stim_contrast=stim_contrast)
    print(strata.groupby("target").included.agg(["sum", "size"]).to_string(), flush=True)
    deltas, scales = [], []
    for i, field in enumerate(fields, 1):
        difference, scale = field_differences(field, events, weights)
        deltas.append(difference)
        scales.append(scale)
        print(f"{i}/{len(fields)} fields, {len(scale)} neurons", flush=True)
    delta, scale = np.concatenate(deltas), np.concatenate(scales)
    regions = atlas.id2acronym(original["atlas_id"], mapping="Beryl")
    table = pd.read_parquet(RESPONSIVENESS / "neurons_all.pqt",
                            filters=[("modality", "==", "meso"), ("session", "==", session)]).sort_values("unit")
    np.testing.assert_array_equal(table.unit, np.arange(len(regions)))
    np.testing.assert_array_equal(table.atlas_id, original["atlas_id"])
    responsive = table.responsive.to_numpy()
    raw = OUT / (session + contrast_suffix(stim_contrast))
    save_cache(raw / "per_neuron.npz", difference=delta, p95=scale, responsive=responsive,
               region=regions.astype(str), unit=table.unit.to_numpy(), edges=EDGES, targets=TARGETS,
               split=("odd", "even"))
    strata.to_csv(raw / "strata.csv", index=False)


def plot_session(session, seed, limit, stim_contrast=None):
    subjects = pd.read_csv(ANALYSIS_OUT / "session_subjects.csv")
    subject = subjects.loc[subjects.modality.eq("meso") & subjects.session.eq(session), "subject"].unique().item()
    suffix = contrast_suffix(stim_contrast)
    raw = OUT / (session + suffix)
    with np.load(raw / "per_neuron.npz") as cached:
        np.testing.assert_array_equal(cached["edges"], EDGES)
        np.testing.assert_array_equal(cached["targets"], TARGETS)
        np.testing.assert_array_equal(cached["unit"], np.arange(len(cached["region"])))
        delta, regions, responsive = (cached[k] for k in ("difference", "region", "responsive"))
    valid = np.isfinite(delta).all(axis=(1, 2, 3))
    rng = np.random.default_rng(seed)
    region_counts, samples = [], {}
    for region in np.unique(regions):
        within = (regions == region) & responsive
        eligible = np.flatnonzero(within & valid)
        plotted = within.sum() >= SAMPLE_SIZE and len(eligible) >= SAMPLE_SIZE
        region_counts.append(dict(region=region, responsive=int(within.sum()), usable_responsive=len(eligible),
                                  plotted=plotted))
        if plotted:
            samples[region] = np.sort(rng.choice(eligible, SAMPLE_SIZE, replace=False))
    pd.DataFrame(region_counts).to_csv(raw / "regions.csv", index=False)
    if not samples:
        print(f"No region has {SAMPLE_SIZE} responsive neurons with valid traces.")
        return
    destination = REPORT / "figures" / "odd_even_balanced_peth" / f"{subject}_{session[:8]}{suffix}"
    destination.mkdir(parents=True, exist_ok=True)
    order_rows = []
    with PdfPages(destination / "regional_heatmaps.pdf") as pdf:
        for region, sample in samples.items():
            fig, units, peaks = render(session, subject, region, int(((regions == region) & responsive).sum()),
                                      sample, delta, limit, stim_contrast=stim_contrast)
            pdf.savefig(fig)
            fig.savefig(destination / f"{region}.png", dpi=300)
            plt.close(fig)
            for i, target in enumerate(TARGETS):
                order_rows.extend(dict(region=region, target=target, rank=j, unit=u, odd_signed_peak=p)
                                  for j, (u, p) in enumerate(zip(units[i], peaks[i]), 1))
    pd.DataFrame(order_rows).to_csv(raw / "heatmap_order.csv", index=False)
    print(f"{subject}: {len(samples)} regions, common colour range from {-limit:.4f} to {limit:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="Matched mesoscope session UUID")
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    parser.add_argument("--seed", type=int, default=0, help="Random seed for selecting responsive neurons")
    parser.add_argument("--plot-only", action="store_true", help="Redraw from saved per-neuron differences")
    parser.add_argument("--stim-contrast", type=float,
                        help="Restrict stimulus comparisons to one absolute contrast (1 for 100%%).")
    parser.add_argument("--color-limit", type=float, default=COLOR_LIMIT,
                        help="Positive limit for the shared color scale centered at zero")
    args = parser.parse_args()
    if not np.isfinite(args.color_limit) or args.color_limit <= 0:
        parser.error("--color-limit must be finite and positive.")
    if args.stim_contrast is not None and not 0 < args.stim_contrast <= 1:
        parser.error("--stim-contrast must be greater than zero and at most one.")
    if not args.plot_only:
        extract(args.session, args.subjects, args.stim_contrast)
    plot_session(args.session, args.seed, args.color_limit, args.stim_contrast)
