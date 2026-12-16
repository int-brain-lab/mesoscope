"""Plot session-weighted responsiveness in the matched report cohort."""
import argparse
from pathlib import Path

from iblatlas.regions import BrainRegions
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from build_report_v7 import FIGURES, REPORT, figure_tex
from common import OUT, interp_window_means
from extract_meso import fov_source
from mannwhitney_figure import SESSION, roi_locations
from pca_timecourses import save_cache
from plotstyle import NATURE_ONEHALF_COL_IN, panel_label, save_with_caption, style_axes
from responsiveness import (ALPHA, OUT as RESULTS, P_COLS, WINDOWS, cohort_jobs, intervals,
                            meso_source, response_tests)
from sessions import LABEL_KEYS


LABELS = ("Any\nwindow", "After\nstimulus", "Before\nmovement", "After\nmovement", "After\nreward")
RESPONSES = ["responsive", *P_COLS]
EXAMPLE = RESULTS / "gallery_session_positive_peth.npz"
EXAMPLE_UNIT = 1434  # MOp unit with one significant, positive post-movement response.
BASELINE_COLOR = "#81aec6"
TEST_COLOR = "#ad8bc8"
PETH_LIMIT = 0.6


def binned_trial_activity(trace, frames, events, edges):
    """Average recorded frame values in each event-relative bin and trial."""
    bounds = np.searchsorted(frames, events[:, None] + edges)
    finite = np.isfinite(trace)
    cumulative = np.r_[0, np.cumsum(np.where(finite, trace, 0), dtype=np.float64)]
    counts = np.diff(np.r_[0, np.cumsum(finite)][bounds], axis=1)
    totals = np.diff(cumulative[bounds], axis=1)
    return np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)


def extract_example():
    job, = cohort_jobs("meso", Path("Y:/Subjects"), [SESSION])
    _, session, file, _, _, source, metadata = job
    with np.load(file) as feature:
        original = {key: feature[key] for key in ("atlas_id", "xyz", "task_collection", "xyz_source",
                                                    "signal", "skipped_fovs", *LABEL_KEYS)}
    with np.load(source) as saved:
        labels = {key: saved[key] for key in ("acquisition", "feature_index")}
    local, trials = meso_source(session, original, labels, *metadata)
    atlas = BrainRegions()
    skipped = {entry.split(":", 1)[0] for entry in original["skipped_fovs"]}
    locations = roi_locations(local.path, original, {**original, "skipped_fovs": skipped}, atlas)
    stored = pd.read_parquet(RESULTS / "neurons_all.pqt", filters=[("modality", "==", "meso"),
                                                                  ("session", "==", session),
                                                                  ("unit", "==", EXAMPLE_UNIT)])
    example = stored.iloc[0]
    unit = int(example.unit)
    path, roi = locations[unit]
    fov = path.relative_to(local.path).as_posix()
    names = {Path(p).name for p in local.list_datasets(session, collection=fov)}
    signal, _, frames, offsets, _, _, keep = fov_source(
        local, session, fov, names, atlas, f"mpciROIs.{original['xyz_source']}.npy"
    )
    trace = np.asarray(signal[:, roi], dtype=np.float32)
    sampling_times = frames + offsets[roi]
    rewarded = trials["feedbackType"].to_numpy()[labels["acquisition"]] == 1
    iv = intervals(trials, labels["acquisition"])
    support = (iv[..., 0] >= frames[0] + max(offsets[keep])) & (iv[..., 1] <= frames[-1] + min(offsets[keep]))
    activity = interp_window_means(trace[None], frames, offsets[[roi]], iv)
    activity = np.where(support[None], activity, np.nan)
    pvalues = response_tests(activity, rewarded)[P_COLS].to_numpy()[0]
    np.testing.assert_allclose(pvalues, example[P_COLS].to_numpy(dtype=float))
    matched = activity[0][:, [0, 3]]
    comparison_means = matched[np.isfinite(matched).all(axis=1)].mean(axis=0)
    if comparison_means[1] <= comparison_means[0] or (pvalues < ALPHA).tolist() != [False, False, True, False]:
        raise ValueError("The example must have one significant, positive post-movement response.")
    dt = np.median(np.diff(frames))
    n_bins = int(np.ceil(PETH_LIMIT / dt))
    time = np.arange(-n_bins, n_bins + 1) * dt
    edges = np.r_[time - dt / 2, time[-1] + dt / 2]
    traces, errors = [], []
    for event, use in ((1, support[:, 0] & support[:, 1]),
                       (2, support[:, 0] & support[:, 2] & support[:, 3]),
                       (4, support[:, 0] & support[:, 4] & rewarded)):
        event_time = trials[WINDOWS[event][1]].to_numpy()[labels["acquisition"]][use]
        values = binned_trial_activity(trace, sampling_times, event_time, edges)
        traces.append(np.nanmean(values, axis=0))
        errors.append(np.nanstd(values, axis=0, ddof=1) / np.sqrt(np.isfinite(values).sum(axis=0)))
    region = atlas.id2acronym(original["atlas_id"][[unit]], mapping="Beryl")[0]
    uid = pd.read_csv(path / "mpciROIs.uuids.csv").loc[roi, "uuids"]
    save_cache(EXAMPLE, time=time, traces=traces, sem=errors, pvalues=pvalues, region=region,
               comparison_means=comparison_means,
               session=session, uid=uid, unit=unit)


def plot_example(fig, axes):
    with np.load(EXAMPLE) as example:
        time, traces, errors, pvalues = (example[k] for k in ("time", "traces", "sem", "pvalues"))
        region = str(example["region"])
    groups = ((1,), (2, 3), (4,))
    plt.setp(axes, ylim=(min(0, np.nanmin(traces - errors)), 1.08 * np.nanmax(traces + errors)),
             xlim=(-PETH_LIMIT, PETH_LIMIT))
    for ax, trace, sem, title, indices in zip(axes, traces, errors,
                                         ("Stimulus onset", "First wheel movement", "Reward delivery"), groups):
        window_transform = ax.get_xaxis_transform()
        ax.axvline(0, color="0.55", lw=0.65, ls=":")
        for i in ((0, *indices) if ax is axes[0] else indices):
            _, _, start, stop = WINDOWS[i]
            ax.plot([start, stop], [1.055, 1.055], color=TEST_COLOR if i else BASELINE_COLOR,
                    lw=4, solid_capstyle="butt", transform=window_transform, clip_on=False)
            if i == 0:
                continue
            p = pvalues[i - 1]
            label = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            center = (start + stop) / 2
            ax.text(center * (1.33 if len(indices) == 2 else 1), 1.105, label, ha="center", va="bottom",
                    transform=window_transform, fontsize=6, fontweight="bold" if p < ALPHA else "normal")
        if len(indices) == 2:
            ax.plot([0, 0], [1.018, 1.09], color=fig.get_facecolor(), lw=0.7,
                    transform=window_transform, clip_on=False)
        ax.fill_between(time, trace - sem, trace + sem, color="#29252d", alpha=0.22, linewidth=0)
        ax.plot(time, trace, color="#29252d", lw=1)
        ax.set_title(title, pad=22)
        style_axes(ax)
        ax.set_xticks([-PETH_LIMIT, 0, PETH_LIMIT])
    axes[0].set_ylabel("Activity (a.u.)")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[1].set_xlabel("Time from event onset (s)")
    panel_label(axes[0], "c", x=-0.07, y=1.51)
    n_pass = int((pvalues < ALPHA).sum())
    fig.text(0.54, 0.46, f"Example mesoscope neuron ({region})   |   Responsive ({n_pass}/4 tests)",
             ha="center", fontweight="bold")
    axes[1].legend(handles=[Patch(color=BASELINE_COLOR, label="Baseline"),
                            Patch(color=TEST_COLOR, label="Test window")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.43), ncol=2, frameon=False)


def session_summary(units, rng):
    """Equal weight per session, resampling animals with all their sessions."""
    sessions = units.groupby(["lab", "subject", "session"])[RESPONSES].mean()
    animals = sessions.groupby(level=["lab", "subject"])
    sums, counts = animals.sum().to_numpy(), animals.size().to_numpy()
    draws = rng.integers(len(counts), size=(10_000, len(counts)))
    shuffled = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    lo, hi = np.quantile(shuffled, [0.025, 0.975], axis=0)
    return sessions.mean().to_numpy(), lo, hi, len(sessions)


def main():
    units = pd.read_parquet(RESULTS / "neurons_all.pqt")
    subjects = pd.read_csv(OUT / "session_subjects.csv", usecols=["modality", "session", "lab", "subject"])
    units = units.merge(subjects.drop_duplicates(), on=["modality", "session"], how="left", validate="many_to_one")
    if units[["lab", "subject", *P_COLS]].isna().any().any():
        raise ValueError("Every neuron needs an animal ID and four valid p-values.")
    units[P_COLS] = units[P_COLS].lt(ALPHA)
    bwm = units.loc[units.modality.eq("bwm")]
    panels = (
        ("Mesoscope", units.loc[units.modality.eq("meso")], "tab:green"),
        ("BWM", bwm, "tab:purple"),
    )
    fig = plt.figure(figsize=(NATURE_ONEHALF_COL_IN, 4.25))
    summary = fig.add_gridspec(1, 2, left=0.14, right=0.97, bottom=0.60, top=0.89, wspace=0.20)
    axes = [fig.add_subplot(summary[0, 0])]
    axes.append(fig.add_subplot(summary[0, 1], sharex=axes[0], sharey=axes[0]))
    rng = np.random.default_rng(0)
    x = np.arange(len(LABELS))
    for letter, ax, (title, data, color) in zip("ab", axes, panels):
        mean, lo, hi, n_sessions = session_summary(data, rng)
        bars = ax.bar(x, mean, width=0.62, color=color, linewidth=0)
        for bar in bars[1:]:
            bar.set_alpha(0.52)
        ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="none",
                    ecolor="#242424", elinewidth=0.8, capsize=2)
        ax.set_title(title, fontweight="bold", pad=14)
        ax.text(0.5, 1.035, f"n = {len(data):,} neurons", ha="center", transform=ax.transAxes, fontsize=6)
        style_axes(ax, categorical_x=True)
        ax.set_xticks(x, LABELS, fontsize=5.5)
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(axis="x", length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dedede", linewidth=0.5)
        panel_label(ax, letter, x=-0.045, y=1.16)
        print(f"Panel {letter}: {len(data):,} neurons, {n_sessions} sessions", np.round(mean, 4))
    axes[0].set_xlim(-0.5, len(x) - 0.5)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Responsive neurons\n(% per session)")
    axes[1].tick_params(labelleft=False)
    examples = fig.add_gridspec(1, 3, left=0.14, right=0.97, bottom=0.17, top=0.35, wspace=0.23)
    example_axes = [fig.add_subplot(examples[0, 0])]
    example_axes.extend(fig.add_subplot(examples[0, i], sharey=example_axes[0]) for i in (1, 2))
    plot_example(fig, example_axes)

    stem = FIGURES["responsiveness"]
    panels_pdf, _, _ = save_with_caption(
        fig, stem,
        ["Mesoscope.", "BWM at all cortical depths.",
         "Example mesoscope neuron from the tuning-gallery session. PETHs show mean recorded "
         "deconvolved activity in native frame-width bins with shaded standard errors across trials. "
         "Bars above the traces mark the baseline and four test windows. The $p$-values come from comparing the per-trial "
         "activity in each test window with the pre-stimulus baseline."],
        "responsiveness",
        "Neuronal responsiveness. Bars are the mean across sessions of the fraction of neurons "
        "with a two-sided Wilcoxon rank-sum test $p < 0.01$ versus the 300 ms pre-stimulus baseline "
        "for the indicated 300 ms window or any of the four windows. Both samples in the reward "
        "comparison use rewarded trials. Sessions receive equal weight and error bars show 95\\% "
        "confidence intervals from resampling animals with all their sessions. Panel counts refer to neurons.",
        compile_pdf=False, bbox_inches=None,
    )
    report_stem = REPORT / "figures" / "responsiveness"
    report_stem.with_suffix(".pdf").write_bytes(panels_pdf.read_bytes())
    report_stem.with_suffix(".tex").write_text(figure_tex("responsiveness", stem), encoding="utf-8")
    fig.savefig(report_stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-example", action="store_true", help="Refresh the PETH from the mesoscope recording.")
    args = parser.parse_args()
    if args.extract_example or not EXAMPLE.is_file():
        extract_example()
    main()
