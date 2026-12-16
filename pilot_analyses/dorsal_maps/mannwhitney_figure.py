"""Show full-session task tuning for a stimulus-side-tuned mesoscope neuron."""
import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from common import (ALPHA, REPORT_OUT, WINDOWS, _strata, interp_window_means, isocortex_mask,
                    trial_labels, trial_mask)
from conditional_tuning import POOLED_CCU_VERSION, unit_tuning_dir
from decode_v2 import BINARY, apply_coverage
from null_significance import pooled_masks, unstratified_u
from null_targets import N_DRAWS, ROOT, NullCatalog
from plotstyle import (CHOICE_COLORS, FEEDBACK_COLORS, NATURE_DOUBLE_COL_IN, NATURE_SINGLE_COL_IN,
                       panel_label, save_with_caption)
from randomization_figure import CONTRAST_CMAP, contrast_colorbar, ranked_contrast
from sessions import load_session, session_files


SESSION = "c14efa12-5931-490b-b445-3552044a9c54"
UNIT = 7057  # zero-based feature row within the session
SESSION_PATH = Path("Y:/Subjects/SP076/2025-11-18/001")
FOV, ROI = "FOV_06", 662  # source of the retained feature row UNIT
FIGURES_DIR = Path(__file__).resolve().parent / "report_v7" / "figures"
EXAMPLES_DIR = FIGURES_DIR / "tuned_neuron_examples"
VISUAL_REGIONS = ("VISp", "VISa", "VISam")
AUDITORY_REGIONS = ("AUDd", "AUDp", "AUDpo", "AUDv")
GALLERY_AREAS = {"VISp": ("VISp",), "VIS": VISUAL_REGIONS, "AUD": AUDITORY_REGIONS}
EXAMPLES_PER_TARGET = 4
PETH_WINDOW = (-1.2, 1.5)  # seconds relative to each event
PETH_TICKS = (-1, 0, 1)
COMPANION_WIDTH_IN = 4.45
GALLERY_HEIGHT_IN = 5.0
PETH_BOOTSTRAP_DRAWS = 1000
BLOCK_COLORS = {0.2: "#ead6ee", 0.8: "#d5e3f0"}
SIDE_COLORS = (CONTRAST_CMAP(0.0), CONTRAST_CMAP(1.0))
WHEEL_TURN_COLORS = (CHOICE_COLORS[1], CHOICE_COLORS[-1])
PANELS = {
    "stim": ("Stimulus side", ("L", "R"), SIDE_COLORS),
    "choice": ("Choice", ("L", "R"), WHEEL_TURN_COLORS),
    "feedback": ("Feedback", ("+", "-"), (FEEDBACK_COLORS[1], FEEDBACK_COLORS[0])),
}
EVENT_LABELS = {"stim": "stimulus onset", "choice": "first movement", "feedback": "feedback"}


def load_example_session(session_id):
    catalog = NullCatalog("meso")
    source = catalog.session(session_id)
    path, = session_files("meso", report=True)[session_id]
    session, metadata = load_example_features(session_id, path, source)
    name = f"{path.stem}_{N_DRAWS}_{source.fingerprint[:12]}_{catalog.fingerprint[:12]}.pqt"
    tests = {target: pd.read_parquet(unit_tuning_dir(ROOT, "meso", target) / name).set_index("unit")
             for target in BINARY}
    return session, tests, source, metadata


def load_example_features(session_id, path, source):
    session = apply_coverage(session_id, load_session([path]), "meso")
    source.validate(session, source.view())
    with np.load(path) as features:
        metadata = {key: str(features[key]) for key in ("task_collection", "xyz_source", "signal")}
        metadata["skipped_fovs"] = {entry.split(":", 1)[0] for entry in features["skipped_fovs"]}
    return session, metadata


def unstratified_tests(session, source, units):
    """Compare classes after pooling the trials used in the stratified plots."""
    return {target: unstratified_u(session, source, target, units) for target in BINARY}


def aligned_events(session_path, collection, acquisition, session, trials_path=None):
    from one.alf.io import load_object

    trials = (load_object(session_path / collection, "trials") if trials_path is None
              else pd.read_parquet(trials_path))
    if not trial_mask(trials)[acquisition].all():
        raise ValueError("The source acquisition trials do not pass the report trial mask.")
    for key, values in trial_labels(trials, acquisition).items():
        np.testing.assert_array_equal(values, session[key], err_msg=key)
    return {target: np.asarray(trials[WINDOWS["meso"][target][0]], dtype=float)[acquisition]
            for target in BINARY}


def event_activity(fov, roi, unit, metadata, events, session, *, normalize_task=None):
    """Align an ROI to the report's retained trials at its native cadence."""
    if unit is not None:
        xyz = np.load(fov / f"mpciROIs.{metadata['xyz_source']}.npy")[roi] / 1000
        np.testing.assert_allclose(xyz, session["xyz"][unit], atol=1e-6, rtol=0)
    traces = np.load(fov / metadata["signal"], mmap_mode="r")
    trace = np.array(traces[:, roi], dtype=np.float32)
    frames = np.load(fov / "mpci.times.npy").astype(np.float64)
    if len(frames) != len(trace):
        ratio, remainder = divmod(len(frames), len(trace))
        if remainder or ratio < 1:
            raise ValueError("Imaging timestamps do not match the ROI trace.")
        frames = frames[::ratio]
    timeshift = np.load(fov / "mpciStack.timeshift.npy")
    plane = np.load(fov / "mpciROIs.stackPos.npy")[roi, timeshift.ndim]
    offset = float(timeshift[plane])
    aligned_frames = frames + offset
    baseline, span = 0., 1.
    if normalize_task is not None:
        start, stop = normalize_task
        in_task = (aligned_frames >= start) & (aligned_frames <= stop) & np.isfinite(trace)
        if not in_task.any():
            raise ValueError(f"{fov}, ROI {roi}: no finite activity during the task.")
        baseline, p99 = np.percentile(trace[in_task], [0, 99])
        span = p99 - baseline
        if not np.isfinite(span) or span <= 0:
            raise ValueError(f"{fov}, ROI {roi}: degenerate task-period 0–99th percentile range.")
    step = np.median(np.diff(frames))
    first, last = np.ceil(PETH_WINDOW[0] / step), np.floor(PETH_WINDOW[1] / step)
    relative_time = np.r_[PETH_WINDOW[0], np.arange(first, last + 1) * step, PETH_WINDOW[1]]
    relative_time = np.unique(relative_time)

    peths = {}
    for i, target in enumerate(BINARY):
        event_times = events[target]
        if unit is not None:
            _, start, stop = WINDOWS["meso"][target]
            intervals = event_times[:, None] + [start, stop]
            check = interp_window_means(trace[None], frames, np.array([offset]), intervals)[0]
            np.testing.assert_allclose(check, session["X_task"][unit, :, i], atol=1e-5, rtol=1e-5,
                                       err_msg=target)
        query = event_times[:, None] + relative_time
        activity = np.interp(query, aligned_frames, trace, left=np.nan, right=np.nan)
        peths[target] = (activity - baseline) / span if normalize_task is not None else activity
    return relative_time, peths


def summarize(activity, first, second):
    included = first | second
    ranks = rankdata(activity[included])
    n_first = first.sum()
    pairs = n_first * second.sum()
    u_first = ranks[first[included]].sum() - n_first * (n_first + 1) / 2
    return u_first, pairs - u_first, pairs


def trial_offsets(values, rng):
    """Spread trial dots horizontally while preserving exact activity values."""
    offsets = rng.uniform(-0.27, 0.27, len(values))
    _, groups, counts = np.unique(values, return_inverse=True, return_counts=True)
    for group in np.flatnonzero(counts > 1):
        count = counts[group]
        span = min(0.27, 0.023 * (count - 1))
        offsets[groups == group] = np.linspace(-span, span, count)
    return offsets


def wheel_turn(ax, x, y, side, transform):
    """Draw an upper arc, clockwise for left and counterclockwise for right."""
    icon = DrawingArea(10, 7)
    left, right = (1, 1.5), (9, 1.5)
    start, end = (left, right) if side == 0 else (right, left)
    curvature = -0.92 if side == 0 else 0.92
    icon.add_artist(FancyArrowPatch(start, end, connectionstyle=f"arc3,rad={curvature}",
                                    arrowstyle="-|>", mutation_scale=5.3, shrinkA=0, shrinkB=0,
                                    color=WHEEL_TURN_COLORS[side], linewidth=0.95))
    ax.add_artist(AnnotationBbox(icon, (x, y), xycoords=transform,
                                 frameon=False, pad=0, annotation_clip=False))


def stimulus_peth_groups(eligible, signed_contrast, levels, contrast):
    for rank, level in enumerate(levels):
        mask = eligible & (signed_contrast == level)
        if mask.any():
            yield mask, contrast.to_rgba(rank)


def mark_peth_window(ax, target):
    _, start, stop = WINDOWS["meso"][target]
    ax.axvspan(start, stop, color="0.94", linewidth=0)
    ax.axvline(0, color="0.65", linewidth=0.55, linestyle=":")


def style_peth_axis(ax, time):
    ax.set_xlim(time[0], time[-1])
    ax.set_xticks(PETH_TICKS, labels=("-1", "0", "1"))
    ax.tick_params(axis="x", length=2, labelsize=5.5, pad=1)
    ax.tick_params(axis="y", left=False, labelleft=False)
    for name in ("top", "right", "left"):
        ax.spines[name].set_visible(False)


def plot_peth(ax, time, activity, groups, target):
    mark_peth_window(ax, target)
    for mask, color in groups:
        samples = activity[mask]
        if not np.isfinite(samples).all():
            raise ValueError(f"The {target} PETH extends beyond available imaging samples.")
        mean = samples.mean(axis=0)
        if len(samples) > 1:
            sem = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
            ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.2, linewidth=0)
        ax.plot(time, mean, color=color, linewidth=1)
    style_peth_axis(ax, time)


def plot_trial_group(ax, x, values, color, dot_color, symbol, target, rng):
    low, median, high = np.percentile(values, (25, 50, 75))
    ax.vlines(x, low, high, color=color, linewidth=0.75, alpha=0.7, zorder=2)
    ax.scatter(x + trial_offsets(values, rng), values, s=3, color=dot_color,
               alpha=0.65, linewidths=0, zorder=3)
    ax.hlines(median, x - 0.31, x + 0.31, color=color, linewidth=1.15, zorder=4)
    if target == "choice":
        wheel_turn(ax, x, 1.076, x, ax.get_xaxis_transform())
    else:
        ax.text(x, 1.062, symbol, transform=ax.get_xaxis_transform(), ha="center",
                color=color, fontsize=7, weight="bold")
    ax.text(x, 1.012, f"{len(values)}", transform=ax.get_xaxis_transform(), ha="center", fontsize=6)


def style_trial_axis(ax):
    ax.set_xlim(-0.49, 1.49)
    ax.set_xticks([])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.91", linewidth=0.5)
    ax.tick_params(axis="y", left=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_target(fig, axes, peth_axes, session, unit, target, test, letter, levels, contrast, rng,
                peth_time, peth):
    title, symbols, colors = PANELS[target]
    activity = session["X_task"][unit, :, BINARY.index(target)]
    signed_contrast = session["c_R"] - session["c_L"]
    # _strata orders priors 0.8 then 0.2, with L then R within each prior.
    strata = _strata(session, target)
    panel_center = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.text(panel_center, 0.877, title, ha="center", va="center", fontsize=9, weight="bold")
    panel_label(peth_axes[0], letter, x=0, y=1.10)

    total_first = total_second = denominator = 0
    for ax, peth_ax, index in zip(axes, peth_axes, (2, 3, 0, 1)):
        prior = 0.2 if index >= 2 else 0.8
        side = index % 2
        first, second = strata[index]
        u_first, u_second, pairs = summarize(activity, first, second)
        total_first += u_first
        total_second += u_second
        denominator += pairs

        peth_groups = zip((first, second), colors)
        if target == "stim":
            peth_groups = stimulus_peth_groups(first | second, signed_contrast, levels, contrast)
        plot_peth(peth_ax, peth_time, peth, peth_groups, target)

        ax.add_patch(Rectangle((0, 1.115), 1, 0.175, transform=ax.transAxes, clip_on=False,
                               facecolor=BLOCK_COLORS[prior], edgecolor="none"))
        if target == "stim":
            ax.text(0.5, 1.238, f"{prior:.1f}", transform=ax.transAxes, fontsize=6,
                    ha="center", va="center")
            wheel_turn(ax, 0.5, 1.158, side, ax.transAxes)
        else:
            ax.text(0.5, 1.195, f"{prior:.1f}\n{'LR'[side]}", transform=ax.transAxes,
                    fontsize=6, ha="center", va="center", linespacing=1.08)
        for x, (symbol, color, mask, u) in enumerate(zip(symbols, colors, (first, second), (u_first, u_second))):
            dot_color = color
            if target == "stim":
                dot_color = contrast.to_rgba(np.searchsorted(levels, signed_contrast[mask]))
            plot_trial_group(ax, x, activity[mask], color, dot_color, symbol, target, rng)
            formatted_u = f"{u:g}"
            ax.text(0.5, -0.070 - 0.072 * x, rf"$U_{{{symbol}}}={formatted_u}$",
                    transform=ax.transAxes, ha="center", va="top", fontsize=5.8)

        style_trial_axis(ax)

    cc_u = min(total_first, total_second) / denominator
    effect = (total_first - total_second) / denominator
    np.testing.assert_allclose(cc_u, test.statistic, atol=1e-12, rtol=0)
    np.testing.assert_allclose(effect, test.signed_effect, atol=1e-12, rtol=0)
    fig.text(panel_center, 0.056, rf"$\mathrm{{ccU}}={cc_u:.3f},\quad p={test.p:.4f}$",
             ha="center", va="center", fontsize=8)
    fig.text(panel_center, 0.618, f"Time from {EVENT_LABELS[target]} (s)",
             ha="center", va="center", fontsize=6)


def plot_unit(session, unit, tests, peth_time, peths, title=None):
    levels, contrast = ranked_contrast(session)
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 4.75 if title is None else GALLERY_HEIGHT_IN))
    grid = fig.add_gridspec(1, 3, left=0.095, right=0.985, top=0.83, bottom=0.15, wspace=0.20)
    if title:
        fig.text(0.54, 0.947, title, ha="center", va="center", fontsize=8, weight="bold")

    shared_axis = None
    shared_peth = None
    rng = np.random.default_rng(0)
    for i, target in enumerate(BINARY):
        panel = grid[i].subgridspec(2, 4, wspace=0.09, hspace=0.54, height_ratios=(0.50, 1))
        peth_axes, axes = [], []
        for col in range(4):
            peth_axes.append(fig.add_subplot(panel[0, col], sharey=shared_peth))
            axes.append(fig.add_subplot(panel[1, col], sharey=shared_axis))
            shared_peth, shared_axis = shared_peth or peth_axes[-1], shared_axis or axes[-1]
        plot_target(fig, axes, peth_axes, session, unit, target, tests[target],
                    "abc"[i], levels, contrast, rng, peth_time, peths[target])

    label_activity_axes(shared_peth, shared_axis)
    return fig


def label_peth_axis(shared_peth):
    shared_peth.yaxis.set_major_locator(MaxNLocator(nbins=3))
    shared_peth.tick_params(axis="y", left=True, labelleft=True, length=2, labelsize=6)
    shared_peth.set_ylabel("Mean PETH (a.u.)", fontsize=8)


def label_activity_axes(shared_peth, shared_axis):
    label_peth_axis(shared_peth)
    shared_axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    shared_axis.tick_params(axis="y", left=True, labelleft=True, length=2, labelsize=7)
    shared_axis.set_ylabel("Mean deconvolved activity (a.u.)", fontsize=8)


def companion_layout(title, height):
    fig = plt.figure(figsize=(COMPANION_WIDTH_IN, height))
    grid = fig.add_gridspec(2, 3, left=0.16, right=0.98, top=0.83, bottom=0.15,
                           height_ratios=(0.5, 1), hspace=0.54, wspace=0.24)
    fig.text(0.54, 0.947, title, ha="center", va="center", fontsize=8, weight="bold")
    return fig, grid


def label_companion_panel(ax, target, letter):
    ax.set_title(PANELS[target][0], pad=13, fontsize=9, weight="bold")
    panel_label(ax, letter, x=0, y=1.10)
    ax.set_xlabel(f"Time from {EVENT_LABELS[target]} (s)", fontsize=6, labelpad=2)


def plot_unstratified_unit(session, unit, tests, peth_time, peths, title, *, height):
    levels, contrast = ranked_contrast(session)
    fig, grid = companion_layout(title, height)
    peth_axes, trial_axes = grid.subplots(sharey="row")
    signed_contrast = session["c_R"] - session["c_L"]
    rng = np.random.default_rng(0)

    for i, (target, peth_ax, trial_ax) in enumerate(zip(BINARY, peth_axes, trial_axes)):
        _, symbols, colors = PANELS[target]
        masks = pooled_masks(session, target)
        groups = zip(masks, colors)
        if target == "stim":
            groups = stimulus_peth_groups(masks[0] | masks[1], signed_contrast, levels, contrast)
        plot_peth(peth_ax, peth_time, peths[target], groups, target)
        label_companion_panel(peth_ax, target, "abc"[i])

        activity = session["X_task"][unit, :, i]
        result = tests[target].loc[unit]
        for x, (mask, symbol, color) in enumerate(zip(masks, symbols, colors)):
            dot_color = color
            if target == "stim":
                dot_color = contrast.to_rgba(np.searchsorted(levels, signed_contrast[mask]))
            plot_trial_group(trial_ax, x, activity[mask], color, dot_color, symbol, target, rng)
        style_trial_axis(trial_ax)
        trial_ax.text(0.5, -0.12, f"$U={result.statistic:.3f}$\n$p={result.p:.4f}$",
                      transform=trial_ax.transAxes, ha="center", va="top", fontsize=8, linespacing=1.45)

    label_activity_axes(peth_axes[0], trial_axes[0])
    return fig


def shared_strata(pairs):
    """Use the same contributing strata for both classes of each comparison."""
    return [(first, second) for first, second in pairs if first.any() and second.any()]


def balanced_peth_groups(session, target, levels, contrast):
    strata = _strata(session, target)
    colors = PANELS[target][2]
    if target != "stim":
        return list(zip(zip(*shared_strata(strata)), colors))

    signed = session["c_R"] - session["c_L"]
    groups = {}
    for magnitude in levels[levels > 0]:
        matched = shared_strata((a & (signed == -magnitude), b & (signed == magnitude)) for a, b in strata)
        for sign, masks in zip((-1, 1), zip(*matched)):
            groups[sign * magnitude] = masks
    return [(groups[level], contrast.to_rgba(rank)) for rank, level in enumerate(levels) if level in groups]


def balanced_peth(activity, masks, rng):
    """Average equally across strata and bootstrap trials within fixed strata."""
    strata = [activity[mask] for mask in masks]
    mean = np.mean([samples.mean(axis=0) for samples in strata], axis=0)
    if not any(len(samples) > 1 for samples in strata):
        return mean, None
    draws = np.zeros((PETH_BOOTSTRAP_DRAWS, activity.shape[1]))
    for samples in strata:
        n = len(samples)
        if n == 1:
            draws += samples[0]
        else:
            counts = rng.multinomial(n, np.full(n, 1 / n), size=PETH_BOOTSTRAP_DRAWS)
            draws += (counts @ samples) / n
    return mean, np.percentile(draws / len(strata), (2.5, 97.5), axis=0)


def plot_balanced_peth(ax, session, time, activity, target, levels, contrast, rng):
    mark_peth_window(ax, target)
    for masks, color in balanced_peth_groups(session, target, levels, contrast):
        mean, interval = balanced_peth(activity, masks, rng)
        if interval is not None:
            ax.fill_between(time, *interval, color=color, alpha=0.2, linewidth=0)
        ax.plot(time, mean, color=color, linewidth=1)
    style_peth_axis(ax, time)


def plot_meanstratified_unit(session, peth_time, peths, title, *, height):
    fig, grid = companion_layout(title, height)
    levels, contrast = ranked_contrast(session)
    rng = np.random.default_rng(0)
    first = None
    for i, target in enumerate(BINARY):
        ax = fig.add_subplot(grid[0, i], sharey=first)
        if first is None:
            first = ax
        plot_balanced_peth(ax, session, peth_time, peths[target], target, levels, contrast, rng)
        label_companion_panel(ax, target, "abc"[i])
    label_peth_axis(first)
    row_bounds = Bbox.from_extents(0, grid[0, 0].get_position(fig).y0 * height - 0.23,
                                   COMPANION_WIDTH_IN, height)
    return fig, row_bounds


def save_figure_exports(fig, path, title, *, bbox_inches=None):
    png = path.with_suffix(".png")
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(path, bbox_inches=bbox_inches, metadata={"Title": title})
    fig.savefig(png, dpi=300, bbox_inches=bbox_inches, facecolor="white", metadata={"Title": title})
    return path, png


def save_contrast_legend(session):
    levels, contrast = ranked_contrast(session)
    fig = plt.figure(figsize=(NATURE_SINGLE_COL_IN, 0.65))
    contrast_colorbar(fig, levels, contrast, (0.06, 0.40, 0.88, 0.18))
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    save_figure_exports(fig, EXAMPLES_DIR / "contrast_colorbar.svg", "Ranked stimulus contrast (%)",
                        bbox_inches="tight")
    plt.close(fig)


def save_report_figure(fig, unit):
    captions = [
        "Left versus right stimulus, grouped by stimulus prior and observed choice. PETHs are split by signed "
        "contrast within each stratum. Red and blue indicate left and right stimuli, respectively, with darker "
        "colors indicating higher contrast. Activity below is averaged over the 300\\,ms after stimulus onset.",
        "Choice, grouped by stimulus prior and stimulus side. Pink clockwise arrows denote left choices "
        "and green counterclockwise arrows denote right choices in panels a and b. Dots are colored by choice. "
        "Activity is averaged over the 300\\,ms before first movement.",
        "Rewarded ($+$, purple) versus unrewarded ($-$, orange) feedback, grouped by stimulus prior and "
        "stimulus side. Dots are colored by feedback. Activity is averaged over the 300\\,ms after feedback.",
    ]
    intro = (f"Full-session task tuning for one mesoscope neuron (session {SESSION[:8]}, ROI feature row {unit}). "
             "Each panel shows eligible nonzero-contrast trials from biased blocks. The upper plots show mean "
             "event-aligned activity from $-1.2$ to $+1.5$\,s, sampled at approximately the imaging "
             "frame interval. Colored bands show one standard error of the mean for groups with multiple trials. "
             "Gray shading marks the analysis "
             "window for the trial means shown below. Numbers above the points give "
             "trial counts. Vertical lines span the 25th to 75th percentiles and horizontal ticks mark medians. "
             "Dots are spread horizontally for readability. "
             f"Below each panel are pooled-direction ccU and its $p$-value from {N_DRAWS:,} conditional draws.")
    save_with_caption(fig, REPORT_OUT / "mannwhitney_tuning", captions, "mannwhitney_tuning", intro=intro,
                      bbox_inches=None)
    save_figure_exports(fig, FIGURES_DIR / "mannwhitney_tuning.svg", "Figure S12. Mesoscope neuron tuning")


def valid_tests(tests):
    return np.logical_and.reduce([
        tests[target].status.eq("ok") & tests[target].draws.eq(N_DRAWS) & tests[target].p.notna()
        for target in BINARY
    ])


def selected_units(tests, areas, *, area=None):
    """Minimize the total ccU across four significant, distinct units per target."""
    units = tests[BINARY[0]].index
    eligible = valid_tests(tests)
    if area is not None:
        eligible &= np.isin(areas, GALLERY_AREAS[area])
    costs = []
    for target in BINARY:
        test = tests[target]
        np.testing.assert_array_equal(test.index, units)
        scores = test.statistic.where(eligible & test.p.lt(ALPHA), np.inf).to_numpy()
        costs.append(scores)
    targets = np.repeat(BINARY, EXAMPLES_PER_TARGET)
    try:
        slots, selected = linear_sum_assignment(np.repeat(costs, EXAMPLES_PER_TARGET, axis=0))
    except ValueError as exc:
        raise ValueError("Could not assign four distinct significant neurons to every target.") from exc
    if len(slots) != len(targets):
        raise ValueError("The gallery requires twelve distinct neurons.")
    return dict(zip(units[selected], targets[slots]))


def roi_locations(session_path, session, metadata, regions):
    """Recover the FOV and ROI row using the original feature extraction mask."""
    from extract_meso import _REGION_KEYS

    locations, coords, atlas_ids = [], [], []
    for fov in sorted((session_path / "alf").glob("FOV_*")):
        if fov.name in metadata["skipped_fovs"]:
            continue
        ids_path = next(p for key in _REGION_KEYS
                        if (p := fov / f"mpciROIs.{key}.npy").is_file())
        ids = np.load(ids_path)
        xyz = np.load(fov / f"mpciROIs.{metadata['xyz_source']}.npy")
        neurons = np.load(fov / "mpciROIs.mpciROITypes.npy").astype(bool)
        keep = np.flatnonzero(neurons & isocortex_mask(ids, regions) & np.isfinite(xyz).all(axis=1))
        locations.extend((fov, roi) for roi in keep)
        coords.append(xyz[keep] / 1000)
        atlas_ids.append(ids[keep])
    np.testing.assert_allclose(np.concatenate(coords), session["xyz"], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(np.concatenate(atlas_ids), session["atlas_id"])
    return locations


def main(session_path=SESSION_PATH, *, examples=False, session_id=SESSION, area=None, trials_path=None,
         meanstratified_only=False):
    session, tests, source, metadata = load_example_session(session_id)
    events = aligned_events(session_path, metadata["task_collection"], source.labels["acquisition"], session,
                            trials_path)
    if not examples:
        stim = tests["stim"]
        eligible = stim.loc[valid_tests(tests) & stim.p.lt(ALPHA)]
        if eligible.empty:
            raise ValueError("The report session has no significant stimulus-side example with valid task tests.")
        if UNIT in eligible.index:
            unit, fov, roi = UNIT, session_path / "alf" / FOV, ROI
        else:
            from iblatlas.regions import BrainRegions

            unit = eligible.sort_values(["p", "statistic", "unit"]).index[0]
            fov, roi = roi_locations(session_path, session, metadata, BrainRegions())[unit]
        time, peths = event_activity(fov, roi, unit, metadata, events, session)
        plain_tests = unstratified_tests(session, source, [unit])
        fig = plot_unit(session, unit, {target: tests[target].loc[unit] for target in BINARY}, time, peths)
        height = fig.get_figheight()
        save_report_figure(fig, unit)
        plt.close(fig)
        title = f"Session {SESSION[:8]}, ROI feature row {unit}"
        fig = plot_unstratified_unit(session, unit, plain_tests, time, peths, title, height=height)
        save_figure_exports(fig, FIGURES_DIR / "mannwhitney_tuning_unstratified.svg", title)
        plt.close(fig)
        save_contrast_legend(session)
        return

    from iblatlas.regions import BrainRegions
    from uuid import UUID

    regions = BrainRegions()
    locations = roi_locations(session_path, session, metadata, regions)
    areas = regions.id2acronym(session["atlas_id"], mapping="Beryl")
    picked = selected_units(tests, areas, area=area)
    plain_tests = None if meanstratified_only else unstratified_tests(session, source, list(picked))
    group = area or ("MO" if session_id == SESSION else session_path.parents[1].name)
    output = EXAMPLES_DIR / POOLED_CCU_VERSION / f"{group}_{session_id[:8]}"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=REPORT_OUT) as temp:
        staged = []
        uids = set()
        for unit, target in picked.items():
            fov, roi = locations[unit]
            uid = str(UUID(pd.read_csv(fov / "mpciROIs.uuids.csv").loc[roi, "uuids"]))
            uids.add(uid)
            region = areas[unit]
            time, peths = event_activity(fov, roi, unit, metadata, events, session)
            rows = {name: tests[name].loc[unit] for name in BINARY}
            title = f"{uid} ({region})"
            stem = f"{target}_{region}_{uid}"
            height = GALLERY_HEIGHT_IN
            if not meanstratified_only:
                fig = plot_unit(session, unit, rows, time, peths, title=title)
                height = fig.get_figheight()
                staged.extend(save_figure_exports(fig, Path(temp) / f"{stem}.svg", title))
                plt.close(fig)
                fig = plot_unstratified_unit(session, unit, plain_tests, time, peths, title, height=height)
                staged.extend(save_figure_exports(fig, Path(temp) / f"{stem}_unstratified.svg", title))
                plt.close(fig)
            fig, bounds = plot_meanstratified_unit(session, time, peths, title, height=height)
            staged.extend(save_figure_exports(fig, Path(temp) / f"{stem}_meanstratified.svg", title,
                                               bbox_inches=bounds))
            plt.close(fig)
            result = rows[target]
            print(f"{target}: {uid}  {region}  unit={unit}  ccU={result.statistic:.4f}  p={result.p:.6f}",
                  flush=True)
        filenames = {path.name for path in staged}
        if len(uids) != len(picked):
            raise ValueError("The selected ROI UUIDs are not unique.")
        output.mkdir(exist_ok=True)
        for path in staged:
            destination = output / path.name
            # Create the published file under the gallery's access permissions.
            temporary = destination.with_suffix(f"{destination.suffix}.tmp")
            copyfile(path, temporary)
            temporary.replace(destination)
        suffixes = ("_meanstratified",) if meanstratified_only else ("", "_unstratified", "_meanstratified")
        for target in BINARY:
            for suffix in suffixes:
                for path in output.glob(f"{target}_*_????????-????-????-????-????????????{suffix}.*"):
                    if path.suffix in {".svg", ".png", ".pdf"} and path.name not in filenames:
                        path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-path", type=Path,
                        help="ALF directory's session root on the Subjects share or in a local copy.")
    parser.add_argument("--session-id", default=SESSION,
                        help="Select examples from a different session UUID.")
    parser.add_argument("--trials-path", type=Path,
                        help="Use a specific trials Parquet revision matching the saved features.")
    parser.add_argument("--examples", action="store_true", help="Render four tuned neurons per target.")
    parser.add_argument("--meanstratified-only", action="store_true", help="Render only the balanced PETH companions.")
    parser.add_argument("--area", choices=GALLERY_AREAS,
                        help="Restrict examples to this area and rank by lowest significant ccU.")
    args = parser.parse_args()
    if args.session_id != SESSION and (not args.examples or args.session_path is None):
        parser.error("An alternate session requires --examples and --session-path.")
    if args.area and not args.examples:
        parser.error("--area requires --examples.")
    if args.meanstratified_only and not args.examples:
        parser.error("--meanstratified-only requires --examples.")
    main(args.session_path or SESSION_PATH, examples=args.examples, session_id=args.session_id,
         area=args.area, trials_path=args.trials_path, meanstratified_only=args.meanstratified_only)
