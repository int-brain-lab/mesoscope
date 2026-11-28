"""Illustrate conditional null targets on an example mesoscope session."""
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from common import REPORT_OUT
from null_targets import NullCatalog
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption


SESSION = "1552bad3-36a9-481e-be69-ffd2b6be0a87"
FIRST_TRIAL, LAST_TRIAL = 466, 532  # one-based acquisition trial numbers
TASK_DRAW, WHEEL_DRAW = 0, 26
CONTRAST_CMAP = LinearSegmentedColormap.from_list("signed_contrast", [
    (0, "#78151d"), (0.375, "#c75c51"), (0.5, "#9b9b9b"), (0.625, "#578fb9"), (1, "#174579"),
])


def example():
    source = NullCatalog("meso").session(SESSION)
    ids = source.labels["acquisition"]
    view = source.view(acquisition=ids[(FIRST_TRIAL - 1 <= ids) & (ids < LAST_TRIAL)])
    labels = {key: source.labels[key][view.positions]
              for key in ("acquisition", "segment", "block", "stim_left", "choice", "reward", "c_L", "c_R", "wheel_y")}
    nonzero = labels["c_L"] + labels["c_R"] > 0
    combinations = set(zip(labels["stim_left"][nonzero], labels["choice"][nonzero]))
    if len(combinations) != 4 or np.unique(labels["segment"]).size < 2:
        raise ValueError("The example needs a block transition and all stimulus–choice combinations at nonzero contrast.")
    stimulus = {key: x[0] for key, x in source.read("stim", [TASK_DRAW], view).items()}
    joint = {key: x[0] for key, x in source.read("choice", [TASK_DRAW], view).items()}
    chunk = source.read("wheel", [WHEEL_DRAW], view)["wheel_y"][0]
    _, _, donors = next(source.wheel_provenance([WHEEL_DRAW], view))
    seams = np.cumsum([len(trials) for _, trials in donors])[:-1]
    return labels, stimulus, joint, chunk, seams


def task_markers(ax, labels, title, letter, contrast_levels, contrast, updates=None, focus=()):
    shown = labels | (updates or {})
    trials = labels["acquisition"] + 1
    split = np.flatnonzero(np.diff(labels["segment"])) + 1
    edges = np.r_[FIRST_TRIAL - 0.5, (trials[split - 1] + trials[split]) / 2, LAST_TRIAL + 0.5]
    for left, right, start in zip(edges[:-1], edges[1:], np.r_[0, split]):
        prior = labels["block"][start]
        ax.add_patch(Rectangle((left, -0.32), right - left, 0.64,
                               facecolor="#d5e3f0" if prior > 0.5 else "#ead6ee", edgecolor="white", lw=0.5))
        ax.text((left + right) / 2, 0, f"{prior:.1f}", ha="center", va="center", fontsize=6)
    for edge in edges[1:-1]:
        ax.vlines(edge, 0.5, 3.35, color="0.7", linewidth=0.55, linestyle=":")
    ranks = np.searchsorted(contrast_levels, shown["c_L"] - shown["c_R"])
    ax.scatter(trials, np.full(len(trials), 1), c=contrast.to_rgba(ranks),
               s=11, linewidths=0, zorder=3)
    for row, key, markers in (
        (2, "choice", ((1, "$L$", "#174579"), (-1, "$R$", "#78151d"))),
        (3, "reward", ((1, "$+$", "#1c6949"), (0, "$-$", "#944823"))),
    ):
        for value, marker, color in markers:
            x = trials[shown[key] == value]
            ax.scatter(x, np.full(len(x), row), marker=marker, s=13, color=color, linewidths=0, zorder=3)
    for row, key in enumerate(("stim_left", "choice", "reward"), 1):
        x = trials[shown[key] != labels[key]]
        ax.scatter(x, np.full(len(x), row), s=35, facecolors="none", edgecolors="0.25",
                   linewidths=0.8 if key in focus else 0.4, zorder=4)
    ax.set_xlim(edges[0] - 0.2, edges[-1] + 0.2)
    ax.set_ylim(3.5, -0.5)
    ax.set_yticks(range(4), ["Prior P(left)", "Stimulus", "Choice", "Feedback"], fontsize=6)
    ax.set_xticks(np.arange(470, LAST_TRIAL + 1, 10))
    ax.tick_params(axis="x", labelbottom=letter == "d", labelsize=6)
    if letter == "d":
        ax.set_xlabel("Acquisition trial", fontsize=7)
    ax.tick_params(length=0, pad=3)
    ax.set_title(title, loc="left", fontsize=8, pad=4)
    panel_label(ax, letter, x=-0.145, y=1.1)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    labels, stimulus, joint, chunk, seams = example()
    n = len(labels["choice"])
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 7.2))
    grid = fig.add_gridspec(6, 2, left=0.17, right=0.98, top=0.926, bottom=0.07,
                           hspace=0.75, wspace=0.24)
    observed_contrast = labels["c_L"] + labels["c_R"]
    magnitudes = np.unique(observed_contrast[observed_contrast > 0])
    levels = np.r_[-magnitudes[::-1], 0, magnitudes]
    colors = ListedColormap(CONTRAST_CMAP(np.linspace(0, 1, len(levels))))
    contrast = ScalarMappable(norm=BoundaryNorm(np.arange(len(levels) + 1) - 0.5, len(levels)), cmap=colors)
    legend = fig.add_axes((0.55, 0.958, 0.41, 0.012))
    bar = fig.colorbar(contrast, cax=legend, orientation="horizontal", ticks=np.arange(len(levels)))
    bar.set_ticklabels([f"{100 * abs(v):g}{'R' if v < 0 else 'L'}" if v else "0" for v in levels])
    bar.ax.tick_params(labelsize=6, length=2, pad=1)
    bar.outline.set_visible(False)
    bar.ax.set_title("Ranked stimulus contrast (%)", fontsize=7, pad=3)
    tasks = [
        ("Observed trials", None, ()),
        ("Stimulus-side null", stimulus, ("stim_left",)),
        ("Choice null", joint, ("choice",)),
        ("Feedback null", joint, ("reward",)),
    ]
    for i, (title, updates, focus) in enumerate(tasks):
        task_markers(fig.add_subplot(grid[i, :]), labels, title, "abcd"[i], levels, contrast, updates, focus)
    actual = labels["wheel_y"]
    raw_scale = dict(vmin=0, vmax=max(actual.max(), chunk.max()), cmap="viridis")
    residual = [x - x.mean(axis=0, keepdims=True) for x in (actual, chunk)]
    limit = max(np.abs(x).max() for x in residual)
    residual_scale = dict(norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), cmap="RdBu_r")
    for row, pair, style, name, letter in (
        (4, (actual, chunk), raw_scale, "Raw wheel speed", "e"),
        (5, residual, residual_scale, "Trial-specific wheel speed", "f"),
    ):
        for col, image in enumerate(pair):
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(image.T, aspect="auto", interpolation="nearest", **style)
            title = "Donor chunk" if col else f"{name}, observed"
            ax.set_title(title, loc="left", fontsize=8, pad=4)
            ticks = np.r_[0, np.arange(19, n, 20)]
            ax.set_xticks(ticks, ticks + 1, fontsize=6)
            ax.set_yticks([0, 5], ["Bin 1", "Bin 6"] if col == 0 else [], fontsize=6)
            ax.tick_params(length=0)
            if col:
                for seam in seams:
                    ax.axvline(seam - 0.5, color="white", linewidth=1, linestyle="--")
            else:
                panel_label(ax, letter, x=-0.28, y=1.1)
            if row == 5:
                ax.set_xlabel("Retained trial in example", fontsize=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
    caps = [
        f"The {n} retained trials in acquisition range {FIRST_TRIAL}--{LAST_TRIAL} "
        f"of mesoscope session {SESSION[:8]} span a block transition and include all four "
        "stimulus-side and choice combinations. Blank positions are excluded trials. "
        "Dot colors are spaced by signed contrast rank, with gray at zero contrast. L and R indicate the choice, "
        "and + and $-$ indicate reward and error.",
        "Shuffle stimulus side within each contiguous block, choice and zero-contrast status. "
        "Each trial keeps its contrast magnitude.",
        "Pair successive trials within each block, empirical stimulus side and zero-contrast group. "
        "This draw swaps choice and feedback together for selected pairs.",
        "The same joint swap supplies the feedback null. Circles indicate changed entries, with heavier outlines "
        "on the target row in each panel.",
        "Replace all six wheel bins per trial with a contiguous chunk from concatenated same-modality donor sessions. "
        "The task labels remain as in a. Lighter colors show higher speeds. The dashed line marks a donor boundary.",
        "Subtract each bin's across-trial mean from the observed and donor matrices separately. "
        "Red and blue indicate positive and negative deviations. Both wheel targets use the same donor chunk.",
    ]
    save_with_caption(fig, REPORT_OUT / "randomization", caps, "null_randomization",
                      intro="Target-specific null draws illustrated on a segment of a mesoscope recording.")
    plt.close(fig)


if __name__ == "__main__":
    main()
