"""Illustrate conditional null targets on an example mesoscope session."""
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

from common import REPORT_OUT
from null_targets import BinaryRecipe, NullCatalog
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption


SESSION = "1552bad3-36a9-481e-be69-ffd2b6be0a87"
FIRST_TRIAL, LAST_TRIAL = 482, 517  # one-based acquisition trial numbers
STIM_DRAW, JOINT_DRAW, WHEEL_DRAW = 0, 46, 35
CHOICE_COLORS = {1: "#78151d", -1: "#174579"}
CONTRAST_CMAP = LinearSegmentedColormap.from_list("signed_contrast", [
    (0, "#78151d"), (0.375, "#c75c51"), (0.5, "#9b9b9b"), (0.625, "#578fb9"), (1, "#174579"),
])


def example():
    source = NullCatalog("meso").session(SESSION)
    ids = source.labels["acquisition"]
    view = source.view(acquisition=ids[(FIRST_TRIAL - 1 <= ids) & (ids < LAST_TRIAL)])
    labels = {key: source.labels[key][view.positions]
              for key in ("segment", "block", "stim_left", "choice", "reward", "c_L", "c_R", "wheel_y")}
    nonzero = labels["c_L"] + labels["c_R"] > 0
    combinations = set(zip(labels["stim_left"][nonzero], labels["choice"][nonzero]))
    if len(combinations) != 4 or np.unique(labels["segment"]).size < 2:
        raise ValueError("The example needs a block transition and all stimulus–choice combinations at nonzero contrast.")
    stimulus = {key: values[0] for key, values in source.read("stim", [STIM_DRAW], view).items()}
    joint = {key: values[0] for key, values in source.read("choice", [JOINT_DRAW], view).items()}
    pairs = BinaryRecipe(source.catalog.modality, SESSION, labels).swapped_pairs(JOINT_DRAW)
    chunk = source.read("wheel", [WHEEL_DRAW], view)["wheel_y"][0]
    _, _, donors = next(source.wheel_provenance([WHEEL_DRAW], view))
    seams = np.cumsum([len(trials) for _, trials in donors])[:-1]
    return labels, stimulus, joint, pairs, chunk, seams


def trial_ticks(n):
    return np.r_[1, np.arange(10, n - 3, 10), n]


def task_markers(ax, labels, title, contrast_levels, contrast, updates=None, pairs=()):
    shown = labels | (updates or {})
    trials = np.arange(1, len(labels["choice"]) + 1)
    split = np.flatnonzero(np.diff(labels["segment"])) + 1
    edges = np.r_[0.5, split + 0.5, len(trials) + 0.5]
    for left, right, start in zip(edges[:-1], edges[1:], np.r_[0, split]):
        prior = labels["block"][start]
        ax.add_patch(Rectangle((left, -0.32), right - left, 0.64,
                               facecolor="#d5e3f0" if prior > 0.5 else "#ead6ee", edgecolor="white", lw=0.5))
        ax.text((left + right) / 2, 0, f"{prior:.1f}", ha="center", va="center", fontsize=6)
    for edge in edges[1:-1]:
        ax.vlines(edge, 0.5, 3.35, color="0.7", linewidth=0.55, linestyle=":")
    ranks = np.searchsorted(contrast_levels, shown["c_R"] - shown["c_L"])
    ax.scatter(trials, np.full(len(trials), 1), c=contrast.to_rgba(ranks),
               s=11, linewidths=0, zorder=3)
    for row, key, markers in (
        (2, "choice", ((1, "$L$", CHOICE_COLORS[1]), (-1, "$R$", CHOICE_COLORS[-1]))),
        (3, "reward", ((1, "$+$", "#1c6949"), (0, "$-$", "#944823"))),
    ):
        for value, marker, color in markers:
            x = trials[shown[key] == value]
            ax.scatter(x, np.full(len(x), row), marker=marker, s=13, color=color, linewidths=0, zorder=3)
    nonzero = labels["c_L"] + labels["c_R"] > 0
    changed = (shown["stim_left"] != labels["stim_left"]) & nonzero
    x = trials[changed]
    ax.scatter(x, np.ones(len(x)), s=40, facecolors="none", edgecolors="black", linewidths=0.9, zorder=4)
    for row, key in ((2, "choice"), (3, "reward")):
        x = trials[shown[key] != labels[key]]
        ax.scatter(x, np.full(len(x), row), s=35, facecolors="none", edgecolors="0.25",
                   linewidths=0.7, zorder=4)
    for left, right in pairs:
        curvature = 0.08 if right - left == 1 else 0.23
        ax.add_patch(FancyArrowPatch((trials[left], 3.43), (trials[right], 3.43),
                                    arrowstyle="<->", connectionstyle=f"arc3,rad={curvature}",
                                    mutation_scale=4, shrinkA=0, shrinkB=0, lw=0.65, color="0.2"))
    ax.set_xlim(edges[0] - 0.2, edges[-1] + 0.2)
    ax.set_ylim(4.4, -0.5)
    ax.set_yticks(range(4), ["Prior P(left)", "Stimulus", "Choice", "Feedback"], fontsize=6)
    ax.set_xticks(trial_ticks(len(trials)))
    ax.tick_params(axis="x", labelbottom=updates is not None, labelsize=6)
    if updates is not None:
        ax.set_xlabel("Trial", fontsize=7)
    ax.tick_params(length=0, pad=3)
    ax.set_title(title, loc="left", fontsize=8, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)


def panel_heading(ax, letter, title):
    ax.text(0, 1.34, title, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    panel_label(ax, letter, x=-0.33, y=1.34)


def ranked_contrast(labels):
    observed = labels["c_L"] + labels["c_R"]
    magnitudes = np.unique(observed[observed > 0])
    levels = np.r_[-magnitudes[::-1], 0, magnitudes]
    colors = ListedColormap(CONTRAST_CMAP(np.linspace(0, 1, len(levels))))
    return levels, ScalarMappable(norm=BoundaryNorm(np.arange(len(levels) + 1) - 0.5, len(levels)), cmap=colors)


def contrast_colorbar(fig, levels, contrast, bounds):
    legend = fig.add_axes(bounds)
    bar = fig.colorbar(contrast, cax=legend, orientation="horizontal", ticks=np.arange(len(levels)))
    bar.set_ticklabels([f"{100 * abs(v):g}{'L' if v < 0 else 'R'}" if v else "0" for v in levels])
    bar.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    bar.outline.set_visible(False)
    bar.ax.set_title("Ranked stimulus contrast (%)", fontsize=7, pad=3)


def main():
    labels, stimulus, joint, pairs, chunk, seams = example()
    n = len(labels["choice"])
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 5.9))
    grid = fig.add_gridspec(2, 2, left=0.14, right=0.98, top=0.86, bottom=0.075,
                           hspace=0.43, wspace=0.37)
    levels, contrast = ranked_contrast(labels)
    contrast_colorbar(fig, levels, contrast, (0.38, 0.951, 0.36, 0.010))
    for col, title, letter, subtitle, updates, swaps in (
        (0, "Stimulus side", "a", "conditional permutations", stimulus, ()),
        (1, "Choice and feedback", "b", "conditional pairwise swaps", joint, pairs),
    ):
        panel = grid[0, col].subgridspec(2, 1, hspace=0.42)
        observed = fig.add_subplot(panel[0])
        panel_heading(observed, letter, title)
        task_markers(observed, labels, "Observed trials", levels, contrast)
        task_markers(fig.add_subplot(panel[1]), labels, subtitle, levels, contrast, updates, swaps)
    actual = labels["wheel_y"]
    raw_scale = dict(vmin=0, vmax=max(actual.max(), chunk.max()), cmap="viridis")
    residual = [x - x.mean(axis=0, keepdims=True) for x in (actual, chunk)]
    limit = max(np.abs(x).max() for x in residual)
    residual_scale = dict(norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), cmap="RdBu_r")
    for col, pair, style, name, letter in (
        (0, (actual, chunk), raw_scale, "Raw wheel speed", "c"),
        (1, residual, residual_scale, "Trial-specific wheel speed", "d"),
    ):
        panel = grid[1, col].subgridspec(2, 1, hspace=0.40)
        for row, image in enumerate(pair):
            ax = fig.add_subplot(panel[row])
            ax.imshow(image.T, aspect="auto", interpolation="nearest", **style)
            title = "Imposter session" if row else "Observed trials"
            ax.set_title(title, loc="left", fontsize=8, pad=4)
            ticks = trial_ticks(n)
            ax.set_xticks(ticks - 1, ticks, fontsize=6)
            ax.set_yticks([0, 5], ["Bin 1", "Bin 6"], fontsize=6)
            ax.tick_params(length=0)
            if row:
                for seam in seams:
                    ax.axvline(seam - 0.5, color="white", linewidth=1, linestyle="--")
                ax.set_xlabel("Trial", fontsize=7)
            else:
                ax.tick_params(labelbottom=False)
                panel_heading(ax, letter, name)
            for spine in ax.spines.values():
                spine.set_visible(False)
    caps = [
        f"The {n} retained trials in acquisition range {FIRST_TRIAL}--{LAST_TRIAL} "
        f"of mesoscope session {SESSION[:8]} span a block transition and include all four "
        "stimulus-side and choice combinations. Trial numbers index the retained trials. "
        "Dot colors are spaced by signed contrast rank, with gray at zero contrast. L and R indicate the choice, "
        "and + and $-$ indicate reward and error. The draw shuffles stimulus side within each contiguous block, "
        "choice and zero-contrast group. Black circles mark side changes at nonzero contrast.",
        "The same observed trials and a joint choice and feedback null draw. Pairs consist of successive trials "
        "within each block, empirical stimulus side and zero-contrast group. Double-headed arrows mark the pairs "
        "selected to swap. Circles mark changed choice and feedback labels.",
        "An imposter session replaces all six wheel bins per trial with a contiguous chunk from concatenated "
        "same-modality donor sessions. "
        "Lighter colors show higher speeds. The dashed line marks a donor boundary.",
        "Subtract each bin's across-trial mean from the observed and imposter matrices separately. "
        "Red and blue indicate positive and negative deviations. Both wheel targets use the same imposter session.",
    ]
    save_with_caption(fig, REPORT_OUT / "randomization", caps, "null_randomization",
                      intro="Target-specific null draws illustrated on a segment of a mesoscope recording.")
    plt.close(fig)


if __name__ == "__main__":
    main()
