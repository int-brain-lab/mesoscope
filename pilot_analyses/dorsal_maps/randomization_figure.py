"""Illustrate conditional null targets on simulated trials."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from common import REPORT_OUT
from null_targets import BinaryRecipe, rng_for
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption


def example():
    rng = np.random.default_rng(19)
    segment = np.repeat(np.arange(3), 8)
    block = np.array([0.8, 0.2, 0.8])[segment]
    side = (rng.random(len(segment)) < block).astype(int)
    contrast = rng.choice([0, 25, 100], len(segment), p=[0.17, 0.28, 0.55])
    choice = np.where(side ^ (rng.random(len(side)) < 0.36), 1, -1)
    reward = (choice == np.where(side, 1, -1)).astype(int)
    reward[contrast == 0] = rng.integers(2, size=(contrast == 0).sum())
    labels = dict(segment=segment, block=block, stim_left=side, choice=choice, reward=reward,
                  c_L=contrast * side, c_R=contrast * (1 - side))
    recipe = BinaryRecipe("meso", "illustration", labels)
    draws = recipe.batch(range(64))
    moved = {key: np.count_nonzero(value != labels[key], axis=1) for key, value in draws.items()}
    draw = np.argmax(np.minimum.reduce(list(moved.values())))
    updates = {key: value[draw] for key, value in draws.items()}
    return labels, updates


def task_matrix(ax, labels, title, letter, updates=None, focus=()):
    fields = ("block", "stim_left", "choice", "reward")
    shown = labels | (updates or {})
    contrast = labels["c_L"] + labels["c_R"]
    values = np.array([shown["block"] > 0.5, shown["stim_left"], shown["choice"] == 1, shown["reward"]], int)
    colors = ListedColormap(["#ead6ee", "#d5e3f0", "#f2ceac", "#bbdaed",
                             "#f2ceac", "#bbdaed", "#e2e2e2", "#b8d9bd"])
    n = len(contrast)
    ax.imshow(values + 2 * np.arange(4)[:, None], cmap=colors, vmin=-0.5, vmax=7.5, aspect="auto")
    symbols = [None, np.where(values[1], "L", "R"), np.where(values[2], "L", "R"),
               np.where(values[3], "+", "−")]
    for j in range(n):
        for i, key in enumerate(fields[1:], 1):
            label = symbols[i][j]
            if i == 1:
                label = f"{label}{contrast[j]}"
            changed = shown[key][j] != labels[key][j]
            ax.text(j, i, label, fontsize=5, ha="center", va="center", weight="bold" if changed else "normal")
            if changed:
                ax.add_patch(Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, fill=False,
                                       edgecolor="0.15", lw=1.1 if key in focus else 0.5))
    for index in np.unique(labels["segment"]):
        j = np.flatnonzero(labels["segment"] == index)
        ax.text(j.mean(), 0, f'{labels["block"][j[0]]:.1f}', ha="center", va="center", fontsize=6)
        if j[0]:
            ax.axvline(j[0] - 0.5, lw=0.8, color="white")
    ax.set_yticks(range(4), ["Prior P(left)", "Stimulus / %", "Choice", "Feedback"], fontsize=6)
    ax.set_xticks([0, 7, 15, 23], ["1", "8", "16", "24"], fontsize=6)
    ax.tick_params(length=0, pad=3)
    ax.set_title(title, loc="left", fontsize=8, pad=4)
    panel_label(ax, letter, x=-0.145, y=1.1)
    for spine in ax.spines.values():
        spine.set_visible(False)


def wheel_example(n):
    rng = np.random.default_rng(25)
    profile = np.array([0.04, 0.32, 0.64, 0.52, 0.29, 0.15])
    sessions = [np.maximum(0, profile * rng.uniform(0.65, 1.35, (26, 1))
                           + rng.normal(0, 0.055, (26, 6))) for _ in range(3)]
    order = rng_for("meso", "illustration", "wheel_order", 0).permutation(2)
    donors = np.concatenate([sessions[i + 1] for i in order])
    for i in range(64):
        start = rng_for("meso", "illustration", "wheel_start", i).integers(len(donors) - n + 1)
        if 0 < 26 - start < n:
            return sessions[0][:n], donors[start:start + n], 26 - start
    raise RuntimeError("The wheel illustration requires a donor boundary.")


def main():
    labels, shuffled = example()
    n = len(labels["choice"])
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 7.2))
    grid = fig.add_gridspec(6, 2, left=0.17, right=0.98, top=0.955, bottom=0.07,
                           hspace=0.75, wspace=0.24)
    tasks = [
        ("Observed trials", None, ()),
        ("Stimulus-side null", {"stim_left": shuffled["stim_left"]}, ("stim_left",)),
        ("Choice null", {k: shuffled[k] for k in ("choice", "reward")}, ("choice",)),
        ("Feedback null", {k: shuffled[k] for k in ("choice", "reward")}, ("reward",)),
    ]
    for i, (title, updates, focus) in enumerate(tasks):
        task_matrix(fig.add_subplot(grid[i, :]), labels, title, "abcd"[i], updates, focus)
    actual, chunk, seam = wheel_example(n)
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
            ax.set_xticks([0, 7, 15, 23], ["1", "8", "16", "24"], fontsize=6)
            ax.set_yticks([0, 5], ["Bin 1", "Bin 6"] if col == 0 else [], fontsize=6)
            ax.tick_params(length=0)
            if col:
                ax.axvline(seam - 0.5, color="white", linewidth=1, linestyle="--")
            else:
                panel_label(ax, letter, x=-0.28, y=1.1)
            if row == 5:
                ax.set_xlabel("Trial", fontsize=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
    caps = [
        "Illustrative data. L and R indicate left and right, stimulus numbers give contrast in percent, "
        "and + and $-$ indicate reward and error.",
        "Shuffle stimulus side within each contiguous block, choice and zero-contrast status. "
        "Each trial keeps its contrast magnitude.",
        "Pair successive trials within each block, empirical stimulus side and zero-contrast group. "
        "This draw swaps choice and feedback together for selected pairs.",
        "The same joint swap supplies the feedback null. Outlines indicate changed entries, with heavier outlines "
        "on the target row in each panel.",
        "Replace all six wheel bins per trial with a contiguous chunk from concatenated same-modality donor sessions. "
        "The task labels remain as in a. Lighter colors show higher speeds. The dashed line marks a donor boundary.",
        "Subtract each bin's across-trial mean from the observed and donor matrices separately. "
        "Red and blue indicate positive and negative deviations. Both wheel targets use the same donor chunk.",
    ]
    save_with_caption(fig, REPORT_OUT / "randomization", caps, "null_randomization",
                      intro="Target-specific null draws illustrated with 24 simulated trials in three contiguous blocks.")
    plt.close(fig)


if __name__ == "__main__":
    main()
