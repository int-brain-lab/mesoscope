"""Illustrate the conditions-combined Mann–Whitney U test on one mesoscope ROI."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from common import REPORT_OUT, _strata
from null_significance import MannWhitney, null_summary
from null_targets import N_DRAWS, NullCatalog
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption, style_axes
from randomization_figure import (CHOICE_COLORS, FIRST_TRIAL, LAST_TRIAL, SESSION, contrast_colorbar,
                                  ranked_contrast, task_markers, trial_ticks)
from sessions import LABEL_KEYS, session_files


UNIT = 196  # zero-based feature row, selected to illustrate all four strata


def example():
    source = NullCatalog("meso").session(SESSION)
    ids = source.labels["acquisition"]
    view = source.view(acquisition=ids[(FIRST_TRIAL - 1 <= ids) & (ids < LAST_TRIAL)])
    labels = {key: source.labels[key][view.positions] for key in (*LABEL_KEYS, "segment", "feature_index")}
    filepath, = session_files("meso", report=True)[SESSION]
    rows = labels["feature_index"]
    with np.load(filepath) as features:
        for key in LABEL_KEYS:
            np.testing.assert_array_equal(features[key][rows], labels[key])
        activity = features["X_task"][UNIT, rows, 0]
    test = MannWhitney(activity[:, None], labels, "stim")
    observed = test.score(labels["stim_left"])[0]
    null = test.score(source.read("stim", range(N_DRAWS), view)["stim_left"])
    summary = null_summary(observed, null, tail="lower")
    return labels, activity, observed.item(), null.ravel(), summary["p"].item()


def rank_panel(ax, activity, left, right, prior, choice):
    include = left | right
    ranks = rankdata(activity[include])
    n_left, n_right = left.sum(), right.sum()
    if not n_left or not n_right:
        raise ValueError("Each illustrated stratum needs both stimulus sides.")
    is_left = left[include]
    for row, side, selected in ((1, 1, is_left), (0, -1, ~is_left)):
        values = ranks[selected]
        # Stack tied responses on their common average rank.
        for rank in np.unique(values):
            count = (values == rank).sum()
            offsets = np.linspace(-0.27, 0.27, count) if count > 1 else [0]
            ax.scatter(np.full(count, rank), row + np.asarray(offsets),
                       s=12, color=CHOICE_COLORS[side], linewidths=0)
    u_left = ranks[is_left].sum() - n_left * (n_left + 1) / 2
    pairs = n_left * n_right
    u_right = pairs - u_left
    keep = min(u_left, u_right)
    ax.set_title(rf"$P(\mathrm{{left}})={prior:.1f}$  ·  {choice} choice", loc="left", fontsize=8)
    ax.set(xlim=(0.5, len(ranks) + 0.5), ylim=(-0.38, 1.38))
    ax.set_yticks([0, 1], [f"R ({n_right})", f"L ({n_left})"], fontsize=7)
    style_axes(ax, categorical_x=True, categorical_y=True)
    ax.set_xticks(np.arange(1, len(ranks) + 1))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Activity rank", fontsize=7, labelpad=1)
    ax.text(0.5, -0.57, rf"$U_L={u_left:g}$    $U_R={u_right:g}$    $\mathbf{{\min={keep:g}}}$    Pairs $={pairs}$",
            ha="center", va="top", transform=ax.transAxes, fontsize=7.5)
    return keep, pairs


def main():
    labels, activity, observed, null, p = example()
    trials = np.arange(1, len(activity) + 1)
    levels, contrast = ranked_contrast(labels)
    colors = contrast.to_rgba(np.searchsorted(levels, labels["c_R"] - labels["c_L"]))
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 6.4))
    grid = fig.add_gridspec(3, 2, left=0.14, right=0.97, top=0.90, bottom=0.09,
                           height_ratios=(1.00, 1.45, 0.83), hspace=0.63, wspace=0.38)
    contrast_colorbar(fig, levels, contrast, (0.56, 0.953, 0.37, 0.011))

    top = grid[0, :].subgridspec(2, 1, height_ratios=(1, 1.2), hspace=0.18)
    trial_ax = fig.add_subplot(top[0])
    task_markers(trial_ax, labels, "Observed trials and one neuron's activity", levels, contrast)
    trial_ax.set_ylim(3.5, -0.5)
    panel_label(trial_ax, "a", x=-0.13, y=1.07)
    rate = fig.add_subplot(top[1], sharex=trial_ax)
    rate.vlines(trials, 0, activity, color="0.83", linewidth=0.6)
    rate.scatter(trials, activity, color=colors, s=12, linewidths=0, zorder=3)
    for split in np.flatnonzero(np.diff(labels["segment"])) + 1:
        rate.axvline(split + 0.5, color="0.7", linewidth=0.6, linestyle=":")
    style_axes(rate, max_xticks=None, max_yticks=3)
    rate.set_xticks(trial_ticks(len(trials)))
    rate.set_xlabel("Trial", fontsize=7)
    rate.set_ylabel("Activity (a.u.)", fontsize=7)

    rank_grid = grid[1, :].subgridspec(2, 2, hspace=1.24, wspace=0.34)
    groups = _strata(labels, "stim")
    stats = []
    for row, choice in enumerate(("Left", "Right")):
        for col, prior in enumerate((0.2, 0.8)):
            ax = fig.add_subplot(rank_grid[row, col])
            stats.append(rank_panel(ax, activity, *groups[2 * (1 - col) + row], prior, choice))
            if row == col == 0:
                panel_label(ax, "b", x=-0.29, y=1.41)
                ax.text(0, 1.41, "Rank activity within each stratum", transform=ax.transAxes,
                        fontsize=9, fontweight="bold", va="bottom")

    kept, pairs = np.array(stats).T
    np.testing.assert_allclose(kept.sum() / pairs.sum(), observed)
    formula = fig.add_subplot(grid[2, 0])
    formula.set_axis_off()
    formula.set_title("Combine the four strata", loc="left", fontsize=9, fontweight="bold")
    panel_label(formula, "c", x=-0.29, y=1.05)
    numerator = "+".join(f"{x:g}" for x in kept)
    denominator = "+".join(f"{x:g}" for x in pairs)
    formula.text(0.00, 0.77, r"$U_{\mathrm{combined}}=\dfrac{\sum_s \min(U_{L,s}, U_{R,s})}{\sum_s n_{L,s}n_{R,s}}$",
                 fontsize=10, va="center")
    formula.text(0.00, 0.30, rf"$=\dfrac{{{numerator}}}{{{denominator}}}={observed:.3f}$",
                 fontsize=10, va="center")

    hist = fig.add_subplot(grid[2, 1])
    values, counts = np.unique(null, return_counts=True)
    hist.bar(values, counts, width=0.72 * 0.5 / pairs.sum(),
             color=np.where(values <= observed, "0.48", "0.77"))
    hist.axvline(observed, color="#78151d", lw=1)
    hist.text(observed + 0.016, 0.94, "Observed",
              transform=hist.get_xaxis_transform(), color="#78151d", fontsize=7, va="top")
    hist.text(0.98, 0.97, f"$p={p:.3f}$", transform=hist.transAxes, fontsize=8, ha="right", va="top")
    hist.set(xlim=(-0.015, 0.518), xlabel="Combined $U$", ylabel="Null draws")
    hist.set_title("Compare with the conditional null", loc="left", fontsize=9, fontweight="bold")
    style_axes(hist, max_xticks=4, max_yticks=3)
    panel_label(hist, "d", x=-0.29, y=1.05)

    captions = [
        f"The same {len(trials)} retained trials as in the randomization schematic, with the mean "
        "deconvolved activity of one example neuron in the 300\\,ms after stimulus onset. Colors use the same "
        "signed-contrast scale. Gray dots denote zero-contrast trials, which are omitted from the ranks.",
        "For stimulus side, split by stimulus-prior level and observed choice. Rank pooled left- and right-stimulus "
        "responses from low to high within each stratum. Ties share the average rank. Red and blue denote left "
        "and right stimuli, and parentheses give the trial counts. $U_L$ counts cross-side pairs in which the left "
        "response ranks higher, plus half of the ties. $U_R$ counts the reverse. Their sum is the number of cross-side pairs. "
        "The choice and feedback tests instead stratify by stimulus-prior level and observed stimulus side.",
        "Sum the smaller complementary statistic from each stratum and divide by the total number of cross-side pairs.",
        f"Recompute the combined statistic with {N_DRAWS:,} conditional stimulus-side permutations. The darker bars "
        "include draws at or below the observed statistic. The displayed $p$-value uses these illustrative trials.",
    ]
    save_with_caption(fig, REPORT_OUT / "mannwhitney_tuning", captions, "mannwhitney_tuning",
                      intro="Conditions-combined Mann--Whitney test for stimulus-side tuning in one mesoscope neuron.")
    plt.close(fig)


if __name__ == "__main__":
    main()
