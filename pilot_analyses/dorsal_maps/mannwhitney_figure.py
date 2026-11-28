"""Illustrate the ccU statistic with four synthetic stimulus-side strata."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import rankdata

from common import REPORT_OUT
from plotstyle import NATURE_DOUBLE_COL_IN, save_with_caption
from randomization_figure import CHOICE_COLORS


# Prior, observed choice, stimulus sides, and matching activity (arbitrary units).
STRATA = (
    (0.2, 1, "LRLRRL", (1, 2, 4, 6, 7, 9)),
    (0.2, -1, "RRLRL", (2, 3, 5, 8, 10)),
    (0.8, 1, "LLRLR", (1, 3, 5, 6, 8)),
    (0.8, -1, "RLRL", (2, 4, 7, 9)),
)
SIDE_COLORS = {"L": CHOICE_COLORS[1], "R": CHOICE_COLORS[-1]}
BLOCK_COLORS = {0.2: "#ead6ee", 0.8: "#d5e3f0"}


def summarize(sides, activity):
    left = np.asarray(list(sides)) == "L"
    ranks = rankdata(activity)
    n_left, n_right = left.sum(), (~left).sum()
    rank_sum = ranks[left].sum()
    u_left = rank_sum - n_left * (n_left + 1) / 2
    pairs = n_left * n_right
    return ranks, u_left, pairs - u_left, pairs


def main():
    fig, ax = plt.subplots(figsize=(NATURE_DOUBLE_COL_IN, 4.05))
    fig.subplots_adjust(left=0.025, right=0.975, top=0.975, bottom=0.04)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    ax.text(0, 0.965, "a", weight="bold", fontsize=9, va="center")
    ax.text(0.035, 0.965, "Rank pooled responses within each stratum", weight="bold", fontsize=9, va="center")
    for side, x, label in (("L", 0.745, "Left stimulus"), ("R", 0.873, "Right stimulus")):
        ax.scatter(x, 0.964, s=21, color=SIDE_COLORS[side], marker="s")
        ax.text(x + 0.015, 0.965, label, fontsize=7, va="center")

    ax.text(0.015, 0.878, "Prior and choice", fontsize=8, weight="bold")
    ax.text(0.236, 0.878, "Neural activity (a.u.)", fontsize=8, weight="bold")
    columns = (0.643, 0.731, 0.825, 0.943)
    for x, label in zip(columns, (r"$U_L$", r"$U_R$", r"$\min(U_L,U_R)$", r"$n_L n_R$")):
        ax.text(x, 0.878, label, ha="center", fontsize=8.5)
    ax.hlines(0.857, 0, 1, color="0.78", linewidth=0.55)

    minima, pair_counts = [], []
    for row, (prior, choice, sides, activity) in enumerate(STRATA):
        y = 0.762 - 0.117 * row
        ranks, u_left, u_right, pairs = summarize(sides, activity)
        minimum = min(u_left, u_right)
        minima.append(minimum)
        pair_counts.append(pairs)
        ax.add_patch(Rectangle((0, y - 0.040), 0.195, 0.078, color=BLOCK_COLORS[prior], linewidth=0))
        ax.text(0.015, y, f"{prior:.1f}   ·   {'L' if choice == 1 else 'R'} choice", va="center", fontsize=8)
        for col, (rank, side, value) in enumerate(zip(ranks, sides, activity)):
            x = 0.265 + 0.055 * col
            ax.text(x, y + 0.042, f"{rank:g}", ha="center", va="bottom", fontsize=7, color="0.25")
            ax.add_patch(Rectangle((x - 0.025, y - 0.035), 0.050, 0.070, color=SIDE_COLORS[side], linewidth=0))
            ax.text(x, y, f"{value} {side}", color="white", ha="center", va="center", fontsize=7.5)
        for j, (x, value) in enumerate(zip(columns, (u_left, u_right, minimum, pairs))):
            ax.text(x, y, f"{value:g}", ha="center", va="center", fontsize=9,
                    weight="bold" if j == 2 else "normal")

    ax.hlines(0.337, 0, 1, color="0.78", linewidth=0.55)
    ax.text(0, 0.282, "b", weight="bold", fontsize=9)
    ax.text(0.035, 0.282, "Work through the first stratum", weight="bold", fontsize=9)
    ax.text(0.035, 0.208, r"$U_L=(1+3+6)-3(3+1)/2=4$", fontsize=9)
    ax.text(0.035, 0.137, r"$U_R=3\times3-U_L=5$", fontsize=9)
    ax.text(0.035, 0.060, r"Carry forward $\min(4,5)=4$ of 9 pairs.", fontsize=8)

    ax.text(0.522, 0.282, "c", weight="bold", fontsize=9)
    ax.text(0.557, 0.282, "Combine the strata", weight="bold", fontsize=9)
    ax.text(0.557, 0.170, r"$\mathrm{ccU}=\dfrac{\sum_s\min(U_{L,s},U_{R,s})}{\sum_s n_{L,s}n_{R,s}}$",
            fontsize=10, va="center")
    numerator = "+".join(f"{v:g}" for v in minima)
    denominator = "+".join(f"{v:g}" for v in pair_counts)
    cc_u = sum(minima) / sum(pair_counts)
    ax.text(0.557, 0.061, rf"$=\dfrac{{{numerator}}}{{{denominator}}}={cc_u:.2f}$", fontsize=10, va="center")

    captions = [
        "Synthetic nonzero-contrast trials. Each row holds the stimulus prior and observed choice fixed. "
        "The numbers in the cells are activity values, and the numbers above them are their pooled ranks. "
        "L and R inside the cells indicate stimulus side. In the analysis, tied values receive average ranks.",
        "Sum the left-stimulus ranks and subtract the sum of ranks they would have if all left responses ranked below "
        "all right responses. This gives $U_L$. The complementary $U_R$ is the cross-side pair count minus $U_L$.",
        "The conditions-combined statistic (ccU) sums the smaller complementary $U$ from each stratum and divides "
        "by the total number of cross-side pairs.",
    ]
    save_with_caption(fig, REPORT_OUT / "mannwhitney_tuning", captions, "mannwhitney_tuning",
                      intro="From ranked responses to the conditions-combined Mann--Whitney statistic (ccU).")
    plt.close(fig)


if __name__ == "__main__":
    main()
