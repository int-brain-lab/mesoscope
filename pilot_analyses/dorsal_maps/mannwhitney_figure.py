"""Show full-session ccU for a stimulus-side-tuned mesoscope neuron."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import ALPHA, REPORT_OUT, _strata
from decode_v2 import BINARY, apply_coverage
from null_targets import N_DRAWS, ROOT, NullCatalog
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption
from randomization_figure import CHOICE_COLORS, contrast_colorbar, ranked_contrast
from sessions import load_session, session_files


SESSION = "c14efa12-5931-490b-b445-3552044a9c54"
UNIT = 7057  # zero-based feature row within the session
BLOCK_COLORS = {0.2: "#ead6ee", 0.8: "#d5e3f0"}


def example():
    catalog = NullCatalog("meso")
    source = catalog.session(SESSION)
    path, = session_files("meso", report=True)[SESSION]
    session = apply_coverage(SESSION, load_session([path]), "meso")
    source.validate(session, source.view())
    tests = ROOT / "significance" / "tuning" / "meso" / "unit" / "stim"
    name = f"{path.stem}_{N_DRAWS}_{source.fingerprint[:12]}_{catalog.fingerprint[:12]}.pqt"
    row = pd.read_parquet(tests / name).set_index("unit").loc[UNIT]
    if row.status != "ok" or row.draws != N_DRAWS or not row.p < ALPHA:
        raise ValueError("The example unit must have a significant full-session stimulus-side test.")
    return session, session["X_task"][UNIT, :, BINARY.index("stim")], row


def summarize(activity, left, right):
    included = left | right
    ranks = rankdata(activity[included])
    n_left, n_right = left.sum(), right.sum()
    pairs = n_left * n_right
    u_left = ranks[left[included]].sum() - n_left * (n_left + 1) / 2
    return u_left, pairs - u_left, pairs


def trial_offsets(values, rng):
    """Spread trial dots horizontally while preserving exact activity values."""
    offsets = rng.uniform(-0.27, 0.27, len(values))
    _, groups, counts = np.unique(values, return_inverse=True, return_counts=True)
    for group in np.flatnonzero(counts > 1):
        count = counts[group]
        span = min(0.27, 0.023 * (count - 1))
        offsets[groups == group] = np.linspace(-span, span, count)
    return offsets


def main():
    session, activity, test = example()
    # The report helper orders strata by prior 0.8 then 0.2, with L then R choice.
    grouped = _strata(session, "stim")
    strata = [(prior, choice, *grouped[i]) for prior, i0 in ((0.2, 2), (0.8, 0))
              for i, choice in ((i0, 1), (i0 + 1, -1))]
    eligible = np.logical_or.reduce([left | right for _, _, left, right in strata])
    levels, contrast = ranked_contrast({key: session[key][eligible] for key in ("c_L", "c_R")})
    signed_contrast = session["c_R"] - session["c_L"]
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(NATURE_DOUBLE_COL_IN, 4.35))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.79, bottom=0.30, wspace=0.23)
    contrast_colorbar(fig, levels, contrast, (0.37, 0.953, 0.36, 0.013))
    low, high = activity[eligible].min(), activity[eligible].max()
    pad = 0.04 * (high - low)
    axes[0].set_ylim(low - pad, high + pad)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    rng = np.random.default_rng(0)

    minima, pair_counts = [], []
    for i, (ax, (prior, choice, left, right)) in enumerate(zip(axes, strata)):
        ax.add_patch(Rectangle((0, 1.14), 1, 0.10, transform=ax.transAxes, clip_on=False,
                               facecolor=BLOCK_COLORS[prior], edgecolor="none"))
        ax.text(0.5, 1.19, f"{prior:.1f}  ·  {'L' if choice == 1 else 'R'} choice",
                transform=ax.transAxes, fontsize=8, ha="center", va="center")
        u_left, u_right, pairs = summarize(activity, left, right)
        minima.append(min(u_left, u_right))
        pair_counts.append(pairs)
        groups = (activity[left], activity[right])
        for x, (side, mask, values, u) in enumerate(zip((1, -1), (left, right), groups, (u_left, u_right))):
            color = CHOICE_COLORS[side]
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            ax.vlines(x, q1, q3, color=color, linewidth=0.8, alpha=0.65, zorder=2)
            dot_colors = contrast.to_rgba(np.searchsorted(levels, signed_contrast[mask]))
            ax.scatter(x + trial_offsets(values, rng), values, s=5, color=dot_colors,
                       alpha=0.65, linewidths=0, zorder=3)
            ax.hlines(median, x - 0.31, x + 0.31, color=color, linewidth=1.25, zorder=4)
            symbol = "L" if side == 1 else "R"
            ax.text(x, 1.065, symbol, transform=ax.get_xaxis_transform(), ha="center",
                    color=color, fontsize=8, weight="bold")
            ax.text(x, 1.014, rf"$n={len(values)}$", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=8)
            formatted_u = f"{u:,.1f}".removesuffix(".0")
            ax.text(x, -0.065, rf"$U_{{{symbol}}}={formatted_u}$",
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        ax.set_xlim(-0.49, 1.49)
        ax.set_xticks([])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.91", linewidth=0.5)
        ax.tick_params(axis="y", left=i == 0, labelleft=i == 0, length=2, labelsize=7)
        if i == 0:
            ax.set_ylabel("Mean deconvolved activity (a.u.)", fontsize=8)
            panel_label(ax, "a", x=-0.50, y=1.15)
        for spine in ax.spines.values():
            spine.set_visible(False)

    cc_u = sum(minima) / sum(pair_counts)
    np.testing.assert_allclose(cc_u, test.statistic, atol=1e-12, rtol=0)
    equation = (r"$\mathrm{ccU}=\dfrac{\sum_s \min(U_{L,s},U_{R,s})}{\sum_s n_{L,s}n_{R,s}}"
                + rf"=\dfrac{{{sum(minima):g}}}{{{sum(pair_counts):g}}}={cc_u:.3f}$")
    fig.text(0.043, 0.144, "b", fontsize=9, weight="bold", va="center")
    fig.text(0.55, 0.144, equation, fontsize=12, ha="center", va="center")
    fig.text(0.55, 0.037, rf"Conditional permutation $p={test.p:.4f}$", fontsize=8, ha="center")

    captions = [
        "All eligible nonzero-contrast responses from the biased blocks of the full session, stratified by stimulus prior and observed "
        "choice. Red and blue denote left- and right-stimulus trials. "
        "Vertical lines span the 25th to 75th percentiles, and horizontal ticks mark the medians. "
        "Each dot is the mean deconvolved activity on one trial in the 300\\,ms after stimulus onset. "
        "Dot shades encode signed contrast rank as in the randomization schematic. "
        "Dots are spread horizontally for readability.",
        f"The ccU statistic and its empirical $p$-value from {N_DRAWS:,} conditional permutations.",
    ]
    save_with_caption(fig, REPORT_OUT / "mannwhitney_tuning", captions, "mannwhitney_tuning",
                      intro=f"Full-session stimulus-side tuning for one mesoscope neuron (session {SESSION[:8]}, "
                            f"ROI feature row {UNIT}).")
    plt.close(fig)


if __name__ == "__main__":
    main()
