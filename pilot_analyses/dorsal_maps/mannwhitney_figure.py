"""Show full-session ccU for a stimulus-side-tuned BWM unit."""
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import ALPHA, REPORT_OUT, _strata
from decode_v2 import BINARY
from null_targets import N_DRAWS, ROOT, NullCatalog
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption
from randomization_figure import CHOICE_COLORS
from sessions import load_session, session_files


SESSION = "1ec23a70-b94b-4e9c-a0df-8c2151da3761"
PROBE = "91fb4ed3-ee27-4d7e-ba5d-f61202ed9884"
UNIT = 12  # zero-based feature row on PROBE
BLOCK_COLORS = {0.2: "#ead6ee", 0.8: "#d5e3f0"}


def example():
    catalog = NullCatalog("bwm")
    source = catalog.session(SESSION)
    path, = (p for p in session_files("bwm", report=True)[SESSION] if p.stem == PROBE)
    session = load_session([path])
    source.validate(session, source.view())
    tests = ROOT / "significance" / "tuning" / "bwm" / "unit" / "stim"
    name = f"{PROBE}_{N_DRAWS}_{source.fingerprint[:12]}_{catalog.fingerprint[:12]}.pqt"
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


def main():
    session, activity, test = example()
    # The report helper orders strata by prior 0.8 then 0.2, with L then R choice.
    grouped = _strata(session, "stim")
    strata = [(prior, choice, *grouped[i]) for prior, i0 in ((0.2, 2), (0.8, 0))
              for i, choice in ((i0, 1), (i0 + 1, -1))]
    eligible = np.logical_or.reduce([left | right for _, _, left, right in strata])
    norm = Normalize(vmin=0, vmax=activity[eligible].max())
    cmap = ListedColormap(plt.get_cmap("Greys")(np.linspace(0.13, 0.96, 256)))

    fig, axes = plt.subplots(1, 4, figsize=(NATURE_DOUBLE_COL_IN, 5.0))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.76, bottom=0.27, wspace=0.19)
    color_ax = fig.add_axes((0.40, 0.927, 0.24, 0.015))
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=color_ax, orientation="horizontal")
    bar.ax.set_title("Mean firing rate (spikes/s)", fontsize=8, pad=4)
    bar.ax.tick_params(labelsize=7, length=2, pad=1)
    bar.outline.set_visible(False)

    minima, pair_counts = [], []
    for i, (ax, (prior, choice, left, right)) in enumerate(zip(axes, strata)):
        ax.add_patch(Rectangle((0, 1.14), 1, 0.10, transform=ax.transAxes, clip_on=False,
                               facecolor=BLOCK_COLORS[prior], edgecolor="none"))
        ax.text(0.5, 1.19, f"{prior:.1f}  ·  {'L' if choice == 1 else 'R'} choice",
                transform=ax.transAxes, fontsize=8, ha="center", va="center")
        u_left, u_right, pairs = summarize(activity, left, right)
        minima.append(min(u_left, u_right))
        pair_counts.append(pairs)
        for side, mask, u in ((1, left, u_left), (-1, right, u_right)):
            x = int(side == -1)
            values = np.sort(activity[mask])
            ax.imshow(values[:, None], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
                      extent=(x - 0.37, x + 0.37, 100, 0))
            ax.add_patch(Rectangle((x - 0.37, 0), 0.74, 100, facecolor="none",
                                   edgecolor="0.55", linewidth=0.4))
            symbol = "L" if side == 1 else "R"
            ax.text(x, 1.065, symbol, transform=ax.get_xaxis_transform(), ha="center",
                    color=CHOICE_COLORS[side], fontsize=8, weight="bold")
            ax.text(x, 1.014, rf"$n={len(values)}$", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=8)
            formatted_u = f"{u:,.1f}".removesuffix(".0")
            ax.text(x, -0.065, rf"$U_{{{symbol}}}={formatted_u}$",
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        ax.set(xlim=(-0.49, 1.49), ylim=(100, 0))
        ax.set_xticks([])
        ax.set_yticks([0, 25, 50, 75, 100] if i == 0 else [])
        ax.tick_params(axis="y", length=2, labelsize=7)
        if i == 0:
            ax.set_ylabel("Within-side rank percentile", fontsize=8)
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
        "choice. L and R identify stimulus side. Each column is sorted independently from lowest to highest "
        "mean firing rate in the 300\\,ms after stimulus onset. Each column spans its full within-side rank range, "
        "with one row per trial.",
        f"The ccU statistic and its empirical $p$-value from {N_DRAWS:,} conditional permutations.",
    ]
    save_with_caption(fig, REPORT_OUT / "mannwhitney_tuning", captions, "mannwhitney_tuning",
                      intro=f"Full-session stimulus-side tuning for one BWM unit (session {SESSION[:8]}, "
                            f"probe {PROBE[:8]}, unit row {UNIT}).")
    plt.close(fig)


if __name__ == "__main__":
    main()
