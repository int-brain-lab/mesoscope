"""Summarize regional tuning fractions for all and responsive neurons."""
from iblatlas.regions import BrainRegions
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from build_report_v7 import REPORT
from common import ALPHA, REPORT_OUT
from conditional_tuning import load_conditional_tuning, tuning_calls
from decode_v2 import MIN_TRIALS, TARGETS
from maps_v2 import TITLE
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, style_axes
from region_variance import REGIONS, plot_region_scores
from responsiveness import OUT as RESPONSIVENESS


MODALITIES = ("meso", "bwm")
MIN_GROUP_NEURONS = 3
SUMMARY_U_ALPHA = 0.01
DENOMINATORS = {
    "all": "All neurons with valid tuning tests",
    "responsive": "Responsive neurons with valid tuning tests",
}
JOIN_KEYS = ["session", "pid", "unit", "atlas_id"]
BINARY_TARGETS = ("stim", "choice", "feedback")


def observations(modality, flags, atlas):
    units = load_conditional_tuning(modality)
    units = units.loc[units.n_trials.ge(MIN_TRIALS)].copy()
    units["region"] = atlas.id2acronym(units.atlas_id.to_numpy(), mapping="Beryl")
    units = units.loc[units.region.isin(REGIONS)].merge(
        flags.loc[flags.modality.eq(modality), JOIN_KEYS + ["responsive"]],
        on=JOIN_KEYS, how="left", validate="one_to_one"
    )
    if units.responsive.isna().any():
        raise ValueError(f"{modality}: missing responsiveness flags for matched neurons.")

    rows = []
    keys = ["session", "region"] if modality == "meso" else ["session", "pid", "region"]
    for target in TARGETS:
        calls = tuning_calls(units, target, unstratified_alpha=SUMMARY_U_ALPHA)
        valid = units.loc[calls.notna(), [*keys, "responsive"]].copy()
        valid["tuned"] = calls.loc[valid.index].astype(bool)
        for denominator in DENOMINATORS:
            sample = valid if denominator == "all" else valid.loc[valid.responsive]
            counts = sample.groupby(keys).tuned.agg(n="size", tuned="sum").reset_index()
            rows.append(counts.assign(modality=modality, target=target, denominator=denominator,
                                      fraction=counts.tuned / counts.n,
                                      plotted=counts.n.ge(MIN_GROUP_NEURONS)))
    return pd.concat(rows, ignore_index=True)


def plot(table, denominator, path):
    plotted = table.loc[table.plotted]
    maxima = plotted.groupby("target").fraction.max()
    sample = plotted.loc[plotted.denominator.eq(denominator)]
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(NATURE_DOUBLE_COL_IN, 5.6), sharey="col")
    fig.subplots_adjust(left=0.115, right=0.985, top=0.88, bottom=0.20, hspace=0.24, wspace=0.27)
    rng = np.random.default_rng(0)
    for r, (modality, label) in enumerate(zip(MODALITIES, ("Mesoscope", "BWM"))):
        for c, target in enumerate(TARGETS):
            ax = axes[r, c]
            data = sample.loc[sample.modality.eq(modality) & sample.target.eq(target)]
            plot_region_scores(ax, data.rename(columns={"fraction": "all"}), REGIONS, None, rng)
            style_axes(ax, categorical_x=True)
            ax.set_xlim(-0.6, len(REGIONS) - 0.4)
            ax.set_xticks(np.arange(len(REGIONS)), REGIONS, rotation=90, fontsize=4.5)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.tick_params(axis="y", labelleft=target != "wheel_trial")
            if c == 0:
                ax.set_ylabel(f"{label}\nSignificantly tuned")
            if r == 0:
                ax.set_title(TITLE[target], fontsize=7)
    for ax, target in zip(axes[0], TARGETS):
        if target in BINARY_TARGETS:
            upper = max(0.05, np.ceil(maxima.get(target, 0) * 20) / 20)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
            ax.set_ylim(-0.04 * upper, upper * 1.025)
        else:
            ax.set_yticks([0, 0.5, 1])
            ax.set_ylim(-0.04, 1.025)
    panel_label(axes[0, 0], "a", x=-0.40, y=1.06)
    panel_label(axes[1, 0], "b", x=-0.40, y=1.04)
    fig.suptitle("Fraction of neurons significantly tuned", y=0.975, fontweight="bold")
    fig.text(0.5, 0.928, DENOMINATORS[denominator], ha="center")
    notes = [
        "Dots show session × region (mesoscope) or probe × region (BWM). Black bars mark group medians.",
        f"Each group requires at least {MIN_GROUP_NEURONS} eligible neurons.",
        f"Binary targets require ccU p < {ALPHA:g} and unstratified U p < {SUMMARY_U_ALPHA:g}."
        f" Wheel targets use conditional-null p < {ALPHA:g}.",
    ]
    if denominator == "responsive":
        notes.insert(2, "Responsive neurons pass at least one baseline comparison at p < 0.01.")
    fig.text(0.5, 0.025, "\n".join(notes), ha="center", va="bottom", fontsize=5.5)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main():
    flags = pd.read_parquet(RESPONSIVENESS / "neurons_all.pqt", columns=["modality", *JOIN_KEYS, "responsive"])
    atlas = BrainRegions()
    table = pd.concat([observations(modality, flags, atlas) for modality in MODALITIES], ignore_index=True)
    if not table.fraction.between(0, 1).all():
        raise ValueError("Tuning fraction outside [0, 1].")
    table.to_csv(REPORT_OUT / "region_tuning_fractions.csv", index=False)
    for name in DENOMINATORS:
        sample = table.loc[table.denominator.eq(name)]
        path = REPORT / "figures" / f"region_tuning_fraction_{name}"
        plot(table, name, path)
        print(name, sample.loc[sample.plotted].groupby(["modality", "target"]).size().to_dict(), flush=True)


if __name__ == "__main__":
    main()
