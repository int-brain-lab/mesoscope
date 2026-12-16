"""Summarize animal-level neuron coverage on the report's mesoscope hex grid."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from common import FEATURE_ROOT, OUT, bin_neurons, feature_dir
from decode_v2 import MIN_TRIALS, OUT_V2, REPORT_HEX_SIZE
from decode_v2 import excluded_sessions
from maps_v2 import REPORT_FIGURES
from plotstyle import style_axes


def session_bin_counts():
    subjects = pd.read_csv(OUT / "session_subjects.csv").query('modality == "meso"').set_index("session")
    excluded = excluded_sessions()
    rows = []
    for path in sorted(feature_dir("meso").glob("*.npz")):
        session = path.stem
        if session in excluded:
            continue
        with np.load(path) as data:
            n_trials = len(data["choice"])
            coverage_path = FEATURE_ROOT / "meso_trial_coverage" / f"{session}.npy"
            if coverage_path.is_file():
                coverage = np.load(coverage_path)
                if len(coverage) == n_trials:
                    n_trials = int(coverage.sum())
            if n_trials < MIN_TRIALS:
                continue
            keys, counts = np.unique(bin_neurons(data["xyz"], size=REPORT_HEX_SIZE), return_counts=True)
        rows.append(pd.DataFrame(dict(animal=subjects.at[session, "subject"], session=session,
                                      hex=keys, n_neurons=counts, n_trials=n_trials)))
    return pd.concat(rows, ignore_index=True)


def plot_counts(bins, animals):
    groups = list(bins.groupby("animal"))
    n_cols = 4
    n_rows = (len(groups) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10.4, 2 * n_rows + 0.7),
                             sharex=True, squeeze=False)
    step = 25
    upper = step * np.ceil(bins.mean_neurons.max() / step)
    edges = np.arange(0, upper + step, step)
    for ax, (animal, data) in zip(axes.flat, groups):
        values = data.mean_neurons.to_numpy()
        ax.hist(values, bins=edges, color="#397788", edgecolor="white", linewidth=0.4)
        ax.axvline(values.mean(), color="#2b3236", linewidth=0.9, linestyle="--")
        ax.set_title(f"{animal}  ·  {animals.at[animal, 'n_sessions']} sessions  ·  {len(data)} bins", fontsize=9)
        ax.set_xlim(0, upper)
        ax.set_xticks(np.arange(0, upper + 1, 300))
        ax.tick_params(labelsize=8)
        style_axes(ax, categorical_x=True, max_yticks=4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)
    fig.suptitle("Mesoscope neuron counts on the 0.5 mm hex grid", fontsize=13, fontweight="bold", y=0.98)
    fig.supxlabel("Mean neurons per bin across sessions covering that bin", y=0.075, fontsize=9)
    fig.supylabel("Number of hexagons", x=0.022, fontsize=9)
    fig.text(0.5, 0.028, "Dashed line marks the mean across an animal’s occupied bins.",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=0.078, right=0.98, bottom=0.13, top=0.88, hspace=0.43, wspace=0.21)
    return fig


def main():
    counts = session_bin_counts()
    bins = counts.groupby(["animal", "hex"]).n_neurons.agg(
        mean_neurons="mean", n_sessions="size").reset_index()
    animals = bins.groupby("animal").mean_neurons.agg(n_bins="size", mean_of_bin_means="mean",
                                                    median_bin_mean="median")
    animals["n_sessions"] = counts.groupby("animal").session.nunique()
    animals["mean_neurons_per_session_bin"] = counts.groupby("animal").n_neurons.mean()
    cache = OUT_V2 / "meso_hex_neuron_counts"
    cache.mkdir(parents=True, exist_ok=True)
    counts.to_csv(cache / "session_bins.csv", index=False)
    bins.to_csv(cache / "animal_bins.csv", index=False)
    animals.to_csv(cache / "animals.csv")
    fig = plot_counts(bins, animals)
    fig.savefig(REPORT_FIGURES / "meso_hex_neuron_counts.pdf")
    with (REPORT_FIGURES / "meso_hex_neuron_counts.png").open("wb") as png:
        fig.savefig(png, format="png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
