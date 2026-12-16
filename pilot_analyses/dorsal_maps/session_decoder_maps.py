"""Plot spatial decoder scores for mesoscope sessions."""
import argparse
from pathlib import Path

from matplotlib import patheffects
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from build_report_v7 import REPORT
from common import OUT, bin_neurons, feature_dir, hex_center, hex_unkey
from decode_v2 import (BINARY, REPORT_HEX_MIN_NEURONS, REPORT_HEX_SIZE, TARGETS,
                       eligible_meso_hex_scores, out_name)
from decoder_map_significance import MAP_NULL_DRAWS, decoder_nulls
from maps import hexmap, outline
from maps_v2 import CHANCE, REPORT_CMAP, TITLE, score_norm
from plotstyle import style_axes


SESSION_FDR = 0.05
NONSIGNIFICANT_COLOR = "0.62"
SP058_EXAMPLE_SESSION = "a52c46a2-93b9-4933-a595-a37b07472ffb"
SP076_EXAMPLE_SESSION = "c14efa12-5931-490b-b445-3552044a9c54"
SIZE_CURVE_BINS = {
    99993: ("A", "Stimulus side"),
    39997: ("B", "Trial-specific wheel speed"),
    59994: ("C", "Feedback"),
}


def load_scores(sessions):
    scores = pd.read_parquet(out_name("meso", REPORT_HEX_SIZE), filters=[("session", "in", sessions)])
    scores = eligible_meso_hex_scores(scores.loc[np.isfinite(scores["all"])])
    if scores.duplicated(["session", "target", "hex"]).any():
        raise ValueError("Duplicate decoder scores for a session, target and bin.")
    for session in sessions:
        with np.load(feature_dir("meso") / f"{session}.npz") as units:
            keys = bin_neurons(units["xyz"], size=REPORT_HEX_SIZE)
        counts = pd.Series(keys).value_counts()
        for target in TARGETS:
            data = scores.loc[scores.session.eq(session) & scores.target.eq(target)]
            if data.empty:
                raise ValueError(f"No cached {target} scores with {REPORT_HEX_MIN_NEURONS}+ neurons for {session}.")
            if not counts.reindex(data.hex).ge(data.n_neurons.to_numpy()).all():
                raise ValueError(f"Cached {target} neuron counts exceed the recorded bin sizes for {session}.")
    return scores


def session_significance(scores, binary_null_table=None):
    if binary_null_table is None:
        tested = decoder_nulls(scores, "meso", "all")
    else:
        keys = ["session", "target", "hex"]
        binary = scores.target.isin(BINARY)
        tests = pd.read_parquet(binary_null_table)
        selected = scores.loc[binary].merge(tests, on=keys, how="left", validate="one_to_one")
        np.testing.assert_array_equal(selected["all"], selected.original_score)
        valid = selected.status.eq("ok")
        if not (selected.statistic.notna().all() and selected.p.notna().eq(valid).all()
                and selected.draws[valid].eq(MAP_NULL_DRAWS).all()):
            raise ValueError("Missing or incomplete binary decoder null results.")
        tested = pd.concat([selected, decoder_nulls(scores.loc[~binary], "meso", "all")], ignore_index=True)
    return apply_session_fdr(tested)


def apply_session_fdr(tested):
    tested = tested.copy()
    tested["significant"] = False
    for _, panel in tested.groupby(["session", "target"]):
        valid = panel.p.dropna()
        if len(valid):
            rejected, _, _, _ = multipletests(valid, alpha=SESSION_FDR, method="fdr_bh")
            tested.loc[valid.index, "significant"] = rejected
    return tested


def session_names(sessions):
    subjects = pd.read_csv(OUT / "session_subjects.csv")
    subjects = subjects.loc[subjects.modality.eq("meso")].set_index("session")["subject"]
    return [f"{subjects[session]}_{session[:8]}" for session in sessions]


def figure_directory(names):
    destination = REPORT / "figures" / "session_decoder_maps" / "_".join(names)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def plot_neuron_count_scatter(sessions):
    scores = load_scores(sessions)
    names = session_names(sessions)
    groups = scores.groupby(["target", "session"])
    markers = ("o", "^", "s", "D")
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(10.75, 3), sharex=True)
    for ax, target in zip(axes, TARGETS):
        ax.axhline(CHANCE[target], color="0.55", linestyle=":", linewidth=0.8, zorder=0)
        for i, (session, name) in enumerate(zip(sessions, names)):
            data = groups.get_group((target, session))
            ax.scatter(data.n_neurons, data["all"], marker=markers[i % len(markers)], s=17,
                       alpha=0.8, edgecolors="none", label=name.replace("_", " "))
        ax.set_title(TITLE[target], fontsize=9)
        ax.set_ylabel("ROC-AUC" if target in BINARY else "Held-out $R^2$", fontsize=8)
        style_axes(ax, max_xticks=3, max_yticks=4)
        ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.76, bottom=0.29, wspace=0.48)
    fig.suptitle("Decoder score versus neuron count", y=0.98, fontweight="bold")
    fig.supxlabel("Neurons used by the decoder", y=0.14, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(sessions),
               bbox_to_anchor=(0.5, 0.025), frameon=False, fontsize=8)
    stem = figure_directory(names) / "decoder_score_vs_neuron_count"
    fig.savefig(stem.with_suffix(".pdf"))
    with stem.with_suffix(".png").open("wb") as png:
        fig.savefig(png, format="png", dpi=300)
    plt.close(fig)


def plot(sessions, *, mask_nonsignificant=False, binary_null_table=None, sampled_scores=None, sample_size=None):
    label_examples = (not mask_nonsignificant and sampled_scores is None
                      and SP058_EXAMPLE_SESSION in sessions)
    if sampled_scores is None:
        scores = load_scores(sessions)
        if mask_nonsignificant:
            scores = session_significance(scores, binary_null_table)
    else:
        scores = apply_session_fdr(sampled_scores) if mask_nonsignificant else sampled_scores
    names = session_names(sessions)
    cmap = plt.get_cmap(REPORT_CMAP).with_extremes(bad=NONSIGNIFICANT_COLOR)
    norms = {target: score_norm([scores.loc[scores.target.eq(target), "all"].to_numpy()], CHANCE[target])
             for target in TARGETS}
    fig = plt.figure(figsize=(10.75, 2.45 * len(sessions) + 0.7))
    grid = fig.add_gridspec(len(sessions) + 1, len(TARGETS), left=0.12, right=0.985,
                           bottom=0.17 if mask_nonsignificant else 0.13,
                           top=0.89, hspace=0.44, wspace=0.26,
                           height_ratios=[1] * len(sessions) + [0.08])
    for row, (session, name) in enumerate(zip(sessions, names)):
        observed = scores.loc[scores.session.eq(session)]
        x, y = hex_center(*hex_unkey(observed.hex.unique()), REPORT_HEX_SIZE)
        pad = REPORT_HEX_SIZE + 0.03
        for col, target in enumerate(TARGETS):
            ax = fig.add_subplot(grid[row, col])
            data = observed.loc[observed.target.eq(target)]
            values = data["all"].to_numpy()
            if mask_nonsignificant:
                significant = data.significant.to_numpy()
                values = np.ma.masked_where(~significant, values)
                print(f"{name} {target} {significant.sum()}/{len(data)} significant")
            hexmap(ax, data.hex, values, norms[target], cmap=cmap, size=REPORT_HEX_SIZE)
            outline(ax)
            if label_examples and session == SP058_EXAMPLE_SESSION:
                keys = data.loc[data.hex.isin(SIZE_CURVE_BINS), "hex"].to_numpy()
                cx, cy = hex_center(*hex_unkey(keys), REPORT_HEX_SIZE)
                for x_center, y_center, key in zip(cx, cy, keys):
                    ax.text(x_center, y_center, SIZE_CURVE_BINS[key][0], ha="center", va="center",
                            fontsize=7, fontweight="bold", color="white", zorder=4,
                            path_effects=[patheffects.withStroke(linewidth=1, foreground="0.15")])
            ax.set(xlim=(x.min() - pad, x.max() + pad), ylim=(y.min() - pad, y.max() + pad), aspect="equal")
            if row == 0:
                ax.set_title(TITLE[target])
            if row == len(sessions) - 1:
                ax.set_xlabel("ML (mm)")
            if col == 0:
                ax.set_ylabel("AP (mm)")
                middle = grid[row, 0].get_position(fig)
                fig.text(0.025, (middle.y0 + middle.y1) / 2, name.replace("_", "\n"),
                         ha="left", va="center", fontweight="bold")
            style_axes(ax)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        print(f"{name} {observed.hex.nunique()} scored hexagons")

    for col, target in enumerate(TARGETS):
        norm = norms[target]
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(grid[-1, col]),
                           orientation="horizontal", ticks=[norm.vmin, norm.vmax],
                           format=FormatStrFormatter("%.2f"))
        bar.set_label("ROC-AUC" if target in BINARY else "Held-out $R^2$")
    title = "Spatial decoder scores"
    if sample_size is not None:
        title += f" · {sample_size} randomly sampled neurons per bin"
    fig.suptitle(title, y=0.975, fontweight="bold")
    minimum = f"At least {REPORT_HEX_MIN_NEURONS} valid neurons per session × hexagon and target."
    footer = f"{minimum} Color scales are shared across sessions per target."
    if label_examples:
        footer += " A–C mark the sample-size examples."
    if mask_nonsignificant:
        footer = f"{minimum}\n{MAP_NULL_DRAWS} conditional draws. BH correction across retained bins per session and target."
        fig.legend(handles=[Patch(facecolor=NONSIGNIFICANT_COLOR, label=f"Does not pass {SESSION_FDR:.0%} FDR")],
                   loc="lower center", bbox_to_anchor=(0.5, 0.057), frameon=False)
    fig.text(0.5, 0.014 if mask_nonsignificant else 0.025, footer, ha="center", fontsize=7)
    destination = figure_directory(names)
    stem = "decoder_scores_significance" if mask_nonsignificant else "decoder_scores"
    if sample_size is not None:
        stem += f"_n{sample_size}"
    fig.savefig(destination / f"{stem}.pdf")
    png = destination / f"{stem}.png"
    staged = png.with_suffix(".tmp.png")
    fig.savefig(staged, dpi=300)
    staged.replace(png)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", help="Matched mesoscope session UUIDs in display order")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mask-nonsignificant", action="store_true",
                      help="Gray out bins that do not pass 5%% FDR within their session and target.")
    mode.add_argument("--neuron-count-scatter", action="store_true",
                      help="Plot all-neuron decoder scores against the number of input neurons.")
    parser.add_argument("--binary-null-table", type=Path,
                        help="Use a validated session binary-null table instead of the report's binary nulls.")
    args = parser.parse_args()
    if args.binary_null_table is not None and not args.mask_nonsignificant:
        parser.error("--binary-null-table requires --mask-nonsignificant.")
    if args.neuron_count_scatter:
        plot_neuron_count_scatter(args.sessions)
    else:
        plot(args.sessions, mask_nonsignificant=args.mask_nonsignificant, binary_null_table=args.binary_null_table)
