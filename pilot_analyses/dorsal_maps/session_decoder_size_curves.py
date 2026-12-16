"""Refit decoders at log-spaced neuron counts in three example hexagons."""

from zlib import crc32

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import bin_neurons, feature_dir, hex_center, hex_unkey
from decode_v2 import BINARY, OUT_V2, REPORT_HEX_SIZE, TARGETS, apply_coverage, decode_sets, valid_neurons
from maps_v2 import CHANCE, TITLE
from plotstyle import style_axes
from session_decoder_maps import (SIZE_CURVE_BINS, SP058_EXAMPLE_SESSION, SP076_EXAMPLE_SESSION,
                                  figure_directory, load_scores, session_names)
from sessions import load_session


EXAMPLES = tuple((SP058_EXAMPLE_SESSION, key, f"{letter} · {target}")
                 for key, (letter, target) in SIZE_CURVE_BINS.items())
DRAWS = 10
SEED = 42
STEM = "decoder_score_by_sample_size"


def sizes_up_to(total):
    sizes = [2**k for k in range(int(total).bit_length())]
    if sizes[-1] < total:
        sizes.append(total)
    return sizes


def score_example(session, key, features, reference):
    keys = bin_neurons(features["xyz"], size=REPORT_HEX_SIZE)
    pool = np.flatnonzero(keys == key)
    for target in TARGETS:
        if len(pool) != reference.loc[target, "n_neurons"] or not valid_neurons(features, target)[pool].all():
            raise ValueError(f"{session} {key} needs the same valid neuron pool for all targets.")
    if not reference.n_trials.eq(len(features["choice"])).all():
        raise ValueError(f"Retained trials changed for {session} {key}.")
    total = len(pool)
    rng = np.random.default_rng(crc32(f"{SEED}:{session}:{key}".encode()))
    # Each draw has its own random ordering. Prefixes pair sample sizes within a draw.
    orders = [rng.permutation(pool) for _ in range(DRAWS)]
    frames = []
    for size in sizes_up_to(total):
        samples = [np.sort(order[:size]) for order in orders] if size < total else [pool]
        scores = decode_sets(features, samples)
        frames.extend(pd.DataFrame(dict(session=session, hex=key, target=target, total_neurons=total,
                                        n_neurons=size, draw=np.arange(1, len(samples) + 1),
                                        n_trials=len(features["choice"]), score=values))
                      for target, values in scores.items())
        print(f"{session[:8]} hex {key}: {len(samples)} fits per target at {size} neurons", flush=True)
    return pd.concat(frames, ignore_index=True)


def plot_curves(summary, destination):
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 3.4), sharex=True)
    colors = ("#a93255", "#177485", "#aa6100")
    for ax, target in zip(axes, TARGETS):
        ax.axhline(CHANCE[target], lw=0.8, color="0.55", ls=":", zorder=0)
        for (session, key, label), color in zip(EXAMPLES, colors):
            panel = summary.loc[summary.session.eq(session) & summary.hex.eq(key) & summary.target.eq(target)]
            total = panel.total_neurons.iloc[0]
            x = panel.n_neurons.to_numpy()
            mean = panel.mean_score.to_numpy()
            sd = panel.sd_score.fillna(0).to_numpy()
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.16, linewidth=0)
            ax.plot(x, mean, "o-", ms=3, lw=1.25, color=color, label=f"{label} (n={total})")
        ax.set_title(TITLE[target], fontsize=9)
        ax.set_ylabel("ROC-AUC" if target in BINARY else "Held-out $R^2$", fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.9, summary.total_neurons.max() * 1.13)
        ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
        ax.tick_params(labelsize=7)
        style_axes(ax, categorical_x=True, max_yticks=4)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.80, bottom=0.29, wspace=0.46)
    fig.suptitle("SP058 · Decoding performance as neuron count increases", y=0.98, fontweight="bold")
    fig.supxlabel(r"Sampled neurons ($\log_2$ scale)", y=0.16, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.057),
               ncol=3, frameon=False, fontsize=8)
    fig.text(0.5, 0.028, "Mean ± SD across 10 random draws. The last point uses the full bin.",
             ha="center", fontsize=7)
    stem = destination / STEM
    fig.savefig(stem.with_suffix(".pdf"))
    staged = stem.with_suffix(".tmp.png")
    fig.savefig(staged, dpi=300)
    staged.replace(stem.with_suffix(".png"))
    plt.close(fig)


def main():
    sessions = list(dict.fromkeys(session for session, _, _ in EXAMPLES))
    original = load_scores(sessions).set_index(["session", "hex", "target"]).sort_index()
    output = OUT_V2 / "session_decoder_maps" / STEM
    output.mkdir(parents=True, exist_ok=True)
    frames = []
    for session in sessions:
        features = apply_coverage(session, load_session([feature_dir("meso") / f"{session}.npz"]), "meso")
        for sid, key, label in EXAMPLES:
            if sid != session:
                continue
            reference = original.loc[(sid, key)]
            path = output / f"{sid[:8]}_{key}.pqt"
            if path.is_file():
                scores = pd.read_parquet(path)
            else:
                scores = score_example(sid, key, features, reference)
                staged = path.with_suffix(".tmp")
                scores.to_parquet(staged, index=False)
                staged.replace(path)
            full = scores.loc[scores.n_neurons.eq(scores.total_neurons)].set_index("target")
            np.testing.assert_allclose(full.loc[list(TARGETS), "score"], reference.loc[list(TARGETS), "all"],
                                       atol=0.005, rtol=0)
            x, y = hex_center(*hex_unkey(key), REPORT_HEX_SIZE)
            frames.append(scores.assign(example=label, ml_mm=x, ap_mm=y))
    scores = pd.concat(frames, ignore_index=True)
    if not np.isfinite(scores.score).all():
        raise ValueError("Nonfinite decoder scores.")
    fields = ["session", "hex", "example", "ml_mm", "ap_mm", "target", "total_neurons", "n_neurons"]
    summary = scores.groupby(fields, as_index=False).score.agg(mean_score="mean", sd_score="std", draws="size")
    scores.to_csv(output / "draw_scores.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    plot_curves(summary, figure_directory(session_names([SP058_EXAMPLE_SESSION, SP076_EXAMPLE_SESSION])))


if __name__ == "__main__":
    main()
