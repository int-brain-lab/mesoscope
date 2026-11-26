"""Spatial maps for the matched-window dorsal report."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from common import ALPHA, MIN_NEURONS, VARIABLES, bin_neurons
from controls2 import SUBJ, opacity
from decode_probe import probe_output, probe_positions
from decode_top10 import top10_output
from decode_v2 import MIN_TRIALS, OUT_V2, REPORT_HEX_SIZE, TARGETS, excluded_sessions, out_name
from make_bwm_depth import MAX_DEPTH_PCT, STREAMLINE_MODALITY, streamline_depth_percent, superficial_mask
from maps import map_grid, windows_figure
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption, style_axes

REPORT_CMAP = "plasma"
ROWS = ("meso", "bwm", STREAMLINE_MODALITY)
ROW_NAME = {"meso": "Mesoscope", "bwm": "BWM all depths", STREAMLINE_MODALITY: f"BWM ≤{MAX_DEPTH_PCT}% depth"}
TITLE = {"stim": "Stimulus side", "choice": "Choice", "feedback": "Feedback",
         "wheel": "Wheel speed", "wheel_trial": "Wheel speed,\ntrial-specific"}
CHANCE = {t: 0.5 if t in VARIABLES else 0 for t in TARGETS}


def score_norm(arrays, chance):
    values = np.concatenate(arrays)
    finite = values[np.isfinite(values)]
    hi = float(np.percentile(finite, 99)) if finite.size else chance
    return Normalize(vmin=chance, vmax=hi if hi > chance else chance + 0.01, clip=True)


def match_decoding_observations(scores, top_scores, location):
    keys = ["target", "session", location]
    coordinates = ["entry_x", "entry_y"] if location == "pid" else []
    valid = scores.loc[np.isfinite(scores[["all", *coordinates]]).all(axis=1)]
    top = top_scores.loc[np.isfinite(top_scores[["top10", *coordinates]]).all(axis=1)]
    if valid.duplicated(keys).any() or top.duplicated(keys).any():
        raise ValueError(f"Duplicate decoding observations for {location}")
    shared = pd.MultiIndex.from_frame(valid[keys]).intersection(pd.MultiIndex.from_frame(top[keys]))
    return tuple(frame.loc[pd.MultiIndex.from_frame(frame[keys]).isin(shared)] for frame in (valid, top))


def load_matched_decoding():
    full, top = {}, {}
    for m in ROWS:
        full[m], top[m] = load_matched_modality(m)
    return full, top


def load_matched_modality(modality):
    if modality == "meso":
        scores = pd.read_parquet(out_name(modality, REPORT_HEX_SIZE))
        scores = scores.loc[~scores.session.isin(excluded_sessions())]
    else:
        scores = pd.read_parquet(probe_output(modality))
    return match_decoding_observations(
        scores, pd.read_parquet(top10_output(modality)), "hex" if modality == "meso" else "pid")


def geometry():
    return (f"Rows show mesoscope, BWM at all depths, and BWM within {MAX_DEPTH_PCT}\\,\\% relative pial depth. "
            "Mesoscope uses 0.5\\,mm hexagons (vertex to vertex). Opacity reaches full at four animals. "
            "BWM dots mark insertion entry points. Hemispheres are folded onto the right.")


def plot_maps(scores, targets, value, titles, units, chance, stem, captions, intro, cmap):
    per = {}
    for m, df in scores.items():
        panels = []
        for t in targets:
            marks = df.loc[df.target.eq(t) & np.isfinite(df[value])]
            if m == "meso":
                g = marks.assign(mouse=marks.session.map(SUBJ)).groupby("hex").agg(
                    v=(value, "mean"), n=("mouse", "nunique"))
                panels.append((g.index, g.v.to_numpy(), opacity(g.n)))
            else:
                marks = marks.dropna(subset=["entry_x", "entry_y"]).sort_values(value)
                panels.append(dict(x=marks.entry_x.abs(), y=marks.entry_y, v=marks[value], alpha=0.8))
        per[m] = panels
    norms = [score_norm([per[m][i][1] if m == "meso" else per[m][i]["v"] for m in ROWS], chance[t])
             for i, t in enumerate(targets)]
    map_grid(per, titles, units, norms, stem, captions, stem, intro=intro, rows=ROWS, row_names=ROW_NAME,
             size=REPORT_HEX_SIZE, out_dir=OUT_V2, cmap=plt.get_cmap(cmap),
             cbar_ticks=[np.linspace(n.vmin, n.vmax, 3) for n in norms],
             cbar_format="%.0f" if value == "n_valid" else "%.2f")


def load_tuning():
    meso = pd.read_parquet(OUT_V2 / "tuning_meso.pqt")
    bwm = pd.read_parquet(OUT_V2 / "tuning_bwm.pqt")
    bwm["depth_pct"] = streamline_depth_percent(bwm[["x", "y", "z"]].to_numpy())
    return {"meso": meso, "bwm": bwm, STREAMLINE_MODALITY: bwm.loc[superficial_mask(bwm.depth_pct)].copy()}


def tuning_observations(cohorts, *, coverage=False):
    tables = {}
    for m, data in cohorts.items():
        df = data.loc[data.n_trials.ge(MIN_TRIALS)].copy()
        if m == "meso":
            df["hex"] = bin_neurons(df[["x", "y", "z"]].to_numpy(), size=REPORT_HEX_SIZE)
        key = ["session", "hex" if m == "meso" else "pid"]
        frames = []
        for t in ("coverage",) if coverage else TARGETS:
            if coverage:
                valid = sig = pd.Series(True, index=df.index)
            elif t in VARIABLES:
                p = df[f"p_{t}"]
                valid, sig = p.notna(), p.lt(ALPHA)
            else:
                lo, hi = df[f"lo_{t}"], df[f"hi_{t}"]
                valid, sig = lo.notna() & hi.notna(), lo.gt(0) | hi.lt(0)
            g = df.loc[valid, key].assign(significant=sig.loc[valid]).groupby(key).significant.agg(
                n_valid="count", n_significant="sum").reset_index()
            g = g.loc[g.n_valid.ge(MIN_NEURONS)]
            frames.append(g.assign(target=t, fraction=g.n_significant / g.n_valid))
        out = pd.concat(frames, ignore_index=True)
        if (out.n_significant.gt(out.n_valid) | out.n_valid.lt(MIN_NEURONS)).any():
            raise ValueError(f"Inconsistent tuning counts for {m}")
        if m != "meso":
            out = out.join(probe_positions(out.pid.unique()), on="pid")
        tables[m] = out
    return tables


def summary_figure(full, top):
    rows = []
    fig, axes = plt.subplots(1, 5, figsize=(NATURE_DOUBLE_COL_IN, 2.0), layout="constrained")
    for i, (ax, t) in enumerate(zip(axes, TARGETS)):
        for m, c in zip(ROWS, ("tab:green", "0.45", "tab:purple")):
            means = []
            for data, method in ((full, "all"), (top, "top10")):
                scores = data[m].loc[data[m].target.eq(t), method]
                means.append(scores.mean())
                rows.append(dict(modality=m, target=t, method=method, n=len(scores), mean=scores.mean()))
            ax.plot([0, 1], means, "o-", color=c, ms=3, label=ROW_NAME[m])
        ax.axhline(CHANCE[t], color="0.5", ls="--", lw=0.6)
        ax.set_title(TITLE[t], fontsize=7)
        style_axes(ax, categorical_x=True)
        ax.set_xticks([0, 1], ["All", "Top 10"])
        panel_label(ax, chr(97 + i))
    axes[0].set_ylabel("ROC-AUC")
    axes[3].set_ylabel("$R^2$")
    axes[-1].legend(frameon=False, fontsize=5)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_V2 / "summary_v2.csv", index=False)
    headline_table(summary)
    save_with_caption(fig, OUT_V2 / "v2_summary", [TITLE[t].replace("\n", " ") + "." for t in TARGETS],
                      "v2_summary", intro="Means across matched observations from the main decoding maps.")
    plt.close(fig)


def headline_table(summary):
    index = summary.set_index(["modality", "target", "method"])
    lines = [r"\begin{table}[!htbp]", r"\centering\small", r"\begin{tabular}{lrrr}", r"\toprule",
             rf" & Mesoscope & BWM all depths & BWM at most {MAX_DEPTH_PCT}\% \\", r"\midrule"]
    for t in TARGETS:
        scores = [" / ".join(f"{index.loc[(m, t, method), 'mean']:.3f}" for method in ("all", "top10")) for m in ROWS]
        lines.append(" & ".join([TITLE[t].replace("\n", " "), *scores]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Mean all-neuron / top-10 score over the matched mesoscope session--hexagon pairs "
              r"or BWM insertions. Binary targets use ROC-AUC and wheel targets use $R^2$.}",
              r"\label{tab:headline}", r"\end{table}"]
    (OUT_V2 / "headline.tex").write_text("\n".join(lines) + "\n")


def main(cmap=REPORT_CMAP):
    full, top = load_matched_decoding()
    titles = [TITLE[t] for t in TARGETS]
    captions = [t.replace("\n", " ") + "." for t in titles]
    units = ["ROC-AUC"] * 3 + ["$R^2$"] * 2
    for table, score, label in ((full, "all", "All eligible neurons"),
                                (top, "top10", "Ten neurons ranked inside each outer training fold")):
        plot_maps(table, TARGETS, score, titles, units, CHANCE, f"v2_decoding_{score}", captions,
                  f"{label}. {geometry()} Both decoding maps use identical observations per target, "
                  f"with at least {MIN_NEURONS} valid neurons and {MIN_TRIALS} trials. "
                  "Color scales start at chance and are shared across rows for each target.", cmap)
    cohorts = load_tuning()
    tuning = tuning_observations(cohorts)
    pd.concat([v.assign(modality=k) for k, v in tuning.items()]).to_csv(
        OUT_V2 / "tuning_map_observations.csv", index=False)
    plot_maps(tuning, TARGETS, "fraction", titles, ["fraction significant"] * 5, dict.fromkeys(TARGETS, 0),
              "v2_tuning", captions,
              f"{geometry()} Each observation needs at least {MIN_NEURONS} valid tests. Mesoscope fractions "
              "are averaged equally across sessions. Task tests use within-block permutation tests ($p<0.05$). "
              "Wheel tests use two-sided 95\\,\\% Pearson intervals from 3,000 resamples of contiguous "
              "10-trial blocks. Trial-specific tuning first removes the mean profile of each signal.", cmap)
    plot_maps(tuning_observations(cohorts, coverage=True), ("coverage",), "n_valid", ["Neural coverage"],
              ["units per observation"], {"coverage": 0}, "v2_counts",
              ["Mean units per mesoscope session and hexagon, and units per BWM probe."],
              f"{geometry()} Includes observations with at least {MIN_NEURONS} units and {MIN_TRIALS} trials.", cmap)
    summary_figure(full, top)
    windows_figure(OUT_V2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmap", default=REPORT_CMAP)
    main(parser.parse_args().cmap)
