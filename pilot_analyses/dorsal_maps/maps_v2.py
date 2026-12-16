"""Spatial maps for the matched-window dorsal report."""
import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LogNorm, Normalize
from matplotlib.ticker import LogLocator

from common import MIN_NEURONS, VARIABLES, bin_neurons
from conditional_tuning import load_conditional_tuning, tuning_calls
from controls2 import SUBJ, opacity
from decode_probe import XYZ, probe_centroids, probe_output
from decode_top10 import centroid_output, top10_output
from decode_v2 import (MIN_TRIALS, OUT_V2, REPORT_HEX_MIN_NEURONS, REPORT_HEX_SIZE, TARGETS,
                       eligible_meso_hex_scores, excluded_sessions, out_name)
from decoder_map_significance import MAP_FDR, MAP_NULL_DRAWS, decoder_nulls, map_significance
from make_bwm_depth import MAX_DEPTH_PCT, STREAMLINE_MODALITY, streamline_depth_percent, superficial_mask
from maps import hexmap, map_grid, outline, style_map, windows_figure
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, save_with_caption, style_axes

REPORT_CMAP = "plasma"
REPORT_FIGURES = Path(__file__).resolve().parent / "report_v7" / "figures"
ROWS = ("meso", "bwm", STREAMLINE_MODALITY)
ROW_NAME = {"meso": "Mesoscope", "bwm": "BWM all depths", STREAMLINE_MODALITY: f"BWM ≤{MAX_DEPTH_PCT}% depth"}
TITLE = {"stim": "Stimulus side", "choice": "Choice", "feedback": "Feedback",
         "wheel": "Wheel speed", "wheel_trial": "Wheel speed,\ntrial-specific"}
CHANCE = {t: 0.5 if t in VARIABLES else 0 for t in TARGETS}
TOP10_CAPTION = (
    "The ten units with the largest absolute $d'$ for binary targets or absolute Pearson $r$ for wheel targets, "
    "ranked over the full session. "
    "For trial-specific wheel speed, the mean time course is removed from speed and activity before ranking. "
    "Held-out trials also contribute to unit selection, so these scores can be optimistic."
)
REGIONAL_SCALE_CAPTION = (
    "For each target, separate mesoscope and BWM limits are set at the 1st and 99th percentiles, "
    "rounded to two decimals. The BWM limits pool both depth rows. Values beyond the limits use the end colors."
)
MAP_SIGNIFICANCE_CAPTION = (
    f"Gray marks locations without significant decoding at {100 * MAP_FDR:g}\\,\\% false discovery rate "
    f"using {MAP_NULL_DRAWS} conditional null draws per observation. "
    "Mesoscope hexagons combine at least two session $p$-values with Fisher's method. "
    "BWM probes use their own $p$-value. Benjamini--Hochberg correction is applied within each row and target."
)


def score_norm(arrays, chance):
    values = np.concatenate(arrays)
    finite = values[np.isfinite(values)]
    hi = float(np.percentile(finite, 99)) if finite.size else chance
    return Normalize(vmin=chance, vmax=hi if hi > chance else chance + 0.01, clip=True)


def regional_norm(arrays):
    values = np.concatenate(arrays)
    lo, hi = np.round(np.percentile(values, [1, 99]), 2) + 0.0
    if lo == hi:
        lo, hi = (lo - 0.01, hi) if hi >= 1 else (lo, hi + 0.01)
    return Normalize(lo, hi, clip=True)


def match_decoding_observations(scores, top_scores, location):
    keys = ["target", "session", location]
    valid = scores.loc[np.isfinite(scores["all"])]
    top = top_scores.loc[np.isfinite(top_scores.top10)]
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
    top = pd.read_parquet(top10_output(modality))
    if modality == "meso":
        scores = eligible_meso_hex_scores(pd.read_parquet(out_name(modality, REPORT_HEX_SIZE)))
        top = eligible_meso_hex_scores(top)
        scores = scores.loc[~scores.session.isin(excluded_sessions())]
    else:
        scores = pd.read_parquet(probe_output(modality))
    return match_decoding_observations(scores, top, "hex" if modality == "meso" else "pid")


def locate_decoding(frame, modality, *, top=False):
    coords = pd.read_parquet(centroid_output(modality))
    if top:
        coords = coords.drop(columns=XYZ).rename(columns=dict(zip(("top_x", "top_y", "top_z"), XYZ)))
    located = frame.merge(coords[["pid", "target", *XYZ]], on=["pid", "target"], validate="one_to_one", how="left")
    if not np.isfinite(located[XYZ]).all().all():
        raise ValueError(f"Missing decoder centroid for {modality}.")
    return located


def geometry():
    return (f"Rows show mesoscope, BWM at all depths, and BWM within {MAX_DEPTH_PCT}\\,\\% relative pial depth. "
            "Mesoscope uses 0.5\\,mm hexagons (vertex to vertex). Opacity reaches full at four animals. "
            "BWM dots mark centroids of the neurons used in each panel. Hemispheres are folded onto the right.")


def map_panels(scores, value, significance=None):
    per = {}
    for m, df in scores.items():
        panels = []
        for t in TARGETS:
            marks = df.loc[df.target.eq(t) & np.isfinite(df[value])]
            if significance is not None:
                calls = significance[m].loc[significance[m].target.eq(t)]
            if m == "meso":
                g = marks.assign(mouse=marks.session.map(SUBJ)).groupby("hex").agg(
                    v=(value, "mean"), n=("mouse", "nunique"))
                panel = (g.index, g.v.to_numpy(), opacity(g.n))
                if significance is not None:
                    panel += (calls.set_index("hex").significant.reindex(g.index, fill_value=False).to_numpy(),)
            else:
                marks = marks.sort_values(value)
                panel = dict(x=marks.x.abs(), y=marks.y, v=marks[value], alpha=0.8)
                if significance is not None:
                    panel["significant"] = calls.set_index("pid").significant.reindex(
                        marks.pid, fill_value=False).to_numpy()
            panels.append(panel)
        per[m] = panels
    return per


def regional_scales(*maps):
    meso = [regional_norm([panels["meso"][i][1] for panels in maps]) for i in range(len(TARGETS))]
    bwm = [regional_norm([panels[m][i]["v"] for panels in maps for m in ROWS[1:]]) for i in range(len(TARGETS))]
    return meso, bwm


def plot_maps(per, titles, units, chance, stem, captions, intro, cmap, *, figure_number=None, scales=None):
    if scales is None:
        first_row_norms = None
        norms = [score_norm([per["meso"][i][1], *(per[m][i]["v"] for m in ROWS[1:])], chance[t])
                 for i, t in enumerate(TARGETS)]
    else:
        first_row_norms, norms = scales
        stem = f"fig{figure_number}_{stem.removeprefix('v2_')}_regional_contrast"
        intro = f"{intro} {REGIONAL_SCALE_CAPTION}"
        if figure_number in (1, 2):
            intro += " The limits pool the displayed values from Figures 1 and 2."
    _, _, pdf = map_grid(per, titles, units, norms, stem, captions, stem, intro=intro, rows=ROWS, row_names=ROW_NAME,
                         size=REPORT_HEX_SIZE, out_dir=OUT_V2, cmap=plt.get_cmap(cmap),
                         cbar_ticks=[np.linspace(n.vmin, n.vmax, 3) for n in norms],
                         cbar_format="%.2f",
                         first_row_norms=first_row_norms, figure_number=figure_number)
    if figure_number is not None:
        if pdf is None:
            raise RuntimeError(f"Could not compile {stem}.pdf.")
        shutil.copyfile(pdf, REPORT_FIGURES / pdf.name)


def load_coverage():
    meso = pd.read_parquet(OUT_V2 / "tuning_meso.pqt")
    bwm = pd.read_parquet(OUT_V2 / "tuning_bwm.pqt")
    bwm["depth_pct"] = streamline_depth_percent(bwm[["x", "y", "z"]].to_numpy())
    return {"meso": meso, "bwm": bwm, STREAMLINE_MODALITY: bwm.loc[superficial_mask(bwm.depth_pct)].copy()}


def tuning_observations(cohorts):
    tables = {}
    for m, data in cohorts.items():
        df = data.loc[data.n_trials.ge(MIN_TRIALS)].copy()
        if m == "meso":
            df["hex"] = bin_neurons(df[["x", "y", "z"]].to_numpy(), size=REPORT_HEX_SIZE)
        key = ["session", "hex" if m == "meso" else "pid"]
        frames = []
        for t in TARGETS:
            calls = tuning_calls(df, t).dropna().astype(bool)
            g = df.loc[calls.index, key].assign(significant=calls).groupby(key).significant.agg(
                n_valid="count", n_significant="sum").reset_index()
            g = g.loc[g.n_valid.ge(MIN_NEURONS)]
            if m != "meso":
                g = g.join(probe_centroids(df.loc[calls.index]), on="pid")
            frames.append(g.assign(target=t, fraction=g.n_significant / g.n_valid))
        out = pd.concat(frames, ignore_index=True)
        if (out.n_significant.gt(out.n_valid) | out.n_valid.lt(MIN_NEURONS)).any():
            raise ValueError(f"Inconsistent tuning counts for {m}")
        tables[m] = out
    return tables


def coverage_tables(cohorts):
    """Pool recorded units in atlas hexagons and count BWM units by insertion."""
    tables = {}
    for modality in ("meso", "bwm"):
        data = cohorts[modality]
        units = data.loc[data.n_trials.ge(MIN_TRIALS)]
        keys = bin_neurons(units[["x", "y", "z"]].to_numpy(), size=REPORT_HEX_SIZE)
        tables[modality] = units.assign(hex=keys, mouse=units.session.map(SUBJ)).groupby("hex").agg(
            animals=("mouse", "nunique"), sessions=("session", "nunique"), units=("session", "size"))

    bwm = cohorts["bwm"]
    bwm = bwm.loc[bwm.n_trials.ge(MIN_TRIALS)]
    depth = bwm.depth_pct
    probes = {}
    for label, units in (("all_depths", bwm), ("superficial", bwm.loc[superficial_mask(depth)]),
                         ("deep", bwm.loc[depth.gt(MAX_DEPTH_PCT) & depth.le(100)])):
        probes[label] = probe_centroids(units).join(units.groupby("pid").size().rename("count"))
    return tables, probes


def coverage_figure(cohorts):
    tables, probes = coverage_tables(cohorts)
    metrics = ("animals", "sessions", "units")
    pooled = pd.concat(tables.values())
    animal_cap = 15
    norms = [BoundaryNorm(np.arange(0.5, animal_cap + 1), animal_cap, clip=True),
             LogNorm(1, max(2, pooled.sessions.max())),
             LogNorm(1, max(2, pooled.units.max()))]
    depth_norm = Normalize(0, 50, clip=True)
    probe_norms = (Normalize(0, 100, clip=True), depth_norm, depth_norm)
    cmaps = (plt.get_cmap("rainbow", animal_cap), "Blues", "Reds")
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 6.65))
    grid = fig.add_gridspec(5, 3, height_ratios=(1, 1, 0.065, 1, 0.065),
                           left=0.15, right=0.96, bottom=0.075, top=0.95, hspace=0.41, wspace=0.22)

    for row, name in enumerate(("Mesoscope", "BWM", "BWM probes")):
        for col, metric in enumerate(metrics):
            ax = fig.add_subplot(grid[row if row < 2 else 3, col])
            if row < 2:
                table = tables["meso" if row == 0 else "bwm"]
                hexmap(ax, table.index, table[metric], norms[col], cmap=cmaps[col], size=REPORT_HEX_SIZE)
                if row == 0:
                    ax.set_title(("Unique animals", "Unique sessions", "Total neurons")[col])
            else:
                field = ("all_depths", "superficial", "deep")[col]
                points = probes[field].sort_values("count")
                ax.scatter(points.x.abs(), points.y, c=points["count"], norm=probe_norms[col],
                           cmap=cmaps[-1], s=4, alpha=0.65, edgecolors="0.2", linewidths=0.2, zorder=4)
                ax.set_title(("All depths", f"Superficial (≤{MAX_DEPTH_PCT}%)",
                              f"Deep (>{MAX_DEPTH_PCT}%)")[col])
            outline(ax)
            style_map(ax, row, col, 3)
            panel_label(ax, chr(97 + 3 * row + col), x=0.02, y=1.02)
            if col == 0:
                bounds = ax.get_position()
                fig.text(0.045, bounds.y0 + bounds.height / 2, name,
                         rotation=90, ha="center", va="center", fontweight="bold")

    for col, (norm, label, ticks) in enumerate(zip(
        norms, ("animals per bin", "sessions per bin", "units per bin"),
        ([1, 3, 6, 9, 12, animal_cap], LogLocator(), LogLocator()),
    )):
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmaps[col]), cax=fig.add_subplot(grid[2, col]),
                            orientation="horizontal", ticks=ticks, format="%g", label=label)
        cbar.ax.xaxis.set_label_position("top")
        cbar.minorticks_off()
        if col == 0:
            cbar.set_ticks(ticks, labels=["1", "3", "6", "9", "12", f"{animal_cap}+"])
        probe_ticks = (0, 25, 50, 75, 100) if col == 0 else (0, 10, 20, 30, 40, 50)
        cbar = fig.colorbar(ScalarMappable(norm=probe_norms[col], cmap=cmaps[-1]),
                            cax=fig.add_subplot(grid[4, col]), orientation="horizontal", label="units per probe")
        cbar.set_ticks(probe_ticks, labels=[*map(str, probe_ticks[:-1]), f"{probe_ticks[-1]}+"])

    intro = (
        f"Recording coverage for sessions with at least {MIN_TRIALS} trials. "
        "The top two rows bin atlas neuron coordinates in 0.5\\,mm hexagons (vertex to vertex). "
        "Neuron counts are pooled across recordings. "
        "The bottom row places each probe at the centroid of its units in the displayed depth group. "
        "Probes contribute a point wherever they have at least one unit. The superficial group includes the "
        f"{MAX_DEPTH_PCT}\\,\\% boundary. Units without a registered depth count only in the all-depths panel. "
        "Hemispheres are folded onto the right. Session and neuron count scales for the hexagons are logarithmic. "
        f"Animal colors are discrete, with one color for {animal_cap} or more animals. "
        "Probe counts use linear color scales capped at 100 for all depths and 50 for superficial and deep."
    )
    captions = ["Mesoscope animals.", "Mesoscope sessions.", "Mesoscope neuron counts.",
                "BWM animals.", "BWM sessions.", "BWM neuron counts.",
                "All cortical units per probe.", "Superficial units per probe.", "Deep units per probe."]
    save_with_caption(fig, OUT_V2 / "v2_counts", captions, "v2_counts", intro=intro)
    plt.close(fig)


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
                      "v2_summary", intro="Means across matched observations from the main decoding maps. "
                      "Top-10 neurons were selected over the full session by absolute $d'$ for binary targets "
                      "and absolute Pearson $r$ for wheel targets.")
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


def main(cmap=REPORT_CMAP, *, regional_contrast=False, decoding_only=False, decoder_map_method=None):
    full, top = load_matched_decoding()
    titles = [TITLE[t] for t in TARGETS]
    captions = [t.replace("\n", " ") + "." for t in titles]
    units = ["ROC-AUC"] * 3 + ["$R^2$"] * 2
    located_scores = {}
    for table, score in ((full, "all"), (top, "top10")):
        located_scores[score] = {m: frame if m == "meso" else locate_decoding(frame, m, top=score == "top10")
                                 for m, frame in table.items()}
    scales = (regional_scales(*(map_panels(table, score) for score, table in located_scores.items()))
              if regional_contrast else None)
    for number, score, label in ((1, "all", "All eligible neurons"),
                                 (2, "top10", TOP10_CAPTION.removesuffix("."))):
        if decoder_map_method is not None and score != decoder_map_method:
            continue
        table = located_scores[score]
        significance = {modality: map_significance(decoder_nulls(frame, modality, score), modality)
                        for modality, frame in table.items()}
        if not regional_contrast:
            pd.concat([frame.assign(modality=modality) for modality, frame in significance.items()],
                      ignore_index=True).to_csv(OUT_V2 / f"decoding_map_significance_{score}.csv", index=False)
        scale = "" if regional_contrast else " Color scales start at chance and are shared across rows for each target."
        plot_maps(map_panels(table, score, significance), titles, units, CHANCE, f"v2_decoding_{score}", captions,
                  f"{label}. {geometry()} Both decoding maps use identical observations per target, "
                  f"with at least {REPORT_HEX_MIN_NEURONS} valid neurons per mesoscope session--hexagon "
                  f"or {MIN_NEURONS} per BWM probe, and {MIN_TRIALS} trials.{scale} "
                  f"{MAP_SIGNIFICANCE_CAPTION}", cmap,
                  figure_number=number if regional_contrast else None, scales=scales)
    if decoding_only:
        if not regional_contrast and decoder_map_method is None:
            summary_figure(full, top)
        return
    tuning_figure(cmap, regional_contrast=regional_contrast)
    if regional_contrast:
        return
    coverage_figure(load_coverage())
    summary_figure(full, top)
    windows_figure(OUT_V2)


def tuning_figure(cmap=REPORT_CMAP, *, regional_contrast=False):
    titles = [TITLE[t] for t in TARGETS]
    captions = [t.replace("\n", " ") + "." for t in titles]
    cohorts = {modality: load_conditional_tuning(modality) for modality in ROWS}
    tuning = tuning_observations(cohorts)
    if not regional_contrast:
        pd.concat([v.assign(modality=k) for k, v in tuning.items()]).to_csv(
            OUT_V2 / "tuning_map_observations.csv", index=False)
    tuning_maps = map_panels(tuning, "fraction")
    plot_maps(tuning_maps, titles, ["fraction significant"] * 5, dict.fromkeys(TARGETS, 0),
              "v2_tuning", captions,
              f"{geometry()} Each observation needs at least {MIN_NEURONS} valid tests. Mesoscope fractions "
              "are averaged equally across sessions. Binary targets require pooled-direction ccU $p<0.05$ "
              "and unstratified Mann--Whitney $U$ $p<0.001$ against the same 3,000 conditional draws. "
              "Wheel targets require correlation $p<0.05$ using speed "
              "from other sessions. Trial-specific tuning subtracts the mean time course of each signal.", cmap,
              figure_number=3 if regional_contrast else None,
              scales=regional_scales(tuning_maps) if regional_contrast else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmap", default=REPORT_CMAP)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--coverage-only", action="store_true", help="Rebuild only the coverage figure.")
    mode.add_argument("--decoding-only", action="store_true", help="Rebuild only the decoding maps and their summary.")
    mode.add_argument("--tuning-only", action="store_true", help="Rebuild only the single-unit tuning maps.")
    parser.add_argument("--regional-contrast", action="store_true", help="Save standalone maps with local color scales.")
    parser.add_argument("--decoder-map-method", choices=("all", "top10"), help="Build only this decoder's maps.")
    args = parser.parse_args()
    if args.decoder_map_method and not args.decoding_only:
        parser.error("--decoder-map-method requires --decoding-only")
    if args.coverage_only:
        if args.regional_contrast:
            parser.error("--regional-contrast applies to the main maps")
        coverage_figure(load_coverage())
    elif args.tuning_only:
        tuning_figure(args.cmap, regional_contrast=args.regional_contrast)
    else:
        main(args.cmap, regional_contrast=args.regional_contrast, decoding_only=args.decoding_only,
             decoder_map_method=args.decoder_map_method)
