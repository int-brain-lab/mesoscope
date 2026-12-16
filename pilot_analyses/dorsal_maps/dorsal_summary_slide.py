"""Compact dorsal maps of coverage and all-neuron decoding."""

from functools import lru_cache

from iblatlas.atlas import AllenAtlas
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np
import pandas as pd

from common import bin_neurons, top_regions
from decode_probe import XYZ, probe_centroids, probe_output
from decode_v2 import MIN_TRIALS, OUT_V2, REPORT_HEX_SIZE, TARGETS, excluded_sessions, out_name
from decoder_map_similarity import EXCLUDED_BWM_PROBES, SEED, holm, permutation_test
from maps import XLIM, YLIM, hexmap
from maps_v2 import REPORT_CMAP, REPORT_FIGURES, SUBJ, TITLE, locate_decoding


STEM = "dorsal_coverage_decoding_summary"
DISPLAY_TARGETS = ("stim", "feedback")
AUC_MAX = {"stim": 0.75, "feedback": 1.0}
MIN_VALID_NEURONS = 10
MAP_HEIGHT_IN = 2.10


@lru_cache(maxsize=1)
def cortical_outline():
    atlas = AllenAtlas()
    beryl = top_regions(atlas, mapping="Beryl")
    cosmos = top_regions(atlas, mapping="Cosmos")
    cortex = np.isfinite(atlas.top) & (atlas.regions.acronym[cosmos] == "Isocortex")
    edges = atlas.compute_boundaries(np.where(cortex, beryl, 0))
    xs, ys = atlas.bc.xscale * 1e3, atlas.bc.yscale * 1e3
    return np.ma.masked_where(~cortex | (edges == 0), edges), [xs[0], xs[-1], ys[-1], ys[0]]


def coverage_maps(excluded):
    """Count recorded cortical units in each displayed probe or pooled mesoscope bin."""
    coords = [*XYZ, "session", "pid", "n_trials"]
    meso = pd.read_parquet(OUT_V2 / "tuning_meso.pqt", columns=coords)
    meso = meso.loc[meso.n_trials.ge(MIN_TRIALS) & ~meso.session.isin(excluded)].copy()
    meso["hex"] = bin_neurons(meso[XYZ].to_numpy(), size=REPORT_HEX_SIZE)
    counts = meso.groupby("hex").size()
    counts = counts.loc[counts.ge(MIN_VALID_NEURONS)]
    bwm = pd.read_parquet(OUT_V2 / "tuning_bwm.pqt", columns=coords)
    bwm = bwm.loc[bwm.n_trials.ge(MIN_TRIALS) & ~bwm.pid.isin(EXCLUDED_BWM_PROBES)]
    probe_sizes = bwm.groupby("pid").size()
    bwm = bwm.loc[bwm.pid.isin(probe_sizes.index[probe_sizes.ge(MIN_VALID_NEURONS)])]
    probes = probe_centroids(bwm).join(probe_sizes.rename("count"))
    return probes, counts, set(bwm.session), set(meso.loc[meso.hex.isin(counts.index), "session"])


def decoding_maps(excluded):
    meso = pd.read_parquet(out_name("meso", REPORT_HEX_SIZE))
    meso = meso.loc[~meso.session.isin(excluded) & meso.n_neurons.ge(MIN_VALID_NEURONS)
                    & meso.n_trials.ge(MIN_TRIALS) & np.isfinite(meso["all"])
                    & meso.target.isin(DISPLAY_TARGETS)]
    bwm = pd.read_parquet(probe_output("bwm"))
    bwm = bwm.loc[~bwm.pid.isin(EXCLUDED_BWM_PROBES) & bwm.n_neurons.ge(MIN_VALID_NEURONS)
                  & bwm.n_trials.ge(MIN_TRIALS) & np.isfinite(bwm["all"])
                  & bwm.target.isin(DISPLAY_TARGETS)]
    bwm = locate_decoding(bwm, "bwm")
    bwm["hex"] = bin_neurons(bwm[XYZ].to_numpy(), size=REPORT_HEX_SIZE)
    maps, results = [], []
    for target in DISPLAY_TARGETS:
        hexes = meso.loc[meso.target.eq(target)].groupby("hex")["all"].mean()
        probes = bwm.loc[bwm.target.eq(target)]
        paired = probes.assign(meso_score=probes.hex.map(hexes)).dropna(subset=["meso_score"])
        rng = np.random.default_rng(SEED + TARGETS.index(target))
        rho, p = permutation_test(paired["all"].to_numpy(), paired.meso_score.to_numpy(), rng)
        vmax = float(np.percentile(hexes, 95))
        maps.append((probes, hexes, Normalize(0.5, AUC_MAX[target], clip=True)))
        results.append(dict(target=target, rho=rho, p=p, n_matched_probes=len(paired),
                            n_bwm_probes=len(probes), n_meso_hexes=len(hexes),
                            meso_auc_95=vmax))
    stats = pd.DataFrame(results)
    stats["p_holm"] = holm(stats.p)
    return maps, stats, set(bwm.session), set(meso.session)


def colorbar_extend(points, hexes, norm):
    values = np.concatenate([points, hexes])
    below, above = np.any(values < norm.vmin), np.any(values > norm.vmax)
    return {(False, False): "neither", (True, False): "min",
            (False, True): "max", (True, True): "both"}[below, above]


def plot_column(fig, col, points, field, hexes, norm, cmap, title, *, ticks, label, p=None):
    width, height = fig.get_size_inches()
    left = 1.22 + col * 1.69
    for row, bottom in enumerate((2.71, 0.56)):
        ax = fig.add_axes([left / width, bottom / height, 1.45 / width, MAP_HEIGHT_IN / height])
        if row == 0:
            points = points.sort_values(field)
            ax.scatter(points.x.abs(), points.y, c=points[field], norm=norm, cmap=cmap, s=9,
                       linewidths=0.2, edgecolors="0.35", alpha=0.85, zorder=4)
        else:
            hexmap(ax, hexes.index, hexes.to_numpy(), norm, cmap=cmap, size=REPORT_HEX_SIZE)
        edges, extent = cortical_outline()
        ax.imshow(edges, extent=extent, origin="upper", cmap="Greys", vmin=0, vmax=1.6,
                  interpolation="antialiased", zorder=3, alpha=0.6)
        ax.set(xlim=XLIM, ylim=YLIM, aspect="equal")
        ax.set_axis_off()
    center = (left + 0.725) / width
    fig.text(center, 5.30 / height, title, ha="center", va="center", fontweight="bold", fontsize=13)
    if p is not None:
        fig.text(center, 5.04 / height, f"$p$ = {p:.3g}", ha="center", va="center", fontsize=10)
    cax = fig.add_axes([(left + 0.10) / width, 0.43 / height, 1.25 / width, 0.075 / height])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                            orientation="horizontal", ticks=ticks[0],
                            extend=colorbar_extend(points[field], hexes, norm), extendfrac=0.065)
    colorbar.set_ticks(ticks[0], labels=ticks[1])
    colorbar.set_label(label, fontsize=9, labelpad=3)
    colorbar.minorticks_off()
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=2, labelsize=10, pad=3)


def main():
    excluded = excluded_sessions()
    probes, hexes, coverage_bwm_sessions, coverage_meso_sessions = coverage_maps(excluded)
    maps, stats, bwm_sessions, meso_sessions = decoding_maps(excluded)
    fig = plt.figure(figsize=(6.30, 5.54), facecolor="white")
    for subtitle, y, sessions in (
        ("NPix (cortex)", 3.76, bwm_sessions | coverage_bwm_sessions),
        ("Mesoscope", 1.61, meso_sessions | coverage_meso_sessions),
    ):
        mice = {SUBJ[session] for session in sessions}
        x = 1.19 / fig.get_figwidth()
        fig.text(x, (y + 0.12) / fig.get_figheight(), subtitle, ha="right", va="center",
                 fontsize=12, fontweight="bold")
        fig.text(x, (y - 0.09) / fig.get_figheight(), f"{len(mice)} mice\n{len(sessions)} sessions",
                 ha="right", va="top", fontsize=10)
        print(f"{subtitle}: {len(mice)} mice, {len(sessions)} sessions.")
    plot_column(fig, 0, probes, "count", hexes,
                LogNorm(MIN_VALID_NEURONS, 10_000, clip=True), "viridis", "Coverage", label="n per probe/bin",
                ticks=([10, 100, 1_000, 10_000], ["10", "100", "1k", "10k"]))
    for i, ((points, hexes, norm), result) in enumerate(zip(maps, stats.itertuples(index=False)), 1):
        plot_column(fig, i, points, "all", hexes, norm, REPORT_CMAP, TITLE[result.target], p=result.p_holm,
                    label="decoder score (AUC)",
                    ticks=([norm.vmin, norm.vmax], [f"{norm.vmin:.2f}", f"{norm.vmax:.2f}"]))
    stem = REPORT_FIGURES / STEM
    with plt.rc_context({"svg.fonttype": "none"}):
        for ext in (".svg", ".png"):
            fig.savefig(stem.with_suffix(ext), dpi=300, facecolor="white")
    plt.close(fig)
    stats.to_csv(OUT_V2 / f"{STEM}_stats.csv", index=False)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
