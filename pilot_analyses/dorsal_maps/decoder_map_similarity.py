"""Compare report v7 mesoscope and BWM maps from cached decoders."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

from common import bin_neurons, feature_dir, hex_center, hex_unkey
from controls2 import SUBJ, smash
from decode_probe import XYZ
from decode_top10 import select_for_target, top10_output
from decode_v2 import BINARY, N_PICK, OUT_V2, REPORT_HEX_SIZE, TARGETS, excluded_sessions, out_name, valid_pools
from make_bwm_depth import STREAMLINE_MODALITY
from maps_v2 import REPORT_FIGURES, TITLE, load_matched_modality, locate_decoding, match_decoding_observations
from meso_fixed_100_maps import OUTPUT as FIXED_100_OUTPUT, SAMPLE_SIZE
from plotstyle import NATURE_DOUBLE_COL_IN, style_axes
from sessions import load_session


MODES = ("all", "top10")
SIMILARITY_TARGETS = (*BINARY, "wheel_trial")
EXCLUDED_BWM_PROBES = ("1f5d62cb-814f-4ab2-b6af-7557ea04d56a",)  # Overall wheel-speed R² = -1.051
N_PERMUTATIONS = 10_000
N_BOOTSTRAP = 2_000
N_SURROGATES = 2_000
SEED = 42


def rank_correlation(x, y, weights=None):
    """Correlate average ranks along the last axis, with optional group weights."""
    x, y = rankdata(x, axis=-1), rankdata(y, axis=-1)
    if weights is None:
        x, y = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
        cov = np.sum(x * y, axis=-1)
        den = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    else:
        weights = weights / weights.sum()
        x, y = x - x @ weights, y - y @ weights
        cov = np.dot(weights, x * y)
        den = np.sqrt(np.dot(weights, x**2) * np.dot(weights, y**2))
    return np.divide(cov, den, out=np.full_like(cov, np.nan), where=den > 0)


def upper_tail(observed, null):
    if not np.isfinite(observed) or not np.isfinite(null).all():
        return np.nan
    return (1 + np.count_nonzero(null >= observed - 1e-12)) / (len(null) + 1)


def permutation_test(x, y, rng, draws=N_PERMUTATIONS):
    if len(x) < 3:
        return np.nan, np.nan
    rho = rank_correlation(x, y)
    shuffled = np.stack([rng.permutation(x) for _ in range(draws)])
    return float(rho), upper_tail(rho, rank_correlation(shuffled, y))


def holm(p):
    values = np.asarray(p, dtype=float)
    order = np.argsort(values)
    adjusted = np.full_like(values, np.nan)
    valid = order[np.isfinite(values[order])]
    adjusted[valid] = np.minimum(1, np.maximum.accumulate(values[valid] *
                                                       (len(values) - np.arange(len(valid)))))
    return adjusted


def neuron_footprints(probes):
    """Recover the input-neuron hexagons and verify the registered centroids."""
    footprints = {}
    for pid, rows in probes.groupby("pid"):
        session = load_session([feature_dir(STREAMLINE_MODALITY) / f"{pid}.npz"])
        coordinates = session["xyz"]
        keys = bin_neurons(coordinates, size=REPORT_HEX_SIZE)
        for target, pair in rows.groupby("target"):
            pool, = valid_pools(session, [np.arange(len(keys))], target)
            for row in pair.itertuples(index=False):
                units = select_for_target(session, target, [pool])[0] if row.mode == "top10" else pool
                expected = N_PICK if row.mode == "top10" else row.n_neurons
                if len(units) != expected:
                    raise ValueError(f"Decoder input size mismatch for {pid}, {target}, {row.mode}")
                np.testing.assert_allclose(coordinates[units].mean(axis=0),
                                           [row.x, row.y, row.z], rtol=0, atol=1e-5)
                footprints[row.mode, target, pid] = keys[units]
    return footprints


def compare_footprints(pairs, footprints, meso_map, mode, target):
    matched = pairs.copy()
    scores = []
    support = []
    for pid in matched.pid:
        values = meso_map.reindex(footprints[mode, target, pid]).to_numpy()
        covered = np.isfinite(values)
        support.append(covered.mean())
        scores.append(values[covered].mean() if covered.any() else np.nan)
    matched["footprint_coverage"] = support
    matched["footprint_score"] = scores
    both = matched.loc[matched.footprint_coverage.ge(0.5)]
    return matched, {
        "footprint_n": len(both),
        "footprint_rho": float(rank_correlation(both.bwm_score, both.footprint_score)) if len(both) >= 3 else np.nan,
        "centroid_same_probes_rho": float(rank_correlation(both.bwm_score, both.meso_score))
        if len(both) >= 3 else np.nan,
    }


def animal_bootstrap(pairs, meso, score, rng, min_mice, draws=N_BOOTSTRAP, *, location="hex"):
    """Weight mice equally and resample animal clusters in both modalities."""
    mouse_hex = meso.groupby(["mouse", location])[score].mean().unstack().sort_index()
    eligible = mouse_hex.count().loc[lambda n: n.ge(min_mice)].index
    pairs = pairs.loc[pairs[location].isin(eligible)]
    if len(pairs) < 3:
        return dict(probes=len(pairs), bwm_mice=pairs.mouse.nunique(), valid_draws=0,
                    rho=np.nan, lo=np.nan, hi=np.nan)
    mice, bwm_ids, probe_count = np.unique(pairs.mouse, return_inverse=True, return_counts=True)
    x = pairs.bwm_score.to_numpy()
    bins = mouse_hex.columns.get_indexer(pairs[location])
    base_weights = 1 / probe_count[bwm_ids]
    rho = rank_correlation(x, mouse_hex.mean().to_numpy()[bins], base_weights)

    meso_values = mouse_hex.to_numpy()
    measured = np.isfinite(meso_values).astype(float)
    meso_counts = rng.multinomial(len(mouse_hex), np.full(len(mouse_hex), 1 / len(mouse_hex)), size=draws)
    bwm_counts = rng.multinomial(len(mice), np.full(len(mice), 1 / len(mice)), size=draws)
    support = (meso_counts @ measured)[:, bins]
    summed = (meso_counts @ np.nan_to_num(meso_values))[:, bins]
    boot_map = np.divide(summed, support, out=np.full_like(summed, np.nan), where=support > 0)
    bootstrap = []
    for y, bwm_weights in zip(boot_map, bwm_counts[:, bwm_ids] * base_weights):
        keep = np.isfinite(y) & (bwm_weights > 0)
        if keep.sum() >= 3:
            # Some selected animals lose probes when their bins lack resampled meso support.
            # Restore equal weight per selected animal on the surviving overlap.
            per_mouse = np.bincount(bwm_ids[keep], minlength=len(mice))
            weights = bwm_weights[keep] * probe_count[bwm_ids[keep]] / per_mouse[bwm_ids[keep]]
            bootstrap.append(rank_correlation(x[keep], y[keep], weights))
    finite = np.asarray(bootstrap)[np.isfinite(bootstrap)]
    lo, hi = np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
    return dict(probes=len(pairs), bwm_mice=len(mice), valid_draws=len(finite), rho=rho, lo=lo, hi=hi)


def spatial_test(pairs, meso_map, rho, seed):
    """Shuffle map alignment with smooth surrogates on the measured hex grid."""
    xy = np.column_stack(hex_center(*hex_unkey(meso_map.index), REPORT_HEX_SIZE))
    empirical = meso_map.to_numpy()
    surrogates = smash(xy, empirical, n_surr=N_SURROGATES, seed=seed).cpu().numpy()
    bins = meso_map.index.get_indexer(pairs.hex)
    p = upper_tail(rho, rank_correlation(surrogates[:, bins], pairs.bwm_score.to_numpy()))

    # Check the first three hex lattice distances using variance-normalized semivariance.
    i, j = np.triu_indices(len(xy), 1)
    distances = np.round(pdist(xy), 6)
    variances = surrogates.var(axis=1)
    diagnostics = []
    for distance in np.unique(distances)[:3]:
        near = distances == distance
        left, right = i[near], j[near]
        observed = np.square(empirical[left] - empirical[right]).mean() / (2 * empirical.var())
        simulated = np.square(surrogates[:, left] - surrogates[:, right]).mean(axis=1) / (2 * variances)
        lo, median, hi = np.quantile(simulated, [0.025, 0.50, 0.975])
        diagnostics.append(dict(distance_mm=distance, n_hex_pairs=near.sum(), observed=observed,
                                surrogate_median=median, surrogate_lo=lo, surrogate_hi=hi,
                                passes=lo <= observed <= hi))
    return p, diagnostics


def plot_grid(results, pairs, *, stem, bwm_label, modes=MODES, meso_size=None,
              xlabel="Mesoscope hexagon mean decoder score", location_label="bins", targets=TARGETS):
    single = len(modes) == 1
    height = 2.35 if single else 3.55
    fig, axes = plt.subplots(len(modes), len(targets), figsize=(NATURE_DOUBLE_COL_IN, height), squeeze=False)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.19 if single else 0.14,
                        top=0.65 if single else 0.73, wspace=0.53, hspace=0.89)
    for i, mode in enumerate(modes):
        for j, target in enumerate(targets):
            ax = axes[i, j]
            result = results.loc[(mode, target)]
            points = pairs.loc[pairs["mode"].eq(mode) & pairs.target.eq(target)]
            ax.scatter(points.meso_score, points.bwm_score, s=7, alpha=0.55, color="#206683",
                       edgecolors="none", rasterized=True)
            style_axes(ax)
            ax.set_title(f"$\\rho$ = {result.rho:.2f}\n$p$ = {result.p:.3g}, Holm $p$ = {result.p_holm:.3g}\n"
                         f"{result.n_probes} probes / {result.n_sessions} sessions\n"
                         f"{result.get('n_locations', result.get('n_hexes'))} {location_label}", fontsize=6)
            if i == 0:
                position = ax.get_position()
                fig.text((position.x0 + position.x1) / 2, 0.90, TITLE[target],
                         ha="center", va="center", fontsize=7, fontweight="bold")
            if j == 0:
                label = "All neurons" if mode == "all" else "Top 10"
                ax.set_ylabel(f"{label}\n{bwm_label}", fontsize=7)
    if meso_size is not None:
        xlabel += f" ({meso_size} neurons per session-bin)"
    fig.supxlabel(xlabel, fontsize=7, y=0.025)
    fig.savefig(stem.with_suffix(".pdf"), dpi=300)
    staged = stem.with_suffix(".tmp.png")
    fig.savefig(staged, dpi=300)
    staged.replace(stem.with_suffix(".png"))
    plt.close(fig)


def load_historical_meso():
    """Read the original decoder cohort for revising already published comparison figures."""
    full = pd.read_parquet(out_name("meso", REPORT_HEX_SIZE))
    full = full.loc[~full.session.isin(excluded_sessions())]
    top = pd.read_parquet(top10_output("meso"))
    return match_decoding_observations(full, top, "hex")


def main(*, all_depths=False, meso_fixed_100=False, historical_cohort=False):
    modality = "bwm" if all_depths else STREAMLINE_MODALITY
    stem = "decoder_map_similarity_all_depths" if all_depths else "decoder_map_similarity"
    bwm_label = "BWM all depths" if all_depths else "Superficial BWM"
    modes = ("all",) if meso_fixed_100 else MODES
    if meso_fixed_100:
        stem += "_n100"
        sampled = pd.read_parquet(FIXED_100_OUTPUT / "session_bin_scores.pqt")
        if not sampled.n_neurons.eq(SAMPLE_SIZE).all() or not np.isfinite(sampled.score).all():
            raise ValueError("Expected valid 100-neuron mesoscope decoder scores.")
        meso = (sampled.rename(columns={"score": "all"}),)
    elif historical_cohort:
        meso = load_historical_meso()
    else:
        meso = load_matched_modality("meso")
    bwm = load_matched_modality(modality)
    probes = pd.concat([locate_decoding(b, modality, top=mode == "top10")
                        .rename(columns={mode: "bwm_score"}).assign(mode=mode)
                        for mode, b in zip(modes, bwm)])
    probes = probes.loc[probes.target.isin(SIMILARITY_TARGETS) & ~probes.pid.isin(EXCLUDED_BWM_PROBES)].copy()
    probes["hex"] = bin_neurons(probes[XYZ].to_numpy(), size=REPORT_HEX_SIZE)
    probes["mouse"] = probes.session.map(SUBJ)
    if not all_depths:
        footprints = neuron_footprints(probes)
        print(f"Verified neuron coordinates for {len(footprints)} probe decoders.", flush=True)
    rows, pairs, spatial_diagnostics = [], [], []
    for i, (mode, meso_scores) in enumerate(zip(modes, meso)):
        meso_scores = meso_scores.assign(mouse=meso_scores.session.map(SUBJ))
        if probes.mouse.isna().any() or meso_scores.mouse.isna().any():
            raise ValueError("Missing animal ID for a report decoding observation.")
        for target in SIMILARITY_TARGETS:
            seed = SEED + i * len(TARGETS) + TARGETS.index(target)
            rng = np.random.default_rng(seed)
            m = meso_scores.loc[meso_scores.target.eq(target)]
            meso_map = m.groupby("hex")[mode].mean()
            b = probes.loc[probes["mode"].eq(mode) & probes.target.eq(target)]
            matched = b.assign(meso_score=b.hex.map(meso_map)).dropna(subset=["meso_score"])
            rho, p = permutation_test(matched.bwm_score.to_numpy(), matched.meso_score.to_numpy(), rng)
            row = dict(mode=mode, target=target, rho=rho, p=p, n_probes=len(matched),
                       n_bwm_available=len(b), n_sessions=matched.session.nunique(),
                       n_bwm_mice=matched.mouse.nunique(), n_hexes=matched.hex.nunique(),
                       n_meso_hexes=len(meso_map), n_meso_mice=m.loc[m.hex.isin(matched.hex)].mouse.nunique())
            if not all_depths:
                matched, footprint = compare_footprints(matched, footprints, meso_map, mode, target)
                row.update(footprint)
                for n in (1, 2):
                    bootstrap = animal_bootstrap(matched, m, mode, rng, n)
                    row.update({f"bootstrap_meso_min{n}_{k}": v for k, v in bootstrap.items()})
                if np.isfinite(rho):
                    spatial_p, checks = spatial_test(matched, meso_map, rho, seed)
                    spatial_diagnostics.extend(dict(mode=mode, target=target, **check) for check in checks)
                    row.update(spatial_p=spatial_p, spatial_passes=all(check["passes"] for check in checks))
            pairs.append(matched)
            rows.append(row)
            print(f"{mode:5s} {target:11s} n={len(matched):3d} rho={rho:+.3f} p={p:.4f}", flush=True)
    results = pd.DataFrame(rows).set_index(["mode", "target"])
    results["p_holm"] = holm(results.p)
    if not all_depths:
        results["spatial_p_holm"] = holm(results.spatial_p.where(results.spatial_passes))
        pd.DataFrame(spatial_diagnostics).to_csv(OUT_V2 / f"{stem}_variograms.csv", index=False)
    pairs = pd.concat(pairs, ignore_index=True)
    results.to_csv(OUT_V2 / f"{stem}.csv")
    pairs.to_csv(OUT_V2 / f"{stem}_pairs.csv", index=False)
    plot_grid(results, pairs, stem=REPORT_FIGURES / stem, bwm_label=bwm_label,
              modes=modes, meso_size=SAMPLE_SIZE if meso_fixed_100 else None, targets=SIMILARITY_TARGETS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-depths", action="store_true", help="Run only the first-pass all-depth BWM analysis.")
    parser.add_argument("--meso-fixed-100", action="store_true",
                        help="Compare the fixed 100-neuron mesoscope map with all-neuron BWM decoders.")
    parser.add_argument("--historical-cohort", action="store_true",
                        help="Replot the original all-neuron and top-10 comparison cohort.")
    args = parser.parse_args()
    if args.meso_fixed_100 and args.historical_cohort:
        parser.error("--historical-cohort applies to the all-neuron and top-10 maps only.")
    main(all_depths=args.all_depths, meso_fixed_100=args.meso_fixed_100, historical_cohort=args.historical_cohort)
