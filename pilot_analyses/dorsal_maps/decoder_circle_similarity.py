"""Match BWM probe decoders to 100-neuron mesoscope circle decoders."""

import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from common import feature_dir
from decode_v2 import (BINARY, OUT_V2, TARGETS, WHEEL, apply_coverage, decode_sets, ridge,
                       sample_decoder_units, valid_neurons)
from decoder_map_similarity import (EXCLUDED_BWM_PROBES, N_SURROGATES, SEED, SIMILARITY_TARGETS,
                                    animal_bootstrap, holm, permutation_test,
                                    plot_grid, rank_correlation, upper_tail)
from controls2 import smash
from make_bwm_depth import STREAMLINE_MODALITY
from maps_v2 import REPORT_FIGURES, SUBJ, load_matched_modality, locate_decoding
from sessions import load_session


RADIUS_MM = 0.2
MIN_NEURONS = SAMPLE_SIZE = 100
STEM = "decoder_map_similarity_circle_r0p2_n100"
OUTPUT = OUT_V2 / STEM
ALL_DEPTHS_STEM = f"{STEM}_all_depths"


def inputs(modality=STREAMLINE_MODALITY):
    all_neurons, _ = load_matched_modality(modality)
    probes = locate_decoding(all_neurons, modality).rename(columns={"all": "bwm_score"})
    probes["x"] = probes.x.abs()
    xy, ids = np.unique(probes[["x", "y"]].to_numpy(), axis=0, return_inverse=True)
    probes["location"] = ids
    probes["mouse"] = probes.session.map(SUBJ)
    if probes.mouse.isna().any():
        raise ValueError("Missing BWM animal metadata.")
    meso, _ = load_matched_modality("meso")
    trials = meso[["session", "n_trials"]].drop_duplicates().set_index("session").n_trials
    if not trials.index.is_unique:
        raise ValueError("Expected one retained trial count per mesoscope session.")
    return probes, xy, trials.sort_index()


def score_session(sid, xy, needed, n_trials, *, radius_mm=RADIUS_MM):
    features = apply_coverage(sid, load_session([feature_dir("meso") / f"{sid}.npz"]), "meso")
    if len(features["choice"]) != n_trials:
        raise ValueError(f"{sid}: retained trials differ from Figure 1.")
    coords = features["xyz"][:, :2].copy()
    coords[:, 0] = np.abs(coords[:, 0])
    circles = cKDTree(coords).query_ball_point(xy, r=radius_mm, return_sorted=True)
    pools = [np.asarray(pool, dtype=int) for pool in circles]
    sets, metadata = {}, []
    for target in needed:
        valid = valid_neurons(features, target)
        unique, rows = {}, []
        for loc in needed[target]:
            pool = pools[loc]
            if len(pool) < MIN_NEURONS:
                continue
            pool = pool[valid[pool]]
            if len(pool) >= MIN_NEURONS:
                center = f"{xy[loc, 0]:.12g}:{xy[loc, 1]:.12g}"
                sample = sample_decoder_units(pools[loc], pool, SAMPLE_SIZE, seed=SEED, session=sid,
                                              location=center)
                rows.append((loc, len(pool), unique.setdefault(sample.tobytes(), len(unique)), sample.tolist()))
        sets[target] = [np.frombuffer(key, dtype=int).copy() for key in unique]
        metadata.append(pd.DataFrame(rows, columns=["location", "n_candidates", "score_index",
                                                   "sampled_units"]).astype(
            {"location": int, "n_candidates": int, "score_index": int}).assign(
            target=target, session=sid, n_trials=n_trials, n_neurons=SAMPLE_SIZE, seed=SEED))
    scores = decode_sets(features, sets, wheel=False)
    wheel_targets = [target for target in needed if target not in BINARY]
    wheel_sets = {}
    wheel_indices = {target: [wheel_sets.setdefault(pool.tobytes(), len(wheel_sets))
                              for pool in sets[target]] for target in wheel_targets}
    if wheel_sets:
        pools = [np.frombuffer(key, dtype=int).copy() for key in wheel_sets]
        response = np.stack([features["wheel_y"]] * len(wheel_targets))
        values = ridge.decode_loto_targets(features["X_wheel"].transpose(1, 2, 0), pools, response,
                                           lags=WHEEL["lags"],
                                           target=[target == "wheel_trial" for target in wheel_targets])
    else:
        values = np.empty((len(wheel_targets), 0))
    scores.update({target: values[i, wheel_indices[target]] for i, target in enumerate(wheel_targets)})
    for frame, target in zip(metadata, needed):
        frame["score"] = np.asarray(scores[target])[frame.pop("score_index").to_numpy(dtype=int)]
    return pd.concat(metadata, ignore_index=True)


def score_cohort(probes, xy, trials, *, output=OUTPUT, radius_mm=RADIUS_MM, targets=TARGETS):
    folder = output / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    needed = {target: probes.loc[probes.target.eq(target), "location"].unique() for target in targets}
    frames = []
    for i, (sid, n_trials) in enumerate(trials.items(), 1):
        path = folder / f"{sid}.pqt"
        if path.is_file():
            frame = pd.read_parquet(path)
        else:
            frame = score_session(sid, xy, needed, n_trials, radius_mm=radius_mm)
            staged = path.with_suffix(".tmp")
            frame.to_parquet(staged, index=False)
            staged.replace(path)
        frames.append(frame)
        if i == 1 or i % 10 == 0 or i == len(trials):
            print(f"{i}/{len(trials)} sessions collected", flush=True)
    scores = pd.concat(frames, ignore_index=True)
    if (scores.duplicated(["session", "target", "location"]).any() or scores.n_candidates.lt(MIN_NEURONS).any()
            or not scores.n_neurons.eq(SAMPLE_SIZE).all()):
        raise ValueError("Duplicate or ineligible circle decoding rows.")
    scores.to_parquet(output / "meso_circle_scores.pqt", index=False)
    return scores


def spatial_test(matched, xy, rho, seed):
    """Compare the alignment to smooth surrogates at the actual circle centres."""
    centres = matched.drop_duplicates("location").set_index("location").meso_score.sort_index()
    coords = xy[centres.index.to_numpy()]
    values = centres.to_numpy()
    surrogates = smash(coords, values, n_surr=N_SURROGATES, seed=seed).cpu().numpy()
    indices = centres.index.get_indexer(matched.location)
    p = upper_tail(rho, rank_correlation(surrogates[:, indices], matched.bwm_score.to_numpy()))
    i, j = np.triu_indices(len(coords), 1)
    distances = pdist(coords)
    # Use three equally populated bands among the nearest quarter of all pairs.
    ordered = np.argsort(distances)
    diagnostics = []
    for band in np.array_split(ordered[:len(ordered) // 4], 3):
        left, right = i[band], j[band]
        observed = np.square(values[left] - values[right]).mean() / (2 * values.var())
        simulated = np.square(surrogates[:, left] - surrogates[:, right]).mean(axis=1) / (2 * surrogates.var(axis=1))
        lo, mid, hi = np.quantile(simulated, [0.025, 0.5, 0.975])
        diagnostics.append(dict(distance_min_mm=distances[band].min(), distance_max_mm=distances[band].max(),
                                n_location_pairs=len(band), observed=observed, surrogate_median=mid,
                                surrogate_lo=lo, surrogate_hi=hi, passes=lo <= observed <= hi))
    return p, diagnostics


def report(probes, xy, scores, *, output=OUTPUT, stem=STEM, bwm_label="Superficial BWM",
           targets=SIMILARITY_TARGETS, excluded_probes=EXCLUDED_BWM_PROBES, radius_mm=RADIUS_MM):
    probes = probes.loc[probes.target.isin(targets) & ~probes.pid.isin(excluded_probes)]
    locations = probes[["target", "location"]].drop_duplicates()
    scored = scores.loc[np.isfinite(scores.score)].merge(locations, on=["target", "location"],
                                                        validate="many_to_one")
    scored["location"] = scored.location.astype(int)
    scored["mouse"] = scored.session.map(SUBJ)
    if scored.mouse.isna().any():
        raise ValueError("Missing mesoscope animal metadata.")
    local = scored.groupby(["target", "location"], as_index=False).agg(
        meso_score=("score", "mean"), n_meso_sessions=("session", "size"), n_meso_animals=("mouse", "nunique"),
        min_meso_candidates=("n_candidates", "min"), median_meso_candidates=("n_candidates", "median"))
    local[["x", "y"]] = xy[local.location.to_numpy()]
    local.to_csv(output / "circle_means.csv", index=False)
    rows, paired, diagnostics = [], [], []
    for j, target in enumerate(targets):
        rng = np.random.default_rng(SEED + j)
        bwm = probes.loc[probes.target.eq(target)]
        means = local.loc[local.target.eq(target)].drop(columns=["x", "y"])
        matched = bwm.merge(means, on=["target", "location"], validate="many_to_one").assign(mode="all")
        rho, p = permutation_test(matched.bwm_score.to_numpy(), matched.meso_score.to_numpy(), rng)
        row = dict(mode="all", target=target, rho=rho, p=p, n_probes=len(matched),
                   n_bwm_available=len(bwm), n_sessions=matched.session.nunique(),
                   n_bwm_mice=matched.mouse.nunique(), n_locations=matched.location.nunique(),
                   median_meso_sessions=matched.n_meso_sessions.median())
        meso = scored.loc[scored.target.eq(target)]
        for n in (1, 2):
            boot = animal_bootstrap(matched, meso, "score", rng, n, location="location")
            row.update({f"bootstrap_meso_min{n}_{key}": val for key, val in boot.items()})
        if np.isfinite(rho) and matched.location.nunique() >= 6:
            spatial_p, checks = spatial_test(matched, xy, rho, SEED + j)
            row.update(spatial_p=spatial_p, spatial_passes=all(check["passes"] for check in checks))
            diagnostics.extend(dict(target=target, **check) for check in checks)
        rows.append(row)
        paired.append(matched)
        print(f"{target}: {len(matched)} probes, rho={rho:+.3f}, p={p:.4f}", flush=True)
    result = pd.DataFrame(rows).set_index(["mode", "target"])
    result["p_holm"] = holm(result.p)
    if diagnostics:
        result["spatial_p_holm"] = holm(result.spatial_p.where(result.spatial_passes))
        pd.DataFrame(diagnostics).to_csv(output / f"{stem}_variograms.csv", index=False)
    pairs = pd.concat(paired, ignore_index=True)
    result.to_csv(output / f"{stem}.csv")
    pairs.to_csv(output / f"{stem}_pairs.csv", index=False)
    plot_grid(result, pairs, stem=REPORT_FIGURES / stem, bwm_label=bwm_label, modes=("all",),
              xlabel=f"Mesoscope mean decoder score ({SAMPLE_SIZE} neurons, {radius_mm:g} mm radius)",
              location_label="circles", targets=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true")
    mode.add_argument("--plot-only", action="store_true")
    parser.add_argument("--all-depths", action="store_true", help="Use the all-depth BWM probe centroids and scores.")
    parser.add_argument("--radius-mm", type=float, default=RADIUS_MM, help="Circle radius in millimetres.")
    args = parser.parse_args()
    if not np.isfinite(args.radius_mm) or args.radius_mm <= 0:
        parser.error("--radius-mm must be finite and positive.")
    radius_label = str(args.radius_mm).replace(".", "p")
    stem = f"decoder_map_similarity_circle_r{radius_label}_n{SAMPLE_SIZE}"
    if args.all_depths:
        stem += "_all_depths"
    output = OUT_V2 / stem
    modality = "bwm" if args.all_depths else STREAMLINE_MODALITY
    probes, xy, trials = inputs(modality)
    if args.radius_mm == RADIUS_MM:
        fitted_probes, fitted_targets = probes, TARGETS
    else:
        fitted_probes = probes.loc[~probes.pid.isin(EXCLUDED_BWM_PROBES)]
        fitted_targets = SIMILARITY_TARGETS
    scores = (pd.read_parquet(output / "meso_circle_scores.pqt") if args.plot_only
              else score_cohort(fitted_probes, xy, trials, output=output,
                                radius_mm=args.radius_mm, targets=fitted_targets))
    if not args.score_only:
        bwm_label = "BWM all depths" if args.all_depths else "Superficial BWM"
        report(probes, xy, scores, output=output, stem=stem, bwm_label=bwm_label, radius_mm=args.radius_mm)


if __name__ == "__main__":
    main()
