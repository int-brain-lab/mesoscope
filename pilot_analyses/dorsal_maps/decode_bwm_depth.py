"""Refit fixed-size VISa/VISam or posterior MOs decoders by registered cortical layer.

Run python decode_bwm_depth.py to cache one draw-averaged row per eligible BWM
session and layer. Add --meso-reference to fit the pooled mesoscope scores.
"""
import argparse
import zlib

import numpy as np
import pandas as pd
from iblatlas.regions import BrainRegions

from decode_probe import XYZ, probe_centroids
from decode_v2 import MIN_TRIALS, OUT_V2, TARGETS, apply_coverage, decode_sets, excluded_sessions
from sessions import load_session, session_files


N_UNITS = 10
N_DRAWS = 5
REGIONS = ("VISa", "VISam")
MOTOR = ("MOs",)
MOTOR_AP_LIMIT_MM = 2.0
REGION_OPTIONS = {"visual": REGIONS, "mos": MOTOR}
LAYERS = ("L2/3", "L4", "L5", "L6")
MOTOR_LAYERS = ("L2/3", "L5", "L6")
LAYER_SUFFIXES = {"2/3": "L2/3", "4": "L4", "5": "L5", "6a": "L6", "6b": "L6"}


def cohort_stem(areas):
    return "posterior_MOs_centroid" if areas == MOTOR else "_".join(areas)


def score_path(modality, areas):
    stem = "_".join(areas) if modality == "meso" else cohort_stem(areas)
    name = "reference" if modality == "meso" else "scores"
    return OUT_V2 / f"report_v7_{modality}_{stem}_layer_n{N_UNITS}_{name}.pqt"


def unit_layers(atlas_ids, regions, modality, areas=REGIONS):
    """Return measured BWM layers and the assumed mesoscope layer in the selected regions."""
    in_region = np.isin(regions.id2acronym(atlas_ids, mapping="Beryl"), areas)
    if modality == "meso":
        return pd.Series(np.where(in_region, LAYERS[0], None))
    allen = pd.Series(regions.id2acronym(atlas_ids, mapping="Allen"))
    layers = MOTOR_LAYERS if areas == MOTOR else LAYERS
    labels = {f"{area}{suffix}": layer for area in areas
              for suffix, layer in LAYER_SUFFIXES.items() if layer in layers}
    return allen.where(in_region).map(labels)


def layer_units(modality, areas=REGIONS):
    """Find units and their layer labels in sessions with enough usable trials."""
    groups = session_files(modality, report=True)
    excluded = excluded_sessions() if modality == "meso" else set()
    regions = BrainRegions()
    restrict_probes = modality == "bwm" and areas == MOTOR
    rows = []
    for sid, paths in groups.items():
        if sid in excluded:
            continue
        session_units, n_trials, offset = [], set(), 0
        for path in paths:
            with np.load(path) as z:
                choice = apply_coverage(sid, {"choice": z["choice"]}, modality)["choice"]
                n_trials.add(len(choice))
                layers = unit_layers(z["atlas_id"], regions, modality, areas)
                keep = np.flatnonzero(layers.notna())
                if keep.size:
                    units = pd.DataFrame({
                        "session": sid, "unit": offset + keep, "layer": layers.iloc[keep].to_numpy()
                    })
                    if restrict_probes:
                        units["pid"] = path.stem
                        units[XYZ] = z["xyz"][keep]
                    session_units.append(units)
                offset += len(layers)
        if len(n_trials) != 1:
            raise ValueError(f"Trial counts differ across probes in {sid}.")
        if n_trials.pop() >= MIN_TRIALS:
            rows.extend(session_units)
    if rows:
        units = pd.concat(rows, ignore_index=True)
        if restrict_probes:
            ap = probe_centroids(units).y
            if not np.isfinite(ap).all():
                raise ValueError("Missing AP centroid coordinates for MOs probes.")
            units = units.loc[units.pid.map(ap).lt(MOTOR_AP_LIMIT_MM)].drop(columns=["pid", *XYZ])
        if not units.empty:
            return groups, units
    raise ValueError(f"No eligible {modality} features in {cohort_stem(areas)}.")


def fit_session(sid, session, pools):
    rng = np.random.default_rng(zlib.crc32(sid.encode()))
    sets = [rng.choice(units, N_UNITS, replace=False)
            for units in pools.values() for _ in range(N_DRAWS)]
    scores = decode_sets(session, sets)
    averages = {target: np.asarray(scores[target]).reshape(len(pools), N_DRAWS).mean(axis=1)
                for target in TARGETS}
    return pd.DataFrame({
        "session": sid,
        "layer": list(pools),
        "n_available": [len(units) for units in pools.values()],
        "n_units": N_UNITS,
        "n_draws": N_DRAWS,
        **averages,
    })


def regional_scores(modality, areas=REGIONS):
    groups, units = layer_units(modality, areas)
    pools = units.groupby(["session", "layer"], sort=False).unit.agg(list)
    eligible = pools[pools.str.len().ge(N_UNITS)].groupby(level="session")
    scores = []
    for i, (sid, layers) in enumerate(eligible, start=1):
        session = apply_coverage(sid, load_session(groups[sid]), modality)
        scores.append(fit_session(sid, session, layers.droplevel("session").to_dict()))
        if i % 10 == 0 or i == len(eligible):
            print(f"{i}/{len(eligible)} {modality} sessions", flush=True)
    if not scores:
        raise ValueError(f"No eligible {modality} pools have {N_UNITS} units.")
    return pd.concat(scores, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=REGION_OPTIONS, default="visual")
    parser.add_argument("--meso-reference", action="store_true",
                        help="Fit the mesoscope reference using whole-session ROI pools.")
    args = parser.parse_args()
    modality = "meso" if args.meso_reference else "bwm"
    areas = REGION_OPTIONS[args.region]
    path = score_path(modality, areas)
    scores = regional_scores(modality, areas)
    OUT_V2.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pqt")
    scores.to_parquet(tmp, index=False)
    tmp.replace(path)
