"""Decode the ten most selective units per mesoscope bin or BWM insertion.

Usage: python decode_top10.py [meso bwm bwm_pial50pct]
Uses the same candidate pools, trial QC and outer folds as the v7 decoding maps.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from common import MIN_NEURONS, bin_neurons, feature_dir
from decode_probe import XYZ, probe_output
from decode_v2 import (BINARY, MIN_TRIALS, N_PICK, OUT_V2, REPORT_HEX_SIZE,
                       WHEEL, apply_coverage, excluded_sessions, ridge, valid_pools)
from gpu_decode import DEVICE, decode_binary, outer_train, outer_train_wheel
from make_bwm_depth import STREAMLINE_MODALITY
from selection import auc_selectivity, corr_selectivity, top_sets
from sessions import load_session


MODALITIES = ("meso", STREAMLINE_MODALITY, "bwm")


def top10_output(modality, *, legacy=False):
    suffix = "" if legacy else "_auc"
    return OUT_V2 / f"decoding_{modality}_top10{suffix}.pqt"


def selected_scores(s, pools, *, wheel=True, centroids_only=False):
    """Rank units inside each outer fold and return scores or fold-averaged coordinates."""
    y_binary = (s["stim_left"], (s["choice"] == 1).astype(int), s["reward"])
    scores = {}
    shape = (len(pools), 3) if centroids_only else len(pools)
    for i, (name, y) in enumerate(zip(BINARY, y_binary)):
        scores[name] = np.full(shape, np.nan)
        if np.bincount(y, minlength=2).min() < 5:
            continue
        x = torch.as_tensor(s["X_task"][:, :, i].T, device=DEVICE, dtype=torch.float64)
        train = torch.as_tensor(outer_train(y), device=DEVICE)
        rank = auc_selectivity(x, y, train).cpu().numpy()
        candidates = valid_pools(s, pools, name)
        valid = [j for j, pool in enumerate(candidates)
                 if (np.isfinite(rank[:, pool]).sum(axis=1) >= MIN_NEURONS).all()]
        if valid:
            selected = top_sets(np.nan_to_num(rank, nan=-np.inf), [candidates[j] for j in valid])
            if centroids_only:
                scores[name][valid] = s["xyz"][np.stack(selected)].mean(axis=(1, 2))
            else:
                scores[name][valid] = decode_binary(x, selected, y, roc_auc=True)

    if not wheel:
        return scores
    f = s["X_wheel"].transpose(1, 2, 0)
    y = s["wheel_y"]
    nt, nb, n = f.shape
    x = torch.as_tensor(f.reshape(nt * nb, n), device=DEVICE, dtype=torch.float64)
    yw = torch.as_tensor(y.reshape(-1), device=DEVICE, dtype=torch.float64)
    train = torch.as_tensor(outer_train_wheel(nt, nb), device=DEVICE)
    rank = corr_selectivity(x, yw, train, absolute=False).cpu().numpy()
    candidates = valid_pools(s, pools, "wheel")
    valid = [j for j, pool in enumerate(candidates)
             if (np.isfinite(rank[:, pool]).sum(axis=1) >= MIN_NEURONS).all()]
    selected = top_sets(np.nan_to_num(rank, nan=-np.inf), [candidates[j] for j in valid])
    for target, mode in (("wheel", "speed"), ("wheel_trial", "residual")):
        scores[target] = np.full(shape, np.nan)
        if selected:
            if centroids_only:
                scores[target][valid] = s["xyz"][np.stack(selected)].mean(axis=(1, 2))
            else:
                scores[target][valid] = ridge.decode(f, selected, y, target=mode, **WHEEL)
    return scores


def centroid_output(modality):
    return OUT_V2 / f"probe_decoder_centroids_{modality}.pqt"


def decoder_centroids(modality):
    """Locate each mapped decoder from its input units, without refitting it."""
    all_scores = pd.read_parquet(probe_output(modality))
    top_scores = pd.read_parquet(top10_output(modality))
    rows = []
    for pid, scores in all_scores.groupby("pid"):
        s = load_session([feature_dir(modality) / f"{pid}.npz"])
        pools = [np.arange(len(s["xyz"]))]
        top = selected_scores(s, pools, centroids_only=True)
        for target, n in scores[["target", "n_neurons"]].itertuples(index=False, name=None):
            units, = valid_pools(s, pools, target)
            if len(units) != n:
                raise ValueError(f"Cached decoder unit count differs for {pid}, {target}.")
            rows.append(dict(pid=pid, target=target, **dict(zip(XYZ, s["xyz"][units].mean(axis=0))),
                             **dict(zip(("top_x", "top_y", "top_z"), top[target][0]))))
    centroids = pd.DataFrame(rows)
    mapped = top_scores.loc[np.isfinite(top_scores.top10), ["pid", "target"]].merge(
        centroids, on=["pid", "target"], how="left", validate="one_to_one")
    if not np.isfinite(mapped[["top_x", "top_y", "top_z"]]).all().all():
        raise ValueError(f"Missing top-10 decoder centroids for {modality}.")
    centroids.to_parquet(centroid_output(modality), index=False)
    print(f"{modality}: {len(centroids)} probe-target centroids", flush=True)


def run(modality, *, wheel=True):
    exclude = excluded_sessions() if modality == "meso" else set()
    probes = None if modality == "meso" else pd.read_parquet(probe_output(modality, legacy=not wheel))
    if probes is not None:
        probes = probes.drop_duplicates("pid").set_index("pid")
    rows = []
    for path in sorted(feature_dir(modality).glob("*.npz")):
        if path.stem in exclude or (probes is not None and path.stem not in probes.index):
            continue
        s = apply_coverage(path.stem, load_session([path]), modality)
        if len(s["choice"]) < MIN_TRIALS:
            continue
        if probes is None:
            keys = bin_neurons(s["xyz"], size=REPORT_HEX_SIZE)
            bins, counts = np.unique(keys, return_counts=True)
            bins = bins[counts >= N_PICK]
            pools = [np.flatnonzero(keys == k) for k in bins]
            loc = [dict(session=path.stem, hex=k) for k in bins]
        else:
            p = probes.loc[path.stem]
            if len(s["xyz"]) < N_PICK:
                continue
            pools = [np.arange(len(s["xyz"]))]
            loc = [dict(pid=path.stem, session=p.session)]
        if not pools:
            continue
        scores = selected_scores(s, pools, wheel=wheel)
        rows.extend(dict(**place, n_neurons=len(pool), n_trials=len(s["choice"]), target=t, top10=v)
                    for t, vals in scores.items()
                    for place, pool, v in zip(loc, valid_pools(s, pools, t), vals))
        print(modality, path.stem, len(pools), flush=True)
    if not rows:
        raise ValueError(f"No eligible cached features for {modality}")
    result = pd.DataFrame(rows)
    OUT_V2.mkdir(exist_ok=True)
    if wheel:
        result.to_parquet(top10_output(modality), index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centroids-only", action="store_true", help="Locate existing BWM decoders without refitting.")
    parser.add_argument("modality", nargs="*", default=MODALITIES)
    args = parser.parse_args()
    for modality in args.modality:
        if modality not in MODALITIES:
            parser.error(f"unsupported modality: {modality}")
        if args.centroids_only:
            if modality == "meso":
                parser.error("--centroids-only requires BWM modalities")
            decoder_centroids(modality)
        else:
            run(modality)
