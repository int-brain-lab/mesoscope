"""Decode the ten units with strongest full-session selectivity per location.

Usage: python decode_top10.py [meso bwm bwm_pial50pct]
Rank by absolute d-prime for binary targets and absolute Pearson correlation
for wheel targets. The selected neurons are fixed across all scoring folds.
"""
import argparse

import numpy as np
import pandas as pd

from common import MIN_NEURONS, bin_neurons, feature_dir
from decode_probe import XYZ, probe_output
from decode_v2 import (BINARY, MIN_TRIALS, N_PICK, OUT_V2, REPORT_HEX_MIN_NEURONS, REPORT_HEX_SIZE,
                       TARGETS, apply_coverage, decode_sets, eligible_meso_hex_scores,
                       excluded_sessions, valid_pools)
from make_bwm_depth import STREAMLINE_MODALITY
from sessions import load_session


MODALITIES = ("meso", STREAMLINE_MODALITY, "bwm")
RANKING = "dprime_abs_corr"


def top10_output(modality):
    return OUT_V2 / f"decoding_{modality}_top10_{RANKING}_auc.pqt"


def abs_dprime(features, high):
    """Absolute class-mean separation divided by the RMS within-class SD."""
    if min(high.sum(), (~high).sum()) < 5:
        return np.full(len(features), np.nan)
    low, high = features[:, ~high], features[:, high]
    diff = np.abs(high.mean(axis=1, dtype=np.float64) - low.mean(axis=1, dtype=np.float64))
    sd = np.sqrt((high.var(axis=1, ddof=1, dtype=np.float64) + low.var(axis=1, ddof=1, dtype=np.float64)) / 2)
    # Zero within both classes is perfect separation if their means differ.
    return np.divide(diff, sd, out=np.where(diff > 0, np.inf, 0.0), where=sd > 0)


def abs_correlation(features, target):
    """Absolute Pearson r over pooled trial-bin pairs."""
    centered = features.astype(np.float64)
    centered -= centered.mean(axis=1, keepdims=True)
    target = target.astype(np.float64) - target.mean(dtype=np.float64)
    den = np.sqrt(np.einsum("ij,ij->i", centered, centered)) * np.linalg.norm(target)
    return np.divide(np.abs(centered @ target), den, out=np.full(len(features), np.nan), where=den > 0)


def ranked_sets(features, labels, pools, measure):
    indices = np.unique(np.concatenate(pools))
    ranks = measure(features[indices], labels)
    return ranked_locations(indices, ranks, pools)


def ranked_locations(indices, ranks, pools):
    """Choose the best ten from per-neuron ranks, keeping index order for ties."""
    selected = {}
    for i, pool in enumerate(pools):
        values = ranks[np.searchsorted(indices, pool)]
        valid = ~np.isnan(values)
        if valid.sum() >= MIN_NEURONS:
            order = np.argsort(-values[valid], kind="stable")[:MIN_NEURONS]
            selected[i] = pool[valid][order]
    return selected


class WheelRanking:
    """Reuse the fixed neural features when ranking against many wheel chunks."""
    def __init__(self, activity, pools, residual):
        self.pools, self.residual = pools, residual
        self.indices = np.unique(np.concatenate(pools))
        x = activity[self.indices]
        if residual:
            x = x - x.mean(axis=1, keepdims=True)
        self.features = x.reshape(len(x), -1).astype(np.float64)
        self.features -= self.features.mean(axis=1, keepdims=True)
        self.norm = np.sqrt(np.einsum("ij,ij->i", self.features, self.features))

    def select(self, speed):
        if self.residual:
            speed = speed - speed.mean(axis=1, keepdims=True)
        y = speed.reshape(len(speed), -1).astype(np.float64)
        y -= y.mean(axis=1, keepdims=True)
        den = np.linalg.norm(y, axis=1)[:, None] * self.norm
        numerator = np.abs(y @ self.features.T)
        scores = np.divide(numerator, den, out=np.full_like(numerator, np.nan), where=den > 0)
        return [ranked_locations(self.indices, row, self.pools) for row in scores]


def select_for_target(s, target, candidates):
    if target in BINARY:
        labels = {"stim": s["stim_left"], "choice": s["choice"] == 1, "feedback": s["reward"]}
        return ranked_sets(s["X_task"][:, :, BINARY.index(target)], np.asarray(labels[target], dtype=bool),
                           candidates, abs_dprime)
    speed = s["wheel_y"]
    activity = s["X_wheel"]
    if target == "wheel_trial":
        speed = speed - speed.mean(axis=0)
        activity = activity - activity.mean(axis=1, keepdims=True)
    return ranked_sets(activity.reshape(len(activity), -1), speed.ravel(), candidates, abs_correlation)


def selected_units(s, candidates):
    return {target: select_for_target(s, target, pools) for target, pools in candidates.items()}


def centroid_output(modality):
    return OUT_V2 / f"probe_decoder_centroids_{modality}_{RANKING}.pqt"


def decoder_centroids(modality):
    """Locate each mapped decoder from its input units, without refitting it."""
    all_scores = pd.read_parquet(probe_output(modality))
    top_scores = pd.read_parquet(top10_output(modality))
    rows = []
    for pid, scores in all_scores.groupby("pid"):
        s = load_session([feature_dir(modality) / f"{pid}.npz"])
        pools = [np.arange(len(s["xyz"]))]
        for target, n in scores[["target", "n_neurons"]].itertuples(index=False, name=None):
            units, = valid_pools(s, pools, target)
            if len(units) != n:
                raise ValueError(f"Cached decoder unit count differs for {pid}, {target}.")
            rows.append(dict(pid=pid, target=target, **dict(zip(XYZ, s["xyz"][units].mean(axis=0)))))
    centroids = pd.DataFrame(rows).merge(top_scores[["pid", "target", "top_x", "top_y", "top_z"]],
                                         on=["pid", "target"], how="left", validate="one_to_one")
    mapped = top_scores.loc[np.isfinite(top_scores.top10), ["pid", "target"]].merge(
        centroids, on=["pid", "target"], how="left", validate="one_to_one")
    if not np.isfinite(mapped[["top_x", "top_y", "top_z"]]).all().all():
        raise ValueError(f"Missing top-10 decoder centroids for {modality}.")
    centroids.to_parquet(centroid_output(modality), index=False)
    print(f"{modality}: {len(centroids)} probe-target centroids", flush=True)


def run(modality):
    exclude = excluded_sessions() if modality == "meso" else set()
    probes = None if modality == "meso" else pd.read_parquet(probe_output(modality))
    min_neurons = REPORT_HEX_MIN_NEURONS if modality == "meso" else N_PICK
    if probes is not None:
        probes = probes.drop_duplicates("pid").set_index("pid")
    rows = []
    checkpoints = OUT_V2 / f"top10_{RANKING}_{modality}"
    checkpoints.mkdir(parents=True, exist_ok=True)
    for path in sorted(feature_dir(modality).glob("*.npz")):
        if path.stem in exclude or (probes is not None and path.stem not in probes.index):
            continue
        checkpoint = checkpoints / f"{path.stem}.pqt"
        if checkpoint.exists():
            saved = pd.read_parquet(checkpoint)
            rows.extend((eligible_meso_hex_scores(saved) if modality == "meso" else saved).to_dict("records"))
            continue
        s = apply_coverage(path.stem, load_session([path]), modality)
        if len(s["choice"]) < MIN_TRIALS:
            continue
        if probes is None:
            keys = bin_neurons(s["xyz"], size=REPORT_HEX_SIZE)
            bins, counts = np.unique(keys, return_counts=True)
            bins = bins[counts >= min_neurons]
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
        candidates = {t: valid_pools(s, pools, t) for t in TARGETS}
        # Keep location indices aligned when excluding undersized candidate pools.
        candidates = {target: [pool if len(pool) >= min_neurons else pool[:0] for pool in pools]
                      for target, pools in candidates.items()}
        selected = selected_units(s, candidates)
        scores = decode_sets(s, {t: list(sets.values()) for t, sets in selected.items()})
        session_rows = []
        for target, sets in selected.items():
            for (i, indices), score in zip(sets.items(), scores[target]):
                row = dict(**loc[i], n_neurons=len(candidates[target][i]), n_trials=len(s["choice"]),
                           target=target, top10=score)
                if probes is not None:
                    row.update(zip(("top_x", "top_y", "top_z"), s["xyz"][indices].mean(axis=0)))
                session_rows.append(row)
        if session_rows:
            tmp = checkpoint.with_suffix(".tmp")
            pd.DataFrame(session_rows).to_parquet(tmp, index=False)
            tmp.replace(checkpoint)
            rows.extend(session_rows)
        print(modality, path.stem, len(pools), flush=True)
    if not rows:
        raise ValueError(f"No eligible cached features for {modality}")
    result = pd.DataFrame(rows)
    OUT_V2.mkdir(exist_ok=True)
    tmp = top10_output(modality).with_suffix(".tmp")
    result.to_parquet(tmp, index=False)
    tmp.replace(top10_output(modality))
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
