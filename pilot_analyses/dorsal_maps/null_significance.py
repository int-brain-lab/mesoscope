"""Evaluate shared null targets with the report's tuning and decoder statistics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

from common import _strata, bin_neurons, MIN_NEURONS
from decode_top10 import select_for_target
from decode_v2 import (BINARY, MIN_TRIALS, REPORT_HEX_SIZE, TARGETS, WHEEL, apply_coverage, ridge,
                       valid_neurons, valid_pools)
from gpu_decode import DEVICE, decode_binary
from make_bwm_depth import STREAMLINE_MODALITY
from null_targets import DECODER_DRAWS, DECODER_SMOKE, N_DRAWS, ROOT, VERSION, NullCatalog, WheelUnavailable
from sessions import load_session, session_files


LABEL = {"stim": "stim_left", "choice": "choice", "feedback": "reward"}


def null_summary(empirical, null, *, tail, movable=True):
    null = np.asarray(null)
    empirical = np.asarray(empirical)
    n = np.isfinite(null).sum(axis=0)
    good = np.isfinite(empirical) & (n == len(null)) & movable
    checks = null <= empirical if tail == "lower" else null >= empirical
    if tail == "absolute":
        checks = np.abs(null) >= np.abs(empirical)
    p = np.where(good, (1 + checks.sum(axis=0)) / (1 + len(null)), np.nan)
    quantiles = np.full((3, len(empirical)), np.nan)
    complete = n == len(null)
    if complete.any() and len(null):
        quantiles[:, complete] = np.quantile(null[:, complete], (0.05, 0.5, 0.95), axis=0)
    status = np.where(~np.isfinite(empirical), "unscorable_empirical",
                      np.where(np.logical_not(movable), "unshufflable",
                               np.where(good, "ok", "unscorable_null")))
    return dict(statistic=empirical, null_q05=quantiles[0], null_median=quantiles[1], null_q95=quantiles[2],
                p=p, draws=n, requested_draws=len(null), status=status)


class MannWhitney:
    """Rank once per neuron and score complementary U values from a target batch."""
    def __init__(self, features, empirical, target):
        self.target, self.n = target, features.shape[1]
        self.strata = []
        for x, y in _strata(empirical, target):
            a, b = x.sum(), y.sum()
            if a and b:
                indices = np.flatnonzero(x | y)
                ranks = torch.as_tensor(rankdata(features[indices], axis=0), device=DEVICE)
                self.strata.append((indices, a, b, ranks))
        self.den = sum(a * b for _, a, b, _ in self.strata)

    def score(self, labels):
        labels = np.atleast_2d(labels)
        if not self.den:
            return np.full((len(labels), self.n), np.nan)
        total = torch.zeros((len(labels), self.n), device=DEVICE, dtype=torch.float64)
        for ix, a, b, ranks in self.strata:
            x = labels[:, ix] == 1
            if np.any(x.sum(axis=1) != a):
                raise ValueError(f"{self.target}: null changed a Mann–Whitney stratum's class counts")
            u = torch.as_tensor(x, device=DEVICE, dtype=torch.float64) @ ranks - a * (a + 1) / 2
            total += torch.minimum(u, a * b - u)
        return (total / self.den).cpu().numpy()


def normalized(x, axes):
    x = x - x.mean(dim=axes, keepdim=True)
    norm = x.square().sum(dim=axes, keepdim=True).sqrt()
    return torch.where(norm > 0, x / norm, torch.nan)


class WheelCorrelation:
    def __init__(self, features, target):
        self.residual = target == "wheel_trial"
        x = torch.as_tensor(features, dtype=torch.float64, device=DEVICE)
        if self.residual:
            x = x - x.mean(dim=1, keepdim=True)
        self.x = normalized(x.flatten(1), (1,))

    def score(self, wheel):
        y = torch.as_tensor(wheel, dtype=torch.float64, device=DEVICE)
        if self.residual:
            y = y - y.mean(dim=1, keepdim=True)
        return (normalized(y.flatten(1), (1,)) @ self.x.T).clamp(-1, 1).cpu().numpy()


def tuning(session, source, view, target, n_draws, batch):
    wheel = target not in BINARY
    if wheel:
        if np.isfinite(session["wheel_y"]).all(axis=1).sum() < MIN_TRIALS:
            return pd.DataFrame(dict(unit=np.arange(len(session["xyz"])), p=np.nan, draws=0,
                                     requested_draws=n_draws, status="insufficient_wheel_trials"))
        view = source.view("wheel_finite")
        positions = view.positions
        y = session["wheel_y"][positions]
        X = session["X_wheel"][:, positions]
        valid = np.isfinite(X).all(axis=(1, 2))
    else:
        y = session[LABEL[target]]
        X = session["X_task"][:, :, BINARY.index(target)]
        valid = valid_neurons(session, target)
    try:
        # Materialize labels or wheel offsets before processing neuron batches.
        source.read(target, [0], view)
    except WheelUnavailable:
        return pd.DataFrame(dict(unit=np.flatnonzero(valid), status="no_donor_chunk", p=np.nan, draws=0,
                                 requested_draws=n_draws))
    selected = np.flatnonzero(valid)
    frames = [pd.DataFrame(dict(unit=np.flatnonzero(~valid), p=np.nan, draws=0,
                                requested_draws=n_draws, status="invalid_features"))]
    for ids in np.array_split(selected, max(1, (len(selected) + 255) // 256)):
        if not len(ids):
            continue
        statistic = WheelCorrelation(X[ids], target) if wheel else MannWhitney(X[ids].T, session, target)
        field = "wheel_y" if wheel else LABEL[target]
        observed = statistic.score(y[None])[0]
        estimates, moved = [], wheel
        for i in range(0, n_draws, batch):
            draws = source.read(target, range(i, min(i + batch, n_draws)), view)[field]
            if not wheel:
                moved |= any(np.any(draws[:, indices] != y[indices]) for indices, *_ in statistic.strata)
            estimates.append(statistic.score(draws))
        summary = null_summary(observed, np.concatenate(estimates), tail="absolute" if wheel else "lower",
                               movable=moved)
        frames.append(pd.DataFrame(dict(unit=ids, **summary)))
    return pd.concat(frames, ignore_index=True).sort_values("unit", ignore_index=True)


def decoder_layout(session, modality, pid):
    if modality != "meso":
        return [np.arange(len(session["xyz"]))], [pid]
    keys = bin_neurons(session["xyz"], size=REPORT_HEX_SIZE)
    bins, n = np.unique(keys, return_counts=True)
    bins = bins[n >= MIN_NEURONS]
    return [np.flatnonzero(keys == h) for h in bins], list(bins)


def decoder_score(session, target, pools, method):
    sets = select_for_target(session, target, pools) if method == "top10" else dict(enumerate(pools))
    scores = np.full(len(pools), np.nan)
    if not sets:
        return scores
    if target in BINARY:
        y = session[LABEL[target]]
        if target == "choice":
            y = y == 1
        x = session["X_task"][:, :, BINARY.index(target)].T
        values = decode_binary(x, list(sets.values()), y, roc_auc=True)
    else:
        mode = "speed" if target == "wheel" else "residual"
        values = ridge.decode(session["X_wheel"].transpose(1, 2, 0), list(sets.values()), session["wheel_y"],
                              target=mode, **WHEEL)
    scores[list(sets)] = values
    return scores


def decoding(session, source, view, target, n_draws, batch, modality, pid, method):
    pools, locations = decoder_layout(session, modality, pid)
    candidates = valid_pools(session, pools, target)
    indices = [i for i, p in enumerate(candidates) if len(p) >= MIN_NEURONS]
    if not indices:
        return pd.DataFrame()
    pools = [candidates[i] for i in indices]
    keys = [locations[i] for i in indices]
    observed = decoder_score(session, target, pools, method)
    counts = [len(p) for p in pools]
    neurons = np.where(np.isfinite(observed), MIN_NEURONS, np.nan) if method == "top10" else counts
    metadata = dict(location=keys, n_candidates=counts, n_neurons=neurons)
    field = LABEL.get(target, "wheel_y")
    estimates, moved = [], target not in BINARY
    try:
        for start in range(0, n_draws, batch):
            draws = source.read(target, range(start, min(start + batch, n_draws)), view)
            moved |= np.any(draws[field] != session[field])
            for i in range(len(draws[field])):
                pseudo = {**session, **{key: value[i] for key, value in draws.items()}}
                estimates.append(decoder_score(pseudo, target, pools, method))
    except WheelUnavailable:
        return pd.DataFrame(dict(**metadata, statistic=observed, status="no_donor_chunk", p=np.nan, draws=0,
                                 requested_draws=n_draws))
    summary = null_summary(observed, np.stack(estimates), tail="upper", movable=moved)
    return pd.DataFrame(dict(**metadata, **summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("tuning", "decoding"))
    parser.add_argument("modality", choices=("meso", "bwm", STREAMLINE_MODALITY))
    parser.add_argument("--catalog", type=Path, default=ROOT)
    parser.add_argument("--session", action="append")
    parser.add_argument("--target", action="append", choices=TARGETS)
    parser.add_argument("--method", choices=("all", "top10"), default="all")
    parser.add_argument("--draws", type=int)
    parser.add_argument("--production", action="store_true", help=f"Use {DECODER_DRAWS} draws for decoding.")
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    is_tuning = args.analysis == "tuning"
    n = args.draws if args.draws is not None else (N_DRAWS if is_tuning else
                                                   DECODER_DRAWS if args.production else DECODER_SMOKE)
    if not 1 <= n <= N_DRAWS or args.batch < 1:
        parser.error("Invalid draw or batch count")
    catalog = NullCatalog("meso" if args.modality == "meso" else "bwm", root=args.catalog)
    groups = session_files(args.modality, report=True)
    if args.session and set(args.session) - (set(groups) & set(catalog.donors)):
        parser.error("Every requested session must have features and an aligned catalog record")
    output = args.catalog / "significance" / args.analysis / args.modality / (args.method if not is_tuning else "unit")
    for sid in args.session or sorted(set(groups) & set(catalog.donors)):
        source = catalog.session(sid)
        view = source.view()
        for file in groups[sid]:
            session = apply_coverage(sid, load_session([file]), args.modality)
            source.validate(session, view)
            for target in dict.fromkeys(args.target or TARGETS):
                path = output / target / f"{file.stem}_{n}_{source.fingerprint[:12]}_{catalog.fingerprint[:12]}.pqt"
                if path.exists():
                    continue
                if is_tuning:
                    frame = tuning(session, source, view, target, n, args.batch)
                else:
                    frame = decoding(session, source, view, target, n, args.batch, args.modality, file.stem, args.method)
                frame = frame.assign(session=sid, probe=file.stem, target=target, catalog_version=VERSION,
                                     catalog_fingerprint=catalog.fingerprint)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                frame.to_parquet(tmp, index=False)
                tmp.replace(path)
                print(sid, file.stem, target, len(frame), flush=True)


if __name__ == "__main__":
    main()
