"""Evaluate shared null targets with the report's tuning and decoder statistics."""
import argparse
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

from common import _strata, bin_neurons, MIN_NEURONS
from conditional_tuning import POOLED_CCU_VERSION, UNSTRATIFIED_U_VERSION, unit_tuning_dir
from decode_top10 import WheelRanking, select_for_target
from decode_v2 import (BINARY, MIN_TRIALS, REPORT_HEX_MIN_NEURONS, REPORT_HEX_SIZE, TARGETS, WHEEL,
                       apply_coverage, ridge, sample_decoder_units, valid_neurons, valid_pools)
from gpu_decode import DEVICE, decode_binary, decode_binary_targets
from make_bwm_depth import STREAMLINE_MODALITY
from null_targets import DECODER_DRAWS, DECODER_SMOKE, N_DRAWS, ROOT, VERSION, NullCatalog, WheelUnavailable
from sessions import load_session, session_files


LABEL = {"stim": "stim_left", "choice": "choice", "feedback": "reward"}


def pooled_masks(session, target):
    return tuple(np.logical_or.reduce(masks) for masks in zip(*_strata(session, target)))


def unstratified_u(session, source, target, units, n_draws=N_DRAWS):
    """Score normalized pooled U against the same conditional labels as ccU."""
    first, second = pooled_masks(session, target)
    eligible = first | second
    observed = first[eligible]
    count = observed.sum()
    pairs = count * (len(observed) - count)
    result = pd.DataFrame(dict(statistic=np.nan, p=np.nan, draws=0), index=units)
    if not pairs or not len(units):
        return result
    null = source.read(target, range(n_draws), source.view())[LABEL[target]][:, eligible] == 1
    if not np.all(null.sum(axis=1) == count):
        raise ValueError(f"{target}: null changed the pooled class counts.")
    # Ranks are integer or half-integer. Choose a dtype that sums them exactly.
    n = len(observed)
    dtype = np.float32 if n * (n + 1) <= 2**24 else np.float64
    labels = np.vstack([observed, null]).astype(dtype)
    movable = np.any(null != observed)
    activity = session["X_task"][:, :, BINARY.index(target)]
    for start in range(0, len(units), 256):
        ids = units[start:start + 256]
        ranks = rankdata(activity[ids][:, eligible], axis=1).astype(dtype)
        u = labels @ ranks.T - count * (count + 1) / 2
        folded = np.minimum(u, pairs - u)
        result.loc[ids, "statistic"] = folded[0].astype(np.float64) / pairs
        result.loc[ids, "draws"] = n_draws
        if movable:
            result.loc[ids, "p"] = (1 + np.count_nonzero(folded[1:] <= folded[0], axis=0)) / (1 + n_draws)
    return result


def publish_result(temporary, destination):
    # Windows readers can hold a checkpoint or completed result open briefly.
    for attempt in range(5):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.25 * 2 ** attempt)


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
    """Rank within strata and pool class-one U before folding each draw."""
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

    def pooled_u(self, labels):
        labels = np.atleast_2d(labels)
        if not self.den:
            return np.full((len(labels), self.n), np.nan)
        total = torch.zeros((len(labels), self.n), device=DEVICE, dtype=torch.float64)
        for ix, a, b, ranks in self.strata:
            x = labels[:, ix] == 1
            if np.any(x.sum(axis=1) != a):
                raise ValueError(f"{self.target}: null changed a Mann–Whitney stratum's class counts")
            u = torch.as_tensor(x, device=DEVICE, dtype=torch.float64) @ ranks - a * (a + 1) / 2
            total += u
        return total.cpu().numpy()

    def score(self, labels):
        total = self.pooled_u(labels)
        if not self.den:
            return total
        return np.minimum(total, self.den - total) / self.den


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

    @staticmethod
    def prepare(wheel, residual):
        y = torch.as_tensor(wheel, dtype=torch.float64, device=DEVICE)
        if residual:
            y = y - y.mean(dim=1, keepdim=True)
        return normalized(y.flatten(1), (1,))

    def score_prepared(self, target):
        return (target @ self.x.T).clamp(-1, 1).cpu().numpy()

    def score(self, wheel):
        return self.score_prepared(self.prepare(wheel, self.residual))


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
    field = "wheel_y" if wheel else LABEL[target]
    try:
        targets = source.read(target, range(n_draws), view)[field]
    except WheelUnavailable:
        return pd.DataFrame(dict(unit=np.flatnonzero(valid), status="no_donor_chunk", p=np.nan, draws=0,
                                 requested_draws=n_draws))
    selected = np.flatnonzero(valid)
    if wheel:
        targets = WheelCorrelation.prepare(targets, target == "wheel_trial")
    frames = [pd.DataFrame(dict(unit=np.flatnonzero(~valid), p=np.nan, draws=0,
                                requested_draws=n_draws, status="invalid_features"))]
    if not wheel:
        frames[0] = frames[0].assign(statistic=np.nan, signed_effect=np.nan,
                                    null_q05=np.nan, null_median=np.nan, null_q95=np.nan)
    for ids in np.array_split(selected, max(1, (len(selected) + 255) // 256)):
        if not len(ids):
            continue
        statistic = WheelCorrelation(X[ids], target) if wheel else MannWhitney(X[ids].T, session, target)
        observed = statistic.score(y[None])[0]
        score_null = statistic.score_prepared if wheel else statistic.score
        moved = wheel or any(np.any(targets[:, ix] != y[ix]) for ix, *_ in statistic.strata)
        estimates = []
        for i in range(0, n_draws, batch):
            estimates.append(score_null(targets[i:i + batch]))
        summary = null_summary(observed, np.concatenate(estimates), tail="absolute" if wheel else "lower",
                               movable=moved)
        if not wheel:
            total = statistic.pooled_u(y)[0]
            summary["signed_effect"] = (2 * total - statistic.den) / statistic.den if statistic.den else total
        frames.append(pd.DataFrame(dict(unit=ids, **summary)))
    return pd.concat(frames, ignore_index=True).sort_values("unit", ignore_index=True)


def decoder_layout(session, modality, pid):
    if modality != "meso":
        return [np.arange(len(session["xyz"]))], [pid]
    keys = bin_neurons(session["xyz"], size=REPORT_HEX_SIZE)
    bins, n = np.unique(keys, return_counts=True)
    bins = bins[n >= REPORT_HEX_MIN_NEURONS]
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


def decoding(session, source, view, target, n_draws, batch, modality, pid, method, checkpoint=None,
             *, sample_size=None, sample_seed=0):
    if not len(session["xyz"]):
        return pd.DataFrame()
    pools, locations = decoder_layout(session, modality, pid)
    candidates = valid_pools(session, pools, target)
    minimum = REPORT_HEX_MIN_NEURONS if modality == "meso" else MIN_NEURONS
    if sample_size is not None:
        if method != "all" or sample_size < 1:
            raise ValueError("Fixed random samples require the all-neuron decoder mode and a positive size.")
        minimum = max(minimum, sample_size)
    indices = [i for i, p in enumerate(candidates) if len(p) >= minimum]
    if not indices:
        return pd.DataFrame()
    keys = [locations[i] for i in indices]
    counts = [len(candidates[i]) for i in indices]
    metadata = dict(location=keys, n_candidates=counts)
    if sample_size is not None:
        selected = [sample_decoder_units(pools[i], candidates[i], sample_size, seed=sample_seed,
                                         session=pid, location=key) for i, key in zip(indices, keys)]
        metadata.update(sampled_units=[units.tolist() for units in selected], sample_seed=sample_seed)
        pools = selected
    else:
        pools = [candidates[i] for i in indices]
    pool_sizes = [len(p) for p in pools]
    field = LABEL.get(target, "wheel_y")
    fixed_wheel = target not in BINARY and method == "all"
    moved = target not in BINARY
    try:
        if fixed_wheel:
            draws = source.read(target, range(n_draws), view)[field]
            responses = np.concatenate((session[field][None], draws))
            mode = "speed" if target == "wheel" else "residual"
            scores = ridge.decode_loto_targets(session["X_wheel"].transpose(1, 2, 0), pools, responses,
                                               lags=WHEEL["lags"], target=mode, batch=batch)
            observed, estimates = scores[0], scores[1:]
        else:
            observed = decoder_score(session, target, pools, method)
            wheel_rank = (WheelRanking(session["X_wheel"], pools, residual=target == "wheel_trial")
                          if target not in BINARY else None)
            estimates = np.empty((n_draws, len(pools)))
            completed = 0
            if checkpoint is not None and checkpoint.exists():
                with np.load(checkpoint) as saved:
                    completed = len(saved["scores"])
                    estimates[:completed] = saved["scores"]
                    moved |= bool(saved["moved"])
            for start in range(completed, n_draws, batch):
                end = min(start + batch, n_draws)
                draws = source.read(target, range(start, end), view)
                moved |= np.any(draws[field] != session[field])
                if target in BINARY:
                    labels = draws[field] == 1
                    if method == "top10":
                        sets = [select_for_target({**session, field: y}, target, pools) for y in draws[field]]
                    else:
                        sets = [dict(enumerate(pools))] * len(labels)
                    X = session["X_task"][:, :, BINARY.index(target)].T
                    estimates[start:end] = decode_binary_targets(X, sets, labels, len(pools))
                else:
                    sets = wheel_rank.select(draws[field])
                    mode = "speed" if target == "wheel" else "residual"
                    X = session["X_wheel"].transpose(1, 2, 0)
                    estimates[start:end] = ridge.decode_loto_selected(X, sets, draws[field], len(pools),
                                                                     lags=WHEEL["lags"], target=mode)
                if checkpoint is not None:
                    temporary = checkpoint.with_suffix(".tmp.npz")
                    np.savez(temporary, scores=estimates[:end], moved=moved)
                    publish_result(temporary, checkpoint)
    except WheelUnavailable:
        observed = decoder_score(session, target, pools, method)
        if method != "top10":
            metadata["n_neurons"] = pool_sizes
        return pd.DataFrame(dict(**metadata, statistic=observed,
                                 status="no_donor_chunk", p=np.nan, draws=0,
                                 requested_draws=n_draws))
    neurons = np.where(np.isfinite(observed), MIN_NEURONS, np.nan) if method == "top10" else pool_sizes
    summary = null_summary(observed, estimates, tail="upper", movable=moved)
    return pd.DataFrame(dict(**metadata, n_neurons=neurons, **summary))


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
    parser.add_argument("--unstratified", action="store_true", help="Score the regular U test for binary tuning.")
    args = parser.parse_args()
    is_tuning = args.analysis == "tuning"
    if args.unstratified and (not is_tuning or set(args.target or BINARY) - set(BINARY)):
        parser.error("--unstratified requires binary tuning targets.")
    n = args.draws if args.draws is not None else (N_DRAWS if is_tuning else
                                                   DECODER_DRAWS if args.production else DECODER_SMOKE)
    if not 1 <= n <= N_DRAWS or args.batch < 1:
        parser.error("Invalid draw or batch count")
    catalog = NullCatalog("meso" if args.modality == "meso" else "bwm", root=args.catalog)
    groups = session_files(args.modality, report=True)
    if args.session and set(args.session) - (set(groups) & set(catalog.donors)):
        parser.error("Every requested session must have features and an aligned catalog record")
    output = args.catalog / "significance" / "decoding" / args.modality / args.method
    for sid in args.session or sorted(set(groups) & set(catalog.donors)):
        source = catalog.session(sid)
        view = source.view()
        for file in groups[sid]:
            session = apply_coverage(sid, load_session([file]), args.modality)
            source.validate(session, view)
            for target in dict.fromkeys(args.target or (BINARY if args.unstratified else TARGETS)):
                folder = (unit_tuning_dir(args.catalog, args.modality, target, unstratified=args.unstratified)
                          if is_tuning else output / target)
                path = folder / f"{file.stem}_{n}_{source.fingerprint[:12]}_{catalog.fingerprint[:12]}.pqt"
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                cutoff = f".n{REPORT_HEX_MIN_NEURONS}" if not is_tuning and args.modality == "meso" else ""
                checkpoint = path.with_suffix(f"{cutoff}.partial.npz")
                if args.unstratified:
                    units = np.flatnonzero(valid_neurons(session, target))
                    frame = unstratified_u(session, source, target, units, n)
                    frame = frame.reindex(np.arange(len(session["xyz"]))).fillna({"draws": 0})
                    frame = frame.astype({"draws": int}).rename_axis("unit").reset_index()
                elif is_tuning:
                    frame = tuning(session, source, view, target, n, args.batch)
                else:
                    frame = decoding(session, source, view, target, n, args.batch, args.modality, file.stem,
                                     args.method, checkpoint=checkpoint)
                frame = frame.assign(session=sid, probe=file.stem, target=target, catalog_version=VERSION,
                                     catalog_fingerprint=catalog.fingerprint)
                if is_tuning and target in BINARY:
                    version = UNSTRATIFIED_U_VERSION if args.unstratified else POOLED_CCU_VERSION
                    frame = frame.assign(tuning_statistic=version)
                tmp = path.with_suffix(".tmp")
                frame.to_parquet(tmp, index=False)
                publish_result(tmp, path)
                try:
                    checkpoint.unlink(missing_ok=True)
                except PermissionError:
                    # The published result takes precedence over the leftover checkpoint.
                    pass
                print(sid, file.stem, target, len(frame), flush=True)


if __name__ == "__main__":
    main()
