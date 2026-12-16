"""Compute binary decoder nulls with the report's logistic objective on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from common import REPORT_OUT
from decode_v2 import BINARY, apply_coverage
from decoder_map_significance import MAP_NULL_DRAWS
from gpu_decode import CS, _binary_folds
from null_significance import LABEL, decoder_layout, null_summary, valid_pools
from null_targets import NullCatalog
from sessions import load_session, session_files


OUT = REPORT_OUT / "session_decoder_maps"


def fit_logistic(model, x, y, weights):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            return model.fit(x, y, sample_weight=weights)
        except ConvergenceWarning:
            retry = LogisticRegression(C=model.C, solver="newton-cholesky", tol=model.tol, max_iter=100)
            return retry.fit(x, y, sample_weight=weights)


def binary_auc(features, labels, folds):
    """Reproduce the report's standardisation, fold weights and selection of C."""
    train, weights, test = folds
    scores = np.empty(len(labels))
    for tr, w, te in zip(train, weights, test):
        mu, sd = features[tr].mean(axis=0), features[tr].std(axis=0)
        x = (features - mu) / np.where(sd == 0, 1, sd)
        accuracy = np.empty((3, len(CS)), dtype=np.float32)
        for fold in range(3):
            inside = w[fold] > 0
            xt, yt, wt = x[inside], labels[inside], w[fold, inside]
            xv, yv = x[te[fold]], labels[te[fold]]
            fit = LogisticRegression(warm_start=True, tol=1e-8, max_iter=500)
            for k, c in enumerate(CS):
                fit.set_params(C=c)
                fitted = fit_logistic(fit, xt, yt, wt)
                positive = fitted.decision_function(xv) > 0
                # Keep the report's balanced-accuracy tie breaking in float32.
                accuracy[fold, k] = sum(np.float32((positive[yv == sign] == sign).mean()) / np.float32(2)
                                        for sign in (0, 1))
        best = accuracy.mean(axis=0).argmax()
        inside = w[3] > 0
        fit = LogisticRegression(C=CS[best], tol=1e-8, max_iter=500)
        fitted = fit_logistic(fit, x[inside], labels[inside], w[3, inside])
        scores[te[3]] = fitted.decision_function(x[te[3]])
    n = labels.sum()
    return (rankdata(scores)[labels == 1].sum() - n * (n + 1) / 2) / (n * (len(labels) - n))


@lru_cache(maxsize=2)
def session_data(session):
    file, = session_files("meso", report=True)[session]
    features = apply_coverage(session, load_session([file]), "meso")
    source = NullCatalog("meso").session(session)
    source.validate(features, source.view())
    return features, source


@lru_cache(maxsize=6)
def target_data(session, target):
    features, source = session_data(session)
    pools, bins = decoder_layout(features, "meso", session)
    units = dict(zip(bins, valid_pools(features, pools, target)))
    field = LABEL[target]
    draws = source.read(target, range(MAP_NULL_DRAWS), source.view())[field]
    labels = np.concatenate([features[field][None], draws]) == 1
    labels = labels.astype(np.int64)
    folds = [_binary_folds(y.tobytes(), len(y), 0, 5) for y in labels]
    x = features["X_task"][:, :, BINARY.index(target)]
    return x, units, labels, folds


def score_bin(job):
    session, target, key, original_score = job
    x, pools, labels, folds = target_data(session, target)
    X = x[pools[key]].T.astype(np.float64)
    scores = np.asarray([binary_auc(X, y, fold) for y, fold in zip(labels, folds)])
    observed, null = scores[0], scores[1:]
    row = null_summary(np.array([observed]), null[:, None], tail="upper", movable=np.any(labels[1:] != labels[0]))
    return dict(session=session, target=target, hex=key, original_score=original_score,
                **{k: np.asarray(v).item() for k, v in row.items()})


def main(sessions, jobs):
    from session_decoder_maps import load_scores

    scores = load_scores(sessions)
    observed = scores.loc[scores.target.isin(BINARY), ["session", "target", "hex", "all"]]
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / ("binary_nulls_" + "_".join(s[:8] for s in sessions) + ".pqt")
    checkpoint = destination.with_suffix(".partial.pqt")
    requested = list(observed.itertuples(index=False, name=None))
    completed = {}
    for path in (destination, checkpoint):
        if path.is_file():
            for row in pd.read_parquet(path).to_dict("records"):
                completed[row["session"], row["target"], row["hex"], row["original_score"]] = row
    rows = [completed[key] for key in requested if key in completed]
    tasks = [key for key in requested if key not in completed]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(score_bin, task) for task in tasks]
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            if len(rows) == 1 or len(rows) % 10 == 0 or len(rows) == len(observed):
                staged = checkpoint.with_suffix(".tmp")
                pd.DataFrame(rows).to_parquet(staged, index=False)
                staged.replace(checkpoint)
                print(f"{len(rows)}/{len(observed)} binary decoder null tests", flush=True)
    results = pd.DataFrame(rows)
    error = (results.statistic - results.original_score).abs()
    print(f"Observed AUC difference median {error.median():.6f}, maximum {error.max():.6f}", flush=True)
    if error.max() > 0.005:
        raise ValueError("CPU solver scores differ materially from the cached decoder scores.")
    results.sort_values(["session", "target", "hex"]).to_parquet(destination, index=False)
    checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    main(args.sessions, args.jobs)
