"""Whole-session mesoscope PCA, with a fixed basis and held-out decoder fits."""
import argparse
import json
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator
from scipy.linalg import eigh
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.utils.extmath import randomized_svd

from common import MIN_NEURONS, feature_dir
from decode_v2 import BINARY, TARGETS, WHEEL, ridge
from gpu_decode import CS, DEVICE
from pca_pilot import COUNTS, LABELS, Unscorable, design, inner_folds, outer_folds, predictions
from pca_timecourses import WHOLE_MESO_CACHE, WHOLE_MESO_OUTPUT, cohort
from plotstyle import NATURE_ONEHALF_COL_IN, panel_label, style_axes
from sessions import load_session


def full_session_basis(epochs, owners, task, wheel, *, max_components=max(COUNTS)):
    """Fit one trial-weighted, unwhitened PCA basis across valid isocortex units."""
    valid = (np.isfinite(epochs).all(axis=0) & np.isfinite(task).all(axis=(1, 2))
             & np.isfinite(wheel).all(axis=(1, 2)))
    ids = np.flatnonzero(valid)
    X = epochs[:, valid]
    _, inverse, counts = np.unique(owners, return_inverse=True, return_counts=True)
    weights = (1.0 / counts[inverse]).astype(np.float32)
    weights /= weights.sum()
    means = weights @ X
    X -= means
    scales = np.sqrt(np.einsum("i,ij,ij->j", weights, X, X))
    usable = scales > 0
    if usable.sum() < MIN_NEURONS or len(epochs) < 2:
        raise Unscorable("Too few usable units or epoch samples")
    X = X[:, usable]
    means, scales, ids = means[usable], scales[usable], ids[usable]
    X /= scales
    X *= np.sqrt(weights[:, None])
    _, singular, vt = randomized_svd(X, n_components=min(max_components, min(X.shape)),
                                     n_oversamples=20, n_iter=5, random_state=0)
    valid = singular > singular[0] * np.finfo(X.dtype).eps * max(X.shape)
    explained = (singular[valid].astype(float) ** 2 / len(ids)).cumsum()
    return ids, means, scales, vt[valid].T, explained


def gram_matrix(features):
    """Linear kernel for the all-neuron decoder, avoiding repeated wide fits."""
    X = torch.as_tensor(np.ascontiguousarray(features, dtype=np.float32), device=DEVICE)
    return (X @ X.T).cpu().numpy().astype(np.float64)


def kernel_coordinates(gram, train, test):
    """Train-centered eigenspace and coordinates for a paired training/test split."""
    G, H = gram[np.ix_(train, train)], gram[np.ix_(test, train)]
    mean = G.mean(axis=0)
    G -= mean[None] + mean[:, None] - mean.mean()
    H -= H.mean(axis=1, keepdims=True) + mean[None] - mean.mean()
    eigen, U = eigh(G, driver="evd")
    good = eigen > max(0, eigen[-1] * np.finfo(np.float32).eps)
    root = np.sqrt(eigen[good])
    return eigen[good], U[:, good] * root, (H @ U[:, good]) / root


def all_predictions(gram, train, test, y, penalties, binary):
    eigen, X, T = gram(tuple(train), tuple(test)) if callable(gram) else kernel_coordinates(gram, train, test)
    if binary:
        if not len(eigen):
            return np.zeros((len(penalties), len(test)))
        return predictions(X, y, T, penalties, binary=True)
    ymean = y.mean()
    coefficients = X.T @ (y - ymean)
    return ((T * coefficients) @ (1 / (eigen[:, None] + penalties))).T + ymean


def wheel_factors(gram):
    # Raw and residual speed have identical folds and neural features.
    @lru_cache(maxsize=20)
    def factors(train, test):
        return kernel_coordinates(gram, list(train), list(test))
    return factors


def lagged_components(wheel, basis):
    """Order lagged columns by PC, so prefix selection keeps every lag of each PC."""
    n_lags = len(WHEEL["lags"])
    lagged = design(wheel, basis, False).reshape(-1, n_lags, basis.shape[1])
    return lagged.transpose(0, 2, 1).reshape(-1, n_lags * basis.shape[1])


def paired_scores(gram, pcs, labels, report_folds, vetted, target):
    binary = target in BINARY
    metric = roc_auc_score if binary else r2_score
    penalties = np.asarray(CS if binary else ridge.ALPHAS)
    width_per_pc = 1 if binary else len(WHEEL["lags"])
    counts = [k for k in COUNTS if width_per_pc * k <= pcs.shape[-1]]
    if not counts:
        raise Unscorable("Too few supported principal components")
    widths = [width_per_pc * k for k in counts]
    n_bins = 1 if binary else labels.shape[1]
    scores = {m: np.full(labels.shape, np.nan) for m in ("pca", "all")}
    actual = np.full(labels.shape, np.nan)
    settings = []

    def split_predictions(train, test, limits, baseline_penalties):
        y, yt = labels[train], labels[test]
        if target == "wheel_trial":
            mean = y.mean(axis=0)
            y, yt = y - mean, yt - mean
        tr = (n_bins * train[:, None] + np.arange(n_bins)).ravel()
        te = (n_bins * test[:, None] + np.arange(n_bins)).ravel()
        all_pred = all_predictions(gram, tr, te, y.ravel(), baseline_penalties, binary)
        reduced = [predictions(pcs[tr, :width], y.ravel(), pcs[te, :width], params, binary)
                   for width, params in limits]
        return yt, all_pred, reduced

    index = np.cumsum(vetted) - 1
    for fold, (train, test) in enumerate(report_folds):
        train, test = index[train[vetted[train]]], index[test[vetted[test]]]
        if not len(test):
            raise Unscorable("No vetted trials remain in an outer test fold")
        full_validation = np.zeros(len(penalties))
        pca_validation = np.zeros((len(counts), len(penalties)))
        for a, b in inner_folds(labels, train, binary):
            yt, all_pred, reduced = split_predictions(a, b, [(w, penalties) for w in widths], penalties)
            if np.ptp(yt) == 0:
                raise Unscorable("Validation target has no variation")
            full_validation += [metric(yt.ravel(), p) for p in all_pred]
            for i, p in enumerate(reduced):
                pca_validation[i] += [metric(yt.ravel(), estimate) for estimate in p]
        best_all = np.argmax(full_validation)
        k, best_pca = np.unravel_index(np.argmax(pca_validation), pca_validation.shape)
        yt, baseline, compressed = split_predictions(
            train, test, [(widths[k], penalties[[best_pca]])], penalties[[best_all]])
        actual[test] = yt
        scores["all"][test] = baseline[0].reshape(yt.shape)
        scores["pca"][test] = compressed[0][0].reshape(yt.shape)
        settings.append(dict(fold=fold, components=counts[k], pca_penalty=penalties[best_pca],
                             all_penalty=penalties[best_all], test_trials=len(test)))
    if not all(np.isfinite(x).all() for x in [actual, *scores.values()]) or not np.ptp(actual):
        raise Unscorable("Incomplete predictions or constant held-out target")
    return {m: metric(actual.ravel(), pred.ravel()) for m, pred in scores.items()}, settings


def analyze(session, cache):
    with np.load(cache) as z:
        epochs, owners = z["activity"], z["owner"]
        clean, report = z["trial_ids"], z["report_trials"]
        extracted = z["unit_indices"]
    s = load_session([feature_dir("meso") / f"{session}.npz"])
    if not np.array_equal(extracted, np.arange(len(s["xyz"]))):
        raise ValueError(f"{session}: the cache does not contain the full session population")
    t = s["X_task"][:, clean].astype(np.float32)
    w = s["X_wheel"][:, clean].astype(np.float32)
    ids, means, scales, basis, explained = full_session_basis(epochs, owners, t, w)
    del epochs
    vetted = np.isin(report, clean)
    counts = dict(session=session, report_trials=len(report), trials=len(clean), epoch_trials=len(np.unique(owners)),
                  n_units=len(ids), available_components=len(explained), variance_retained=explained[-1])
    task = (t[ids].transpose(1, 2, 0) - means) / scales
    wheel = (w[ids].transpose(1, 2, 0) - means) / scales
    del t, w
    wheel_gram = wheel_factors(gram_matrix(design(wheel, None, False)))
    wheel_pcs = lagged_components(wheel, basis)
    labels = [s["stim_left"], (s["choice"] == 1).astype(int), s["reward"], s["wheel_y"], s["wheel_y"]]
    rows, settings = [], []
    for i, (target, y) in enumerate(zip(TARGETS, labels)):
        try:
            binary = target in BINARY
            gram = gram_matrix(task[:, i]) if binary else wheel_gram
            pcs = task[:, i] @ basis if binary else wheel_pcs
            scores, fits = paired_scores(gram, pcs, y[clean], outer_folds(y[report], binary), vetted, target)
            rows.append(dict(session=session, target=target, **scores, delta=scores["pca"] - scores["all"], reason=""))
            settings.extend(dict(session=session, target=target, **fit) for fit in fits)
        except Unscorable as exc:
            rows.append(dict(session=session, target=target, all=None, pca=None, delta=None, reason=str(exc)))
    return {"sessions": [counts], "scores": rows, "fold_settings": settings}


def summarize(scores, fits, output):
    table = scores.groupby("target").agg(n_sessions=("delta", "count"), mean_all=("all", "mean"),
                                          mean_pca=("pca", "mean"), mean_delta=("delta", "mean"))
    table = table.join(fits.groupby("target").components.agg(median_k="median", min_k="min", max_k="max"))
    table.reindex(TARGETS).to_csv(output / "summary.csv", float_format="%.6f")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(NATURE_ONEHALF_COL_IN, 4.25), layout="constrained")
    fig.suptitle("Whole-session mesoscope PCA\n"
                 "PCA fit on all vetted trials. Decoder scores are held out.\n"
                 "Dots show sessions, diamonds show their mean, and circle areas show fold frequencies.",
                 fontsize=8)
    rng = np.random.default_rng(0)
    ax.axhline(0, lw=0.6, color="0.5")
    for i, target in enumerate(TARGETS):
        points = scores.loc[scores.target.eq(target), "delta"].dropna()
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(points)), points, s=12, color="tab:green", alpha=0.65)
        ax.plot(i, points.mean(), "D", ms=3.5, color="black")
        selected = fits.loc[fits.target.eq(target), "components"].value_counts()
        bx.scatter(np.full(len(selected), i), np.searchsorted(COUNTS, selected.index),
                   s=80 * selected / selected.sum(), color="tab:green", alpha=0.75)
    for chart, letter in ((ax, "a"), (bx, "b")):
        panel_label(chart, letter)
        style_axes(chart, categorical_x=True)
        chart.set_xlim(-0.45, len(TARGETS) - 0.55)
    ax.set_xticks(range(len(TARGETS)), [])
    bx.set_xticks(range(len(TARGETS)), LABELS)
    bx.set_yticks(range(len(COUNTS)), COUNTS)
    bx.set_ylim(-0.4, len(COUNTS) - 0.6)
    ax.set_ylabel("PCA − all-neuron score\n(ROC-AUC or $R^2$)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    bx.set_ylabel("Selected PCs")
    fig.savefig(output / "pca_whole_meso.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true", help="Checkpoint already-extracted sessions.")
    args = parser.parse_args()
    sessions = cohort(("meso",)).session.drop_duplicates()
    output = WHOLE_MESO_OUTPUT
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    results = []
    for session in sessions:
        cache = WHOLE_MESO_CACHE / "meso" / f"{session}.npz"
        if args.available and not cache.exists():
            continue
        path = checkpoints / f"{session}.json"
        if not path.exists():
            result = analyze(session, cache)
            # Pandas converts NumPy scalars and missing values to portable JSON.
            result = {key: json.loads(pd.DataFrame(value).to_json(orient="records", double_precision=15))
                      for key, value in result.items()}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(path)
            print(session, result["sessions"][0]["n_units"], "valid neurons", flush=True)
        results.append(json.loads(path.read_text()))
    if args.available:
        return
    frames = {key: pd.DataFrame([row for record in results for row in record[key]])
              for key in ("sessions", "scores", "fold_settings")}
    for key, frame in frames.items():
        frame.to_csv(output / f"{key}.csv", index=False, float_format="%.8g")
    summarize(frames["scores"], frames["fold_settings"], output)


if __name__ == "__main__":
    main()
