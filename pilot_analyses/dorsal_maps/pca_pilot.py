"""Compare trial-time-course PCA and all-neuron decoding on paired observations."""
import argparse
import json
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from common import MIN_NEURONS, bin_neurons, feature_dir
from decode_v2 import BINARY, REPORT_HEX_SIZE, TARGETS, WHEEL, ridge
from gpu_decode import CS, outer_train
from make_bwm_depth import STREAMLINE_MODALITY, streamline_depth_percent, superficial_mask
from pca_timecourses import CACHE, OUTPUT, cohort
from plotstyle import NATURE_DOUBLE_COL_IN, panel_label, style_axes
from sessions import load_session


COUNTS = (2, 5, 10, 20, 40)
LABELS = ("Stimulus side", "Choice", "Feedback", "Wheel speed", "Trial-specific\nwheel speed")
ROWS = ("meso", "bwm", STREAMLINE_MODALITY)
ROW_NAMES = ("Mesoscope", "BWM all depths", "BWM ≤50% depth")


class Unscorable(ValueError):
    """A location/target lacks enough clean samples for a paired comparison."""


def overlaps(intervals, held_out):
    """Whether each closed interval intersects any held-out neural support interval."""
    if not len(held_out):
        return np.zeros(len(intervals), bool)
    held_out = held_out[np.argsort(held_out[:, 0])]
    last = np.searchsorted(held_out[:, 0], intervals[:, 1], side="right") - 1
    right = np.maximum.accumulate(held_out[:, 1])
    return (last >= 0) & (right[last] >= intervals[:, 0])


def fit_basis(epoch, owner, support, analysis_support, features, train, test):
    held_out = np.concatenate((support[np.isin(owner, test)], analysis_support[test].reshape(-1, 2)))
    keep = np.isin(owner, train) & ~overlaps(support, held_out)
    if keep.sum() < 2:
        raise Unscorable("Insufficient training epoch bins after overlap exclusion")
    rows = epoch[keep].astype(np.float64)
    analysis = features[train].reshape(-1, features.shape[-1])
    valid = (np.isfinite(rows).all(axis=0) & np.isfinite(analysis).all(axis=0)
             & (np.ptp(analysis, axis=0) > 0))
    indices = np.flatnonzero(valid)
    rows = rows[:, valid]
    _, inverse, counts = np.unique(owner[keep], return_inverse=True, return_counts=True)
    weight = 1 / counts[inverse]
    weight /= weight.sum()
    mean = weight @ rows
    rows -= mean
    scale = np.sqrt(np.einsum("i,ij,ij->j", weight, rows, rows))
    usable = scale > 0
    if usable.sum() < MIN_NEURONS:
        raise Unscorable("Fewer than ten usable training neurons")
    indices, mean, scale = indices[usable], mean[usable], scale[usable]
    rows = rows[:, usable] / scale * np.sqrt(weight[:, None])
    cov = rows.T @ rows
    # Only the largest candidate directions are needed. No PC whitening.
    eigen, vectors = eigh(cov, subset_by_index=(max(0, len(cov) - max(COUNTS)), len(cov) - 1))
    supported = eigen > eigen[-1] * np.finfo(float).eps * max(rows.shape)
    return indices, mean, scale, vectors[:, supported][:, ::-1], int(keep.sum())


def outer_folds(y, binary):
    if binary:
        if np.bincount(y, minlength=2).min() < 5:
            raise Unscorable("Fewer than five trials in a class")
        return [(np.flatnonzero(mask), np.flatnonzero(~mask)) for mask in outer_train(y)]
    return list(ridge._folds(len(y)))


def inner_folds(y, outer, binary):
    if binary:
        if np.bincount(y[outer], minlength=2).min() < 3:
            raise Unscorable("Too few training examples for three inner folds")
        splits = StratifiedKFold(3).split(outer, y[outer])
    else:
        splits = KFold(3, shuffle=True, random_state=1).split(outer)
    return [(outer[a], outer[b]) for a, b in splits]


def ridge_predictions(X, y, test, penalties):
    """Ridge prediction path from a single eigendecomposition, with intercept."""
    xm, ym = X.mean(axis=0), y.mean()
    X, test = X - xm, test - xm
    if X.shape[1] <= X.shape[0]:
        eigen, vectors = eigh(X.T @ X)
        left, right = test @ vectors, vectors.T @ (X.T @ (y - ym))
    else:
        eigen, vectors = eigh(X @ X.T)
        left, right = (test @ X.T) @ vectors, vectors.T @ (y - ym)
    return ((left * right) @ (1 / (np.maximum(eigen, 0)[:, None] + penalties))).T + ym


def predictions(X, y, test, penalties, binary):
    if binary:
        return np.stack([
            LogisticRegression(C=c, class_weight="balanced", max_iter=1000, tol=1e-7)
            .fit(X, y).decision_function(test) for c in penalties
        ])
    return ridge_predictions(X, y, test, penalties)


def split_inputs(data, features, y, target, train, test, *, protected=None):
    protected = test if protected is None else protected
    indices, mean, scale, vectors, count = fit_basis(
        data["activity"], data["owner"], data["epoch_support"], data["analysis_support"], features, train, protected)
    X = (features[train][..., indices] - mean) / scale
    T = (features[test][..., indices] - mean) / scale
    if not np.isfinite(T).all():
        raise Unscorable("Nonfinite held-out decoder features")
    y_train, y_test = y[train], y[test]
    if target == "wheel_trial":
        average = y_train.mean(axis=0)
        y_train, y_test = y_train - average, y_test - average
    return X, T, y_train.ravel(), y_test.ravel(), vectors, count


def design(X, basis, binary):
    if basis is not None:
        X = X @ basis
    if binary:
        return X
    X = ridge.lagged(X, WHEEL["lags"])
    return X.reshape(-1, X.shape[-1])


def fold_scores(data, features, y, target, *, folds=None):
    binary = target in BINARY
    metric = roc_auc_score if binary else r2_score
    penalties = np.asarray(CS if binary else ridge.ALPHAS)
    outputs = {"all": np.full(y.shape, np.nan), "pca": np.full(y.shape, np.nan)}
    actual = np.full(y.shape, np.nan)
    settings = []
    folds = outer_folds(y, binary) if folds is None else folds
    for fold, (train, test) in enumerate(folds):
        if not len(test):
            raise Unscorable("No vetted trials remain in an outer test fold")
        # Keep outer test support out of every inner preprocessing fit too.
        inputs = [split_inputs(data, features, y, target, a, b, protected=np.r_[b, test])
                  for a, b in inner_folds(y, train, binary)]
        outer = split_inputs(data, features, y, target, train, test)
        supported = min(d[4].shape[1] for d in [outer, *inputs])
        counts = [k for k in COUNTS if k <= supported]
        if not counts:
            raise Unscorable("Fewer than two supported PCs across training splits")
        candidates = [None, *counts]
        validation = np.zeros((len(candidates), len(penalties)))
        for X, T, yt, yv, vectors, _ in inputs:
            if np.ptp(yv) <= 0:
                raise Unscorable("Validation target has no variation")
            for i, k in enumerate(candidates):
                basis = vectors[:, :k] if k else None
                pred = predictions(design(X, basis, binary), yt, design(T, basis, binary), penalties, binary)
                validation[i] += [metric(yv, p) for p in pred]
        best_all = np.argmax(validation[0])
        row, best_pca = np.unravel_index(np.argmax(validation[1:]), validation[1:].shape)
        k = counts[row]
        X, T, yt, yv, vectors, n_bins = outer
        actual[test] = yv.reshape(actual[test].shape)
        for method, basis, best in (("all", None, best_all), ("pca", vectors[:, :k], best_pca)):
            pred = predictions(design(X, basis, binary), yt, design(T, basis, binary), penalties[[best]], binary)
            outputs[method][test] = pred.reshape(actual[test].shape)
        settings.append(dict(fold=fold, components=k, all_penalty=penalties[best_all],
                             pca_penalty=penalties[best_pca], train_neurons=X.shape[-1],
                             train_epoch_bins=n_bins, test_trials=len(test)))
    if not all(np.isfinite(p).all() for p in [actual, *outputs.values()]) or np.ptp(actual) <= 0:
        raise Unscorable("Incomplete predictions or constant held-out target")
    return {m: metric(actual.ravel(), p.ravel()) for m, p in outputs.items()}, settings


@lru_cache(maxsize=1)
def load_recording(modality, session, unit_id):
    with np.load(CACHE / modality / f"{unit_id}.npz") as z:
        data = dict(z)
    s = load_session([feature_dir(modality) / f"{unit_id}.npz"])
    if data["trial_ids"][-1] >= len(s["choice"]) or not np.isin(data["trial_ids"], data["report_trials"]).all():
        raise ValueError(f"{session}: trial IDs differ from the extracted epochs.")
    return s, data


def locations(item):
    unit_id = item.session if item.modality == "meso" else item.location
    s, data = load_recording(item.modality, item.session, unit_id)
    indices = data["unit_indices"]
    if item.modality == "meso":
        keys = bin_neurons(s["xyz"][indices], size=REPORT_HEX_SIZE)
        yield "meso", s, data, keys == int(item.location)
    else:
        yield "bwm", s, data, np.ones(len(indices), bool)
        if item.shallow:
            shallow = superficial_mask(streamline_depth_percent(s["xyz"][indices]))
            with np.load(feature_dir(STREAMLINE_MODALITY) / f"{unit_id}.npz") as expected:
                np.testing.assert_array_equal(s["xyz"][indices][shallow], expected["xyz"])
                np.testing.assert_array_equal(s["atlas_id"][indices][shallow], expected["atlas_id"])
            yield STREAMLINE_MODALITY, s, data, shallow


def paired_rows(item, modality, s, data, chosen):
    indices = data["unit_indices"][chosen]
    ids, original = data["trial_ids"], data["report_trials"]
    vetted = np.isin(original, ids)
    vetted_index = np.cumsum(vetted) - 1
    data = {**data, "activity": data["activity"][:, chosen]}
    task = s["X_task"][np.ix_(indices, ids)].transpose(1, 2, 0)
    wheel = s["X_wheel"][np.ix_(indices, ids)].transpose(1, 2, 0)
    targets = [s["stim_left"], (s["choice"] == 1).astype(int), s["reward"], s["wheel_y"], s["wheel_y"]]
    rows, settings = [], []
    for i, (target, y) in enumerate(zip(TARGETS, targets)):
        key = dict(modality=modality, session=item.session, location=item.location, target=target)
        try:
            folds = [(vetted_index[train[vetted[train]]], vetted_index[test[vetted[test]]])
                     for train, test in outer_folds(y[original], target in BINARY)]
            scores, folds = fold_scores(data, task[:, i] if i < len(BINARY) else wheel, y[ids], target, folds=folds)
            rows.append(dict(**key, **scores, delta=scores["pca"] - scores["all"], reason=""))
            settings.extend(dict(**key, **f) for f in folds)
        except Unscorable as exc:
            rows.append(dict(**key, all=np.nan, pca=np.nan, delta=np.nan, reason=str(exc)))
    return rows, settings


def summarize(scores, settings):
    valid = scores.dropna(subset=["delta"])
    session = valid.groupby(["modality", "target", "session"], as_index=False)[["all", "pca", "delta"]].mean()
    by_target = ["modality", "target"]
    summary = scores.groupby(by_target).agg(n_requested=("delta", "size"), n_locations=("delta", "count"))
    metrics = session.groupby(by_target).agg(n_sessions=("delta", "size"), mean_all=("all", "mean"),
                                              mean_pca=("pca", "mean"), mean_delta=("delta", "mean"))
    if len(settings):
        counts = settings.groupby(by_target).components.agg(median_k="median", min_k="min", max_k="max")
        metrics = metrics.join(counts)
    summary.join(metrics).to_csv(OUTPUT / "summary.csv", float_format="%.6f")
    fig, axes = plt.subplots(2, 3, figsize=(NATURE_DOUBLE_COL_IN, 4.5), layout="constrained", sharey="row")
    fig.suptitle("Trial-time-course PCA versus all-neuron decoding\n"
                 "Dots show sessions, diamonds show their mean, and circle areas show fold frequencies.",
                 fontsize=8)
    rng = np.random.default_rng(0)
    for col, (m, name) in enumerate(zip(ROWS, ROW_NAMES)):
        ax, bx = axes[:, col]
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(name)
        for i, target in enumerate(TARGETS):
            points = session.loc[session.modality.eq(m) & session.target.eq(target), "delta"]
            if len(points):
                ax.scatter(i + rng.uniform(-0.14, 0.14, len(points)), points, s=9, color="tab:blue", alpha=0.55)
                ax.plot(i, points.mean(), "D", ms=3.5, color="black")
                ks = settings.loc[settings.modality.eq(m) & settings.target.eq(target), "components"]
                count = ks.value_counts()
                bx.scatter(np.full(len(count), i), np.searchsorted(COUNTS, count.index),
                           s=65 * count / count.sum(),
                           color="tab:blue", alpha=0.7)
        for row, chart in enumerate((ax, bx)):
            panel_label(chart, "abcdef"[row * 3 + col], x=-0.10)
            style_axes(chart, categorical_x=True)
            chart.set_xlim(-0.45, 4.45)
            chart.set_xticks(range(5), LABELS if row else [], rotation=28, ha="right")
        bx.set_yticks(range(len(COUNTS)), COUNTS)
        bx.set_ylim(-0.4, len(COUNTS) - 0.6)
    axes[0, 0].set_ylabel("PCA − all-neuron score\n(ROC-AUC or $R^2$)")
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[1, 0].set_ylabel("Selected PCs")
    fig.savefig(OUTPUT / "pca_pilot.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=("meso", "bwm"),
                        help="Score this modality and checkpoint each observation.")
    parser.add_argument("--available", action="store_true", help="Checkpoint recordings already extracted.")
    args = parser.parse_args()
    if args.available and not args.modality:
        parser.error("--available requires --modality")
    selected = cohort()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.modality:
        selected = selected.loc[selected.modality.eq(args.modality)]
    else:
        selected.to_csv(OUTPUT / "cohort.csv", index=False)
    checkpoints = OUTPUT / "checkpoints_v2"
    checkpoints.mkdir(exist_ok=True)
    rows, settings = [], []
    trial_coverage = []
    for item in selected.itertuples(index=False):
        unit_id = item.session if item.modality == "meso" else item.location
        if args.available and not (CACHE / item.modality / f"{unit_id}.npz").exists():
            continue
        path = checkpoints / f"{item.modality}_{item.session}_{item.location}.json"
        if path.exists():
            cached = json.loads(path.read_text())
        else:
            results, fits = [], []
            for modality, s, data, chosen in locations(item):
                result, folds = paired_rows(item, modality, s, data, chosen)
                results.extend(result)
                fits.extend(folds)
                print(modality, item.session, item.location,
                      sum(np.isfinite(r["delta"]) for r in result), "paired targets", flush=True)
            cached = {key: json.loads(pd.DataFrame(values).to_json(orient="records", double_precision=15))
                      for key, values in (("scores", results), ("settings", fits))}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cached))
            tmp.replace(path)
        rows.extend(cached["scores"])
        settings.extend(cached["settings"])
        with np.load(CACHE / item.modality / f"{unit_id}.npz") as z:
            trial_coverage.append(dict(modality=item.modality, session=item.session, location=item.location,
                                       report_trials=len(z["report_trials"]), vetted_trials=len(z["trial_ids"])))
    if args.modality:
        return
    scores = pd.DataFrame(rows)
    folds = pd.DataFrame(settings)
    pd.DataFrame(trial_coverage).to_csv(OUTPUT / "trial_coverage.csv", index=False)
    scores.to_csv(OUTPUT / "scores.csv", index=False, float_format="%.8g")
    folds.to_csv(OUTPUT / "fold_settings.csv", index=False, float_format="%.8g")
    summarize(scores, folds)


if __name__ == "__main__":
    main()
