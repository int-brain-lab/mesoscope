"""Build matched mesoscope decoding maps for 5, 20, and 50 PCs."""
import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import bin_neurons, feature_dir
from decode_v2 import BINARY, OUT_V2, REPORT_HEX_MIN_NEURONS, REPORT_HEX_SIZE, TARGETS, WHEEL, ridge, valid_pools
from gpu_decode import decode_binary
from maps import map_grid
from maps_v2 import CHANCE, REPORT_CMAP, TITLE, SUBJ, load_matched_modality, opacity, score_norm
from pca_pilot import Unscorable, outer_folds
from pca_timecourses import WHOLE_MESO_CACHE
from pca_whole_meso import full_session_basis
from sessions import load_session


COUNTS = (5, 20, 50)
OUTPUT = OUT_V2 / "pca_meso_maps"
LIMIT = max(COUNTS)
ALL = "all"
LOCAL_STEM = "pca_meso_maps"
SHARED_STEM = "pca_meso_shared_basis"
KEYS = ["target", "session", "hex"]


def local_projection(epoch, owner, task, wheel):
    ids, means, scale, basis, _ = full_session_basis(epoch, owner, task, wheel, max_components=LIMIT)
    if basis.shape[1] < LIMIT:
        raise Unscorable("PCA rank below 50")
    return project(task, wheel, ids, means, scale, basis)


def project(task, wheel, ids, means, scale, basis):
    return tuple(((X[ids].transpose(1, 2, 0) - means) / scale) @ basis for X in (task, wheel))


def spatial_pc_features(s, epoch, owner, trial_ids, locations, basis_scope):
    task = s["X_task"][:, trial_ids].astype(np.float32)
    wheel = s["X_wheel"][:, trial_ids].astype(np.float32)
    hexes = bin_neurons(s["xyz"], size=REPORT_HEX_SIZE)
    if basis_scope == "session":
        ids, means, scale, basis, _ = full_session_basis(epoch, owner, task, wheel, max_components=LIMIT)
        if basis.shape[1] < LIMIT:
            return {}
    features = {}
    for loc in locations:
        try:
            if basis_scope == "hex":
                mask = hexes == loc
                result = local_projection(epoch[:, mask], owner, task[mask], wheel[mask])
            else:
                mask = hexes[ids] == loc
                if mask.sum() < LIMIT:
                    continue
                result = project(task, wheel, ids[mask], means[mask], scale[mask], basis[mask])
            features[loc] = result
        except Unscorable:
            continue
    return features


def retained_folds(labels, report_ids, trial_ids, binary):
    retained = np.isin(report_ids, trial_ids)
    positions = np.cumsum(retained) - 1
    folds = [(positions[train[retained[train]]], positions[test[retained[test]]])
             for train, test in outer_folds(labels[report_ids], binary)]
    if any(not len(test) or (binary and np.bincount(labels[trial_ids][train], minlength=2).min() < 3)
           for train, test in folds):
        raise Unscorable("Too few vetted trials in a decoder fold")
    return folds


def score_session(session, eligible, cache, basis_scope):
    s = load_session([feature_dir("meso") / f"{session}.npz"])
    with np.load(cache) as z:
        if not np.array_equal(z["unit_indices"], np.arange(len(s["xyz"]))):
            raise ValueError(f"{session}: incomplete whole-session neuron cache")
        trial_ids, report_ids = z["trial_ids"], z["report_trials"]
        data = spatial_pc_features(s, z["activity"], z["owner"], trial_ids, eligible.hex.unique(), basis_scope)
    labels = (s["stim_left"], (s["choice"] == 1).astype(int), s["reward"], s["wheel_y"], s["wheel_y"])
    rows = []
    for i, (target, y) in enumerate(zip(TARGETS, labels)):
        binary = target in BINARY
        locations = [loc for loc in eligible.loc[eligible.target.eq(target), "hex"] if loc in data]
        if not locations:
            continue
        try:
            folds = retained_folds(y, report_ids, trial_ids, binary)
        except Unscorable:
            continue
        inputs = np.concatenate([data[loc][0][:, i] if binary else data[loc][1] for loc in locations], axis=-1)
        for k in COUNTS:
            pools = [LIMIT * j + np.arange(k) for j in range(len(locations))]
            if binary:
                scores = decode_binary(inputs, pools, y[trial_ids], folds=folds, roc_auc=True, standardize=False)
            else:
                mode = "speed" if target == "wheel" else "residual"
                scores = ridge.decode(inputs, pools, y[trial_ids], target=mode, folds=folds,
                                      standardize=False, **WHEEL)
            rows.extend(dict(session=session, hex=int(loc), target=target, k=k, score=float(value),
                             trials=len(trial_ids)) for loc, value in zip(locations, scores) if np.isfinite(value))
    return rows


def refit_full_decoders(session, keys):
    s = load_session([feature_dir("meso") / f"{session}.npz"])
    with np.load(WHOLE_MESO_CACHE / "meso" / f"{session}.npz") as z:
        ids, report_ids = z["trial_ids"], z["report_trials"]
    vetted = {**s, "X_task": s["X_task"][:, ids], "X_wheel": s["X_wheel"][:, ids], "wheel_y": s["wheel_y"][ids]}
    hexes = bin_neurons(s["xyz"], size=REPORT_HEX_SIZE)
    labels = (s["stim_left"], (s["choice"] == 1).astype(int), s["reward"], s["wheel_y"], s["wheel_y"])
    rows = []
    for i, (target, y) in enumerate(zip(TARGETS, labels)):
        locations = keys.loc[keys.target.eq(target), "hex"].tolist()
        binary = target in BINARY
        pools = valid_pools(vetted, [np.flatnonzero(hexes == loc) for loc in locations], target)
        kept = [(loc, pool) for loc, pool in zip(locations, pools) if len(pool) >= REPORT_HEX_MIN_NEURONS]
        if not kept:
            continue
        locations, pools = zip(*kept)
        folds = retained_folds(y, report_ids, ids, binary)
        if binary:
            scores = decode_binary(vetted["X_task"][:, :, i].T, list(pools), y[ids], folds=folds, roc_auc=True)
        else:
            mode = "speed" if target == "wheel" else "residual"
            scores = ridge.decode(vetted["X_wheel"].transpose(1, 2, 0), list(pools), y[ids], target=mode,
                                  folds=folds, **WHEEL)
        rows.extend(dict(session=session, hex=loc, target=target, score=value)
                    for loc, value in zip(locations, scores) if np.isfinite(value))
    return rows


def matched_full_scores(scores):
    index = KEYS
    observations = scores.drop_duplicates(index)[index + ["trials"]]
    report, _ = load_matched_modality("meso")
    full = observations.merge(report[index + ["all", "n_trials"]], on=index, validate="one_to_one")
    if len(full) != len(observations):
        raise ValueError("Missing full decoder scores for matched observations.")
    same_trials = full.trials.eq(full.n_trials)
    rows = []
    for session, keys in full.loc[~same_trials].groupby("session"):
        rows.extend(refit_full_decoders(session, keys))
        print(session, "matched all-neuron scores refit", flush=True)
    cached = full.loc[same_trials, index + ["all"]].rename(columns={"all": "score"})
    return pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)


def aggregate_panels(scores, full):
    panels = {}
    rows = {k: scores.loc[scores.k.eq(k)] for k in COUNTS}
    rows[ALL] = full
    for k, table in rows.items():
        panels[k] = []
        for target in TARGETS:
            subset = table.loc[table.target.eq(target)]
            marks = subset.assign(mouse=subset.session.map(SUBJ)).groupby("hex").agg(
                score=("score", "mean"), animals=("mouse", "nunique"))
            panels[k].append((marks.index, marks.score.to_numpy(), opacity(marks.animals)))
    return panels


def render(scores, sessions, basis_scope, eligible, *, preview=False):
    shared = scores.groupby(KEYS).k.nunique().eq(len(COUNTS))
    keep = pd.MultiIndex.from_frame(scores[KEYS]).isin(shared[shared].index)
    scores = scores.loc[keep].copy()
    if basis_scope == "session":
        reference = pd.read_parquet(OUTPUT / f"{LOCAL_STEM}_scores.pqt").merge(
            eligible[KEYS], on=KEYS, validate="many_to_one")
        full_reference = pd.read_parquet(OUTPUT / f"{LOCAL_STEM}_all_neurons.pqt").merge(
            eligible[KEYS], on=KEYS, validate="one_to_one")
        cols = KEYS + ["k", "trials"]
        scores = scores.merge(reference[cols], on=cols, validate="one_to_one")
        if not preview and len(scores) != len(reference):
            raise ValueError(f"Missing {len(reference) - len(scores)} shared-basis scores from the S9 cohort.")
        full = full_reference.merge(scores[KEYS].drop_duplicates(), on=KEYS, validate="one_to_one")
        scale_panels = aggregate_panels(reference, full_reference)
    else:
        full = matched_full_scores(scores)
        matched = pd.MultiIndex.from_frame(full[KEYS])
        scores = scores.loc[pd.MultiIndex.from_frame(scores[KEYS]).isin(matched)]
        scale_panels = None
    if set(scores.target) != set(TARGETS):
        raise ValueError("The matched PCA maps need coverage for every target.")
    coverage = scores.groupby("target").agg(sessions=("session", "nunique"), bins=("hex", "nunique"))
    coverage["session_bins"] = scores.drop_duplicates(KEYS).groupby("target").size()
    name = LOCAL_STEM if basis_scope == "hex" else SHARED_STEM
    if preview:
        name += "_preview"
    scores.to_parquet(OUTPUT / f"{name}_scores.pqt", index=False)
    full.to_parquet(OUTPUT / f"{name}_all_neurons.pqt", index=False)
    coverage.to_csv(OUTPUT / f"{name}_coverage.csv")
    panels = aggregate_panels(scores, full)
    limits = panels if scale_panels is None else scale_panels
    norms = [score_norm([limits[k][i][1] for k in limits], CHANCE[t]) for i, t in enumerate(TARGETS)]
    scope = ("PCA was fit independently for each session and hexagon." if basis_scope == "hex" else
             "One PCA basis was fit across all valid neurons per session. Each decoder used the contribution "
             "of that hexagon's neurons to the shared components.")
    captions = [TITLE[t].replace("\n", " ") + "." for t in TARGETS]
    intro = (
        f"Mesoscope decoding with 5, 20 or 50 principal components or all neurons in 0.5\\,mm hexagons. {scope} "
        "PCA used all vetted trial epochs, including neural activity from the decoder test trials. "
        "Decoder fits and regularization used training trials only. All four rows use the same vetted trials "
        f"and session--hexagon pairs per target, with at least {REPORT_HEX_MIN_NEURONS} valid neurons "
        "and support for 50 components. Colors start at chance and share limits per "
        "target. Opacity reaches full at four animals. Hemispheres were folded onto the right. "
        f"The maps show {scores.session.nunique()} mesoscope sessions with valid scores "
        f"from {sessions} processed sessions."
    )
    if preview:
        intro = "Partial-cohort preview. " + intro
    if basis_scope == "session":
        intro += " The color limits and all-neuron reference match the local-basis maps in Fig.~S9."
    map_grid(panels, [TITLE[t] for t in TARGETS], ["ROC-AUC"] * 3 + ["$R^2$"] * 2, norms, name, captions,
             name, intro, rows=tuple(panels), row_names={**{k: f"{k} PCs" for k in COUNTS}, ALL: "All neurons"},
             size=REPORT_HEX_SIZE,
             out_dir=OUTPUT, cmap=plt.get_cmap(REPORT_CMAP), cbar_format="%.2f",
             cbar_ticks=[np.linspace(n.vmin, n.vmax, 3) for n in norms])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", choices=("hex", "session"), default="hex")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--available", action="store_true", help="Score all available recordings and save checkpoints.")
    mode.add_argument("--follow", action="store_true", help="Wait for extraction while scoring finished recordings.")
    mode.add_argument("--preview", action="store_true", help="Render only already-completed checkpoints as a preview.")
    args = parser.parse_args()
    full, _ = load_matched_modality("meso")
    sessions = sorted(full.session.unique())
    eligible = full[KEYS].drop_duplicates()
    if args.basis == "session":
        reference = pd.read_parquet(OUTPUT / f"{LOCAL_STEM}_scores.pqt", columns=KEYS).drop_duplicates()
        eligible = eligible.merge(reference, on=KEYS, validate="one_to_one")
    by_session = dict(tuple(eligible.groupby("session")))
    checkpoints = OUTPUT / f"checkpoints_{args.basis}"
    checkpoints.mkdir(parents=True, exist_ok=True)
    while True:
        pending = []
        for session in sessions:
            path = checkpoints / f"{session}.json"
            if path.exists():
                continue
            cache = WHOLE_MESO_CACHE / "meso" / f"{session}.npz"
            if not cache.exists() or args.preview:
                pending.append(session)
                continue
            rows = score_session(session, by_session[session], cache, args.basis) if session in by_session else []
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows))
            tmp.replace(path)
            print(session, len(rows), "scores", flush=True)
        if not pending or not args.follow:
            break
        time.sleep(15)
    if args.available:
        return
    if pending and not args.preview:
        raise FileNotFoundError(f"{len(pending)} mesoscope sessions still need time-course extraction.")
    rows = [row for path in sorted(checkpoints.glob("*.json")) if path.stem in sessions
            for row in json.loads(path.read_text())]
    scores = pd.DataFrame(rows, columns=[*KEYS, "k", "score", "trials"])
    scores = scores.merge(eligible, on=KEYS, validate="many_to_one")
    render(scores, len(sessions) - len(pending), args.basis, eligible, preview=args.preview)


if __name__ == "__main__":
    main()
