"""Extract neural time courses for the fixed dorsal-map PCA pilot cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import (FEATURE_ROOT, bin_neurons, feature_dir, isocortex_mask, spike_window_rates,
                    task_intervals, trial_labels, trial_mask)
from decode_v2 import MIN_TRIALS, OUT_V2, REPORT_HEX_SIZE, TARGETS, apply_coverage
from extract_meso import SkipFOV, fov_features
from make_bwm_depth import STREAMLINE_MODALITY
from maps_v2 import load_matched_modality


CACHE = FEATURE_ROOT / "pca_pilot_v2"
OUTPUT = OUT_V2 / "pca_pilot"
WHOLE_MESO_CACHE = FEATURE_ROOT / "pca_whole_meso_v1"
WHOLE_MESO_OUTPUT = OUT_V2 / "pca_whole_meso"
SEED = 0
BIN_SECONDS = 0.2


def spread(frame, n, by, rng):
    """Seeded selection within strata ordered by neuron count."""
    order = frame.sort_values(by, kind="stable")
    return pd.concat([order.iloc[[rng.choice(group)]]
                      for group in np.array_split(np.arange(len(order)), min(n, len(order)))])


def cohort(modalities=("meso", "bwm")):
    rng = np.random.default_rng(SEED)
    rows = []
    for modality, location in (("meso", "hex"), ("bwm", "pid")):
        if modality not in modalities:
            continue
        all_scores, _ = load_matched_modality(modality)
        pools = all_scores.groupby(["session", location]).agg(
            targets=("target", "nunique"), units=("n_neurons", "median")).reset_index()
        pools = pools.loc[pools.targets.eq(len(TARGETS))]
        groups = pools.groupby("session", sort=True)
        sessions = spread(groups.units.median().reset_index(), 8, "units", rng)
        if len(sessions) != 8:
            raise ValueError(f"Need eight eligible {modality} sessions.")
        for session in sessions.session:
            group = groups.get_group(session)
            subset = spread(group, 4, "units", rng) if modality == "meso" else group.iloc[[rng.integers(len(group))]]
            for item in subset.itertuples():
                rows.append(dict(modality=modality, session=session, location=str(getattr(item, location)),
                                 units=item.units))
    out = pd.DataFrame(rows)
    out["shallow"] = False
    if "bwm" in modalities:
        shallow, _ = load_matched_modality(STREAMLINE_MODALITY)
        complete = shallow.groupby("pid").target.nunique().eq(len(TARGETS))
        out["shallow"] = out.modality.eq("bwm") & out.location.isin(complete.index[complete])
    return out


def epoch_intervals(trials, mask):
    start = trials["stimOn_times"][mask]
    stop = trials["feedback_times"][mask] + 0.3
    counts = np.maximum(np.floor((stop - start) / BIN_SECONDS + 1e-9).astype(int), 0)
    owner = np.repeat(np.arange(len(start)), counts)
    bins = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
    left = start[owner] + BIN_SECONDS * bins
    return np.column_stack((left, left + BIN_SECONDS)), owner


def trial_geometry(trials):
    """The task events must fall in their own recorded trial, in chronological order."""
    start, stop = trials["intervals"].T
    stim, move, feedback = (trials[k] for k in ("stimOn_times", "firstMovement_times", "feedback_times"))
    return (start <= stim) & (stim <= move) & (move <= feedback) & (feedback <= stop)


def covered_trial_ids(session, modality, choices):
    """Indices in the report feature arrays after imaging trial-coverage QC."""
    return apply_coverage(session, {"ids": np.arange(len(choices)), "choice": choices}, modality)["ids"]


def save_cache(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    tmp.replace(path)


def interpolation_support(intervals, times, offsets):
    """Bounds of raw interpolation samples, unioned across the retained ROI planes."""
    low, high = intervals[:, 0].copy(), intervals[:, 1].copy()
    covered = np.ones(len(intervals), bool)
    for offset in offsets:
        i = np.searchsorted(times, intervals - offset)
        low = np.minimum(low, times[np.clip(i[:, 0] - 1, 0, len(times) - 1)] + offset)
        high = np.maximum(high, times[np.clip(i[:, 1], 0, len(times) - 1)] + offset)
        covered &= (intervals[:, 0] >= times[0] + offset) & (intervals[:, 1] <= times[-1] + offset)
    return np.column_stack((low, high)), covered


class LocalMeso:
    """Read-only ALF source with the small ONE interface used by the extractor."""

    def __init__(self, path, fallback=None):
        self.path = path
        self.fallback = fallback

    def eid2path(self, eid):
        return self.path

    def list_collections(self, eid, *, collection):
        roots = (self.path,) if self.fallback is None else (self.path, self.fallback)
        return sorted({p.relative_to(root).as_posix()
                       for root in roots for p in root.glob(collection) if p.is_dir()})

    def list_datasets(self, eid, *, collection):
        roots = (self.path,) if self.fallback is None else (self.path, self.fallback)
        return sorted({p.relative_to(root).as_posix()
                       for root in roots for p in (root / collection).glob("*") if p.is_file()})

    def load_dataset(self, eid, dataset, *, collection, download_only=False):
        path = self.path / collection / dataset
        if self.fallback is not None and not path.is_file():
            path = self.fallback / collection / dataset
        if not path.is_file():
            raise FileNotFoundError(path)
        return path if download_only else np.load(path)

    def load_object(self, eid, obj, *, collection):
        from one.alf.io import load_object

        return load_object(self.path / collection, obj)


def meso_samples(one, eid, original, intervals):
    from iblatlas.regions import BrainRegions

    fovs = sorted(one.list_collections(eid, collection="alf/FOV_*"), key=lambda c: int(c[-2:]))
    names = {f: {d.rsplit("/", 1)[-1] for d in one.list_datasets(eid, collection=f)} for f in fovs}
    positions = f"mpciROIs.{original['xyz_source']}.npy"
    regions = BrainRegions()
    support = intervals.copy()
    covered = np.ones(len(intervals), bool)
    samples, xyz, ids = [], [], []
    session_path = one.eid2path(eid)
    cleanup = not isinstance(one, LocalMeso)
    prior = set(session_path.rglob("mpci.ROIActivity*.npy")) if cleanup else set()
    skipped = {entry.split(":", 1)[0] for entry in original["skipped_fovs"]}
    try:
        for fov in fovs:
            if fov.rsplit("/", 1)[-1] in skipped:
                continue
            try:
                X, coord, atlas, signal, timing = fov_features(
                    one, eid, fov, names[fov], regions, intervals[None], positions, timing=True)
                if signal != str(original["signal"]):
                    raise ValueError(f"Signal differs from the report for {eid}, {fov}.")
                samples.append(X[:, 0])
                xyz.append(coord / 1000)
                ids.append(atlas)
                bounds, complete = interpolation_support(intervals, *timing)
                support[:, 0] = np.minimum(support[:, 0], bounds[:, 0])
                support[:, 1] = np.maximum(support[:, 1], bounds[:, 1])
                covered &= complete
            except SkipFOV as exc:
                raise ValueError(f"Previously included FOV unavailable for {eid}, {fov}.") from exc
    finally:
        if cleanup:
            for path in set(session_path.rglob("mpci.ROIActivity*.npy")) - prior:
                path.unlink(missing_ok=True)
    return np.concatenate(samples), np.concatenate(xyz), np.concatenate(ids), support, covered


def bwm_samples(one, pid, intervals):
    from brainwidemap import load_good_units
    from iblatlas.regions import BrainRegions

    eid, probe = one.pid2eid(pid)
    path = one.eid2path(eid) / "alf" / probe
    prior = set(path.rglob("*pikes*"))
    try:
        spikes, clusters = load_good_units(one, pid)
        keep = isocortex_mask(clusters.atlas_id.to_numpy(), BrainRegions())
        units = clusters.loc[keep]
        X = spike_window_rates(spikes["times"], spikes["clusters"], units.index.to_numpy(), intervals[None])
        xyz = units[["x", "y", "z"]].to_numpy() * 1000
        return X[:, 0], xyz, units.atlas_id.to_numpy(), intervals, np.ones(len(intervals), bool)
    finally:
        for downloaded in set(path.rglob("*pikes*")) - prior:
            downloaded.unlink(missing_ok=True)


def extract(one, modality, session, location, *, hexes=None, cache=CACHE):
    unit_id = session if modality == "meso" else location
    path = cache / modality / f"{unit_id}.npz"
    if path.exists() and hexes is None:
        return path
    if path.exists():
        with np.load(feature_dir(modality) / f"{unit_id}.npz") as feature, np.load(path) as cached:
            keys = bin_neurons(feature["xyz"], size=REPORT_HEX_SIZE)
            needed = np.flatnonzero(np.isin(keys, hexes))
            if np.isin(needed, cached["unit_indices"]).all():
                return path
    with np.load(feature_dir(modality) / f"{unit_id}.npz") as z:
        original = dict(z)
    collection = str(original["task_collection"]) if modality == "meso" else "alf"
    trials = one.load_object(session, "trials", collection=collection)
    mask = trial_mask(trials)
    labels = trial_labels(trials, mask)
    for key, value in labels.items():
        np.testing.assert_array_equal(original[key], value, err_msg=f"{unit_id}: {key}")
    report_trials = covered_trial_ids(session, modality, labels["choice"])
    good = trial_geometry(trials)
    trial_ids = report_trials[good[mask][report_trials]]
    if len(trial_ids) < MIN_TRIALS:
        raise ValueError(f"{session}: insufficient covered trials")
    use_epochs = mask & good
    epochs, owners = epoch_intervals(trials, use_epochs)
    owners = np.flatnonzero(good[mask])[owners]
    analysis = task_intervals(trials, mask, modality)
    intervals = np.concatenate((epochs, analysis.reshape(-1, 2)))
    if modality == "meso":
        X, xyz, ids, support, covered = meso_samples(one, session, original, intervals)
    else:
        X, xyz, ids, support, covered = bwm_samples(one, location, intervals)
    np.testing.assert_allclose(xyz, original["xyz"], rtol=0, atol=1e-6, err_msg=unit_id)
    np.testing.assert_array_equal(ids, original["atlas_id"], err_msg=unit_id)
    n_epoch = len(epochs)
    check = X[:, n_epoch:].reshape(len(X), *analysis.shape[:2])
    np.testing.assert_allclose(check[:, :, :3], original["X_task"], atol=1e-5, rtol=1e-5, err_msg=unit_id)
    np.testing.assert_allclose(check[:, :, 3:].astype(np.float16), original["X_wheel"],
                               atol=1e-4, rtol=1e-4, err_msg=unit_id)
    epoch_rows = np.isin(owners, trial_ids) & covered[:n_epoch]
    new_owner = np.searchsorted(trial_ids, owners[epoch_rows])
    indices = np.arange(len(X))
    if hexes is not None:
        bins = bin_neurons(xyz, size=REPORT_HEX_SIZE)
        indices = indices[np.isin(bins, hexes)]
    epoch_activity = X[:, :n_epoch]
    if hexes is not None:
        epoch_activity = epoch_activity[indices]
    save_cache(path, activity=epoch_activity[:, epoch_rows].T,
               owner=new_owner, epoch_support=support[:n_epoch][epoch_rows],
               analysis_support=support[n_epoch:].reshape(analysis.shape)[trial_ids],
               trial_ids=trial_ids, report_trials=report_trials, unit_indices=indices)
    return path


def extract_job(job):
    from one.api import ONE

    modality, session, selected, whole_meso, subjects = job
    try:
        one = ONE(base_url="https://alyx.internationalbrainlab.org", silent=True, cache_rest=None)
        options = dict(hexes=np.array(selected, dtype=int) if modality == "meso" and not whole_meso else None,
                       cache=WHOLE_MESO_CACHE if whole_meso else CACHE)
        source = one
        session_cache = options["cache"] / modality / f"{session if modality == 'meso' else selected[0]}.npz"
        if modality == "meso" and subjects is not None and not session_cache.exists():
            local_path = subjects.joinpath(*one.eid2path(session).parts[-3:])
            if local_path.is_dir():
                source = LocalMeso(local_path)
        try:
            path = extract(source, modality, session, selected[0], **options)
        except Exception as exc:
            if source is one:
                raise
            print(modality, session, "local ALF validation failed; retrying with ONE:", type(exc).__name__,
                  flush=True)
            source = one
            path = extract(one, modality, session, selected[0], **options)
        if source is not one:
            print(modality, session, "local ALF checked", flush=True)
        print(modality, session, path.name, flush=True)
    except Exception as exc:
        print(modality, session, repr(exc), flush=True)
        return (modality, session, str(exc))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--modality", choices=("meso", "bwm"))
    mode.add_argument("--whole-meso", action="store_true", help="Cache all neurons for each mesoscope pilot session.")
    mode.add_argument("--all-meso", action="store_true", help="Cache all neurons for every mesoscope map session.")
    parser.add_argument("--jobs", type=int, default=1, help="Independent recording extractions to run at once.")
    parser.add_argument("--subjects", type=Path, help="Prefer a read-only ALF Subjects share for mesoscope traces.")
    parser.add_argument("--session", action="append", help="Extract only a listed session from the selected cohort.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    whole_meso = args.whole_meso or args.all_meso
    if args.all_meso:
        scores, _ = load_matched_modality("meso")
        selected = scores[["session"]].drop_duplicates().sort_values("session").assign(modality="meso", location="")
    else:
        selected = cohort(("meso",) if whole_meso else ("meso", "bwm"))
    if not args.modality and not whole_meso:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        selected.to_csv(OUTPUT / "cohort.csv", index=False)
    if args.modality:
        selected = selected.loc[selected.modality.eq(args.modality)]
    if args.session:
        selected = selected.loc[selected.session.isin(args.session)]
        if set(selected.session) != set(args.session):
            parser.error("Every --session must belong to the selected cohort")
    if args.subjects is not None and not args.subjects.is_dir():
        parser.error("--subjects must be a readable directory")
    jobs = [(m, session, rows.location.tolist(), whole_meso, args.subjects)
            for (m, session), rows in selected.groupby(["modality", "session"], sort=False)]
    if args.jobs == 1:
        failures = [error for error in map(extract_job, jobs) if error]
    else:
        with ProcessPoolExecutor(args.jobs) as workers:
            failures = [error for error in workers.map(extract_job, jobs) if error]
    if failures:
        raise RuntimeError(f"{len(failures)} pilot recordings could not be extracted: {failures}")


if __name__ == "__main__":
    main()
