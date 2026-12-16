"""Build cached, trial-pooled PETHs for mesoscope and Brain-Wide Map regions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

from iblatlas.regions import BrainRegions
import numpy as np
import pandas as pd

from common import REPORT_OUT, spike_window_rates
from extract_meso import SkipFOV, fov_source
from pca_timecourses import save_cache
from responsiveness import OUT as RESPONSIVENESS_OUT, bwm_source, bwm_trials, check_units, cohort_jobs, meso_source
from sessions import LABEL_KEYS


OUT = REPORT_OUT / "regional_peth"
EVENTS = ("stimOn_times", "firstMovement_times", "feedback_times")
TITLES = ("Stimulus onset", "First wheel movement", "Feedback onset")
EDGES = np.arange(-12, 16) / 10
CENTERS = (EDGES[1:] + EDGES[:-1]) / 2
SHAPE = (len(EVENTS), len(CENTERS))


def event_times(trials, labels):
    return [trials[event].to_numpy(dtype=float)[labels["acquisition"]] for event in EVENTS]


def covered_events(events, start, stop):
    return [times[np.isfinite(times) & (times + EDGES[0] >= start) & (times + EDGES[-1] <= stop)]
            for times in events]


def imaging_bin_means(samples, times, events, verify, *, trial_weights=None):
    """Integrate the piecewise-linear signal between the event-aligned bin edges."""
    deltas = np.diff(times)
    integral = np.column_stack((np.zeros(len(samples)),
                                np.cumsum((samples[:, 1:] + samples[:, :-1]) * (deltas / 2), axis=1)))
    for i, event in enumerate(events):
        if not len(event):
            yield np.full((len(samples), len(CENTERS)), np.nan)
            continue
        query = event[:, None] + EDGES
        left = np.clip(np.searchsorted(times, query) - 1, 0, len(times) - 2)
        dt = query - times[left]
        values = samples[:, left]
        change = samples[:, left + 1] - values
        at_edges = integral[:, left] + dt * (values + (dt / (2 * deltas[left])) * change)
        if trial_weights is None:
            means = np.diff(at_edges.mean(axis=1), axis=1) / np.diff(EDGES)
        else:
            weighted = np.einsum("ute,tp->upe", at_edges, trial_weights[i])
            means = np.diff(weighted, axis=-1) / np.diff(EDGES)
        if verify:
            trace = samples[0]
            direct = np.empty((len(event), len(CENTERS)))
            for j, (start, stop) in enumerate(zip(query.T[:-1], query.T[1:])):
                for trial, (a, b) in enumerate(zip(start, stop)):
                    mid = times[np.searchsorted(times, a, side="right"):np.searchsorted(times, b)]
                    points = np.r_[a, mid, b]
                    direct[trial, j] = np.trapezoid(np.interp(points, times, trace), points) / (b - a)
            reference = direct.mean(axis=0) if trial_weights is None else trial_weights[i].T @ direct
            np.testing.assert_allclose(means[0], reference, atol=1e-7)
        yield means


def imaging_peth(signal, times, shifts, keep, events, verify):
    peth = np.full((len(keep), *SHAPE), np.nan, dtype=np.float32)
    trial_counts = np.zeros((len(keep), len(EVENTS)), dtype=np.int32)
    invalid_scale = np.zeros(len(keep), dtype=bool)
    if not len(keep):
        return peth, trial_counts, invalid_scale
    # With contiguous ROI columns, only read the report's selected traces.
    # For frame-major files, a sequential read avoids strided share access.
    traces = (np.asarray(signal[:, keep], dtype=np.float32) if signal.flags.f_contiguous
              else np.array(signal, dtype=np.float32, copy=True, order="C")[:, keep])
    if not np.all(np.diff(times) > 0):
        raise ValueError("Imaging timestamps must be strictly increasing.")
    for shift in np.unique(shifts[keep]):
        rows = np.flatnonzero(shifts[keep] == shift)
        shifted_times = times + shift
        covered = covered_events(events, shifted_times[0], shifted_times[-1])
        for start in range(0, len(rows), 32):
            chunk = rows[start:start + 32]
            samples = np.ascontiguousarray(traces[:, chunk].T)
            finite = np.isfinite(samples)
            if finite.all():
                scale = np.percentile(samples, 99, axis=1)
            else:
                scale = np.nanpercentile(np.where(finite, samples, np.nan), 99, axis=1)
            good = np.isfinite(scale) & (scale > 0)
            invalid_scale[chunk] = ~good
            # A missing sample prevents integrating the full continuous trace.
            use = good & finite.all(axis=1)
            if use.any():
                selected = chunk[use]
                means = imaging_bin_means(samples[use], shifted_times, covered, verify)
                for i, values in enumerate(means):
                    peth[selected, i] = values / scale[use, None]
                    trial_counts[selected, i] = len(covered[i])
                # Verify a representative group per field of view in pilot mode.
                verify = False
    return peth, trial_counts, invalid_scale


def meso_peth(session, original, labels, metadata, verify):
    local, trials = meso_source(session, original, labels, *metadata)
    events = event_times(trials, labels)
    xyz_key = f"mpciROIs.{original['xyz_source']}.npy"
    skipped = {entry.split(":", 1)[0] for entry in original["skipped_fovs"]}
    regions = BrainRegions()
    coords, atlas, values, counts, invalid = [], [], [], [], []
    for fov in local.list_collections(session, collection="alf/FOV_*"):
        if fov.rsplit("/", 1)[-1] in skipped:
            continue
        names = {Path(p).name for p in local.list_datasets(session, collection=fov)}
        try:
            signal, name, times, shifts, xyz, ids, keep = fov_source(
                local, session, fov, names, regions, xyz_key
            )
        except SkipFOV:
            continue
        if name != str(original["signal"]):
            raise ValueError(f"{session} {fov}: unexpected imaging signal.")
        peth, n, bad = imaging_peth(signal, times, shifts, keep, events, verify)
        coords.append(xyz[keep] / 1000)
        atlas.append(ids[keep])
        values.append(peth)
        counts.append(n)
        invalid.append(bad)
    check_units(np.concatenate(coords), np.concatenate(atlas), original)
    return np.concatenate(values), np.concatenate(counts), np.concatenate(invalid)


def bwm_peth(session, pid, original, labels, metadata, keep, verify):
    count = int(keep.sum())
    out = np.full((count, *SHAPE), np.nan, dtype=np.float32)
    n_trials = np.zeros((count, len(EVENTS)), dtype=np.int32)
    invalid = np.zeros(count, dtype=bool)
    if not count:
        return out, n_trials, invalid
    trials = bwm_trials(session, original, labels, metadata[0])
    events = event_times(trials, labels)
    with bwm_source(pid, original, *metadata) as (spikes, units):
        times, clusters = spikes["times"], spikes["clusters"]
        covered = covered_events(events, times.min(), times.max())
        intervals = np.concatenate([times[:, None, None] + np.column_stack((EDGES[:-1], EDGES[1:]))
                                    for times in covered])
        unit_ids = units.index.to_numpy()[keep]
        rates = spike_window_rates(times, clusters, unit_ids, intervals)
        for i, (event, values) in enumerate(zip(covered, np.split(rates, np.cumsum(list(map(len, covered)))[:-1], axis=1))):
            if not len(event):
                continue
            out[:, i] = values.mean(axis=1, dtype=np.float64)
            n_trials[:, i] = len(event)
            if verify:
                spike_times = times[clusters == unit_ids[0]]
                direct = np.mean([np.histogram(spike_times[spike_times < t + EDGES[-1]],
                                               bins=t + EDGES)[0] for t in event], axis=0)
                np.testing.assert_allclose(out[0, i], direct / np.diff(EDGES), atol=1e-6)
    return out, n_trials, invalid


def bands(atlas_ids):
    regions = BrainRegions()
    return regions.remap(atlas_ids, source_map="Allen", target_map="Beryl")


def worker(job, region_ids, verify=False):
    modality, session, file, offset, fingerprint, source, metadata = job
    destination = checkpoint(job)
    if destination.is_file() and not verify:
        return destination
    with np.load(file) as cache:
        keys = ["xyz", "atlas_id", *LABEL_KEYS]
        if modality == "meso":
            keys.extend(("task_collection", "xyz_source", "signal", "skipped_fovs"))
        original = {k: cache[k] for k in keys}
    with np.load(source) as cache:
        labels = {k: cache[k] for k in ("acquisition", "feature_index")}
    mapped = bands(original["atlas_id"])
    keep = np.isin(mapped, region_ids)
    if modality == "meso":
        peth, trials, invalid = meso_peth(session, original, labels, metadata, verify)
    else:
        peth, trials, invalid = bwm_peth(session, file.stem, original, labels, metadata, keep, verify)
        mapped = mapped[keep]
    ids = np.arange(len(keep)) if modality == "meso" else np.flatnonzero(keep)
    save_cache(destination, peth=peth, trials=trials, invalid_scale=invalid, region=mapped,
               unit=ids + offset, session=session, edges=EDGES)
    return destination


def checkpoint(job):
    modality, _, file, _, fingerprint, _, _ = job
    suffix = "_integral" if modality == "meso" else ""
    return OUT / modality / f"{file.stem}_{fingerprint[:12]}{suffix}.npz"


def region_order(meso_jobs):
    regions = BrainRegions()
    ids = set()
    for job in meso_jobs:
        with np.load(job[2]) as feature:
            ids.update(bands(feature["atlas_id"]))
    return list(dict.fromkeys(int(i) for i in regions.id if i in ids))


def responsive_flags():
    keys = ["modality", "session", "pid", "unit"]
    table = pd.read_parquet(RESPONSIVENESS_OUT / "neurons_all.pqt", columns=[*keys, "responsive"])
    if table.responsive.dtype != bool or table.duplicated(keys).any():
        raise ValueError("Expected one Boolean responsiveness flag per neuron.")
    return {key: group.set_index("unit")["responsive"]
            for key, group in table.groupby(keys[:-1], sort=False)}


def aggregate(jobs, region_ids, flags=None):
    regions = BrainRegions()
    rows = []
    for modality in ("meso", "bwm"):
        totals = np.zeros((len(region_ids), *SHAPE), dtype=float)
        neurons, trials, sessions = (np.zeros((len(region_ids), len(EVENTS)), dtype=np.int64) for _ in range(3))
        excluded = np.zeros(len(region_ids), dtype=np.int64)
        session_support = set()
        for job in jobs[modality]:
            session, file = job[1:3]
            with np.load(checkpoint(job)) as cache:
                np.testing.assert_array_equal(cache["edges"], EDGES)
                peth, n, bad, mapped = (cache[key] for key in ("peth", "trials", "invalid_scale", "region"))
                if flags is not None and len(peth):
                    selected = flags[modality, session, file.stem].reindex(cache["unit"])
                    if selected.isna().any():
                        raise ValueError(f"Missing responsiveness flags for {file.stem}.")
                    keep = selected.to_numpy(dtype=bool)
                    peth, n, bad, mapped = peth[keep], n[keep], bad[keep], mapped[keep]
            for j, region_id in enumerate(region_ids):
                in_region = mapped == region_id
                values, counts = peth[in_region], n[in_region]
                support = (counts > 0).sum(axis=0)
                if not np.array_equal(np.isfinite(values).all(axis=2), counts > 0):
                    raise ValueError(f"PETH support mismatch for {file.stem}.")
                totals[j] += np.nansum(values, axis=0, dtype=float)
                neurons[j] += support
                trials[j] += counts.sum(axis=0)
                excluded[j] += bad[in_region].sum()
                session_support.update((session, j, i) for i in np.flatnonzero(support))
        for _, j, i in session_support:
            sessions[j, i] += 1
        for j, acronym in enumerate(regions.id2acronym(region_ids)):
            for i, event in enumerate(EVENTS):
                n = neurons[j, i]
                mean = totals[j, i] / n if n else np.full(len(CENTERS), np.nan)
                rows.extend(dict(modality=modality, region=acronym, event=event, time=t,
                                 activity=v, neurons=n, sessions=sessions[j, i], neuron_trials=trials[j, i],
                                 invalid_normalization=excluded[j]) for t, v in zip(CENTERS, mean))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("meso", "bwm", "plot"))
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--example", help="Only extract the specified session or probe UUID")
    parser.add_argument("--verify", action="store_true", help="Compare extraction with a direct calculation")
    parser.add_argument("--responsive-only", action="store_true",
                        help="Export a standalone figure from neurons passing any responsiveness test.")
    args = parser.parse_args()
    if args.responsive_only and args.mode != "plot":
        parser.error("--responsive-only requires plot mode.")
    meso_jobs = cohort_jobs("meso", args.subjects, None)
    region_ids = region_order(meso_jobs)
    if args.mode == "plot":
        from regional_peth_figure import plot

        flags = responsive_flags() if args.responsive_only else None
        table = aggregate({"meso": meso_jobs, "bwm": cohort_jobs("bwm", args.subjects, None)}, region_ids, flags)
        if args.responsive_only:
            table.to_csv(OUT / "regional_activity_responsive.csv", index=False)
            plot(table, responsive_only=True)
        else:
            table.to_csv(OUT / "regional_activity.csv", index=False)
            plot(table)
        return
    jobs = meso_jobs if args.mode == "meso" else cohort_jobs("bwm", args.subjects, None)
    if args.example:
        jobs = [job for job in jobs if args.example in (job[1], job[2].stem)]
    if not jobs:
        parser.error("No matched feature files.")
    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(worker, job, region_ids, args.verify): job[2].stem for job in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                print(f"{n}/{len(jobs)} {future.result().name}", flush=True)
            except Exception as exc:
                failures.append(futures[future])
                print(f"FAILED {futures[future]}: {exc}", file=sys.stderr, flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} failed feature files. Completed caches can be reused.")


if __name__ == "__main__":
    main()
