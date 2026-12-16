"""Compare peri-event trial activity with the pre-stimulus baseline."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from requests.exceptions import ConnectionError, HTTPError, Timeout

from common import FEATURE_ROOT, REPORT_OUT, isocortex_mask, spike_window_rates
from extract_meso import SkipFOV, fov_features
from null_targets import NullCatalog, aligned_trials
from pca_timecourses import LocalMeso
from sessions import LABEL_KEYS, session_files


OUT = REPORT_OUT / "responsiveness"
WINDOWS = (
    ("baseline", "stimOn_times", -0.3, 0),
    ("stim_post", "stimOn_times", 0, 0.3),
    ("move_pre", "firstMovement_times", -0.3, 0),
    ("move_post", "firstMovement_times", 0, 0.3),
    ("reward_post", "feedback_times", 0, 0.3),
)
COMPARISONS = tuple(name for name, *_ in WINDOWS[1:])
P_COLS = [f"p_{name}" for name in COMPARISONS]
ALPHA = 0.01
EXISTING = [1, 2, 4]


def intervals(trials, acquisition):
    return np.stack([np.asarray(trials[event], dtype=float)[acquisition, None] + [start, stop]
                     for _, event, start, stop in WINDOWS], axis=1)


def response_tests(activity, rewarded):
    """Two-sided Wilcoxon rank-sum, using the tie-corrected Mann–Whitney U."""
    pvals = []
    for i in range(1, len(WINDOWS)):
        baseline, event = activity[:, :, 0], activity[:, :, i]
        finite = np.isfinite(baseline) & np.isfinite(event)
        if WINDOWS[i][0] == "reward_post":
            finite &= rewarded[None, :]
        p = np.full(len(activity), np.nan)
        valid = finite.sum(axis=1) >= 2
        if valid.any():
            use = finite[valid]
            p[valid] = mannwhitneyu(np.where(use, baseline[valid], np.nan),
                                   np.where(use, event[valid], np.nan), axis=1, alternative="two-sided",
                                   method="asymptotic", nan_policy="omit").pvalue
        pvals.append(p)
    table = pd.DataFrame(dict(zip(P_COLS, pvals)))
    table["responsive"] = table[P_COLS].lt(ALPHA).any(axis=1)
    return table


def aligned_table(candidates, original, labels, session):
    for candidate in candidates:
        try:
            trials, mask, _ = aligned_trials(pd.read_parquet(candidate), original, session)
            np.testing.assert_array_equal(np.flatnonzero(mask)[labels["feature_index"]], labels["acquisition"])
            return trials, candidate
        except (AssertionError, KeyError, IndexError, OSError, ValueError):
            continue
    raise FileNotFoundError(f"No matching trial table for {session}.")


def meso_source(session, original, labels, subject, subjects):
    collection = str(original["task_collection"])
    cached = FEATURE_ROOT.parent / "cortexlab" / "Subjects" / subject
    candidates = list(cached.glob(f"*/*/{collection}/_ibl_trials.table*.pqt"))
    candidates.extend((subjects / subject).glob(f"*/*/{collection}/_ibl_trials.table*.pqt"))
    trials, match = aligned_table(candidates, original, labels, session)
    # The matched trial table can come from ONE's cache, while traces live on the share.
    session_parts = match.parents[2].parts[-3:]
    local = LocalMeso(subjects.joinpath(*session_parts), fallback=cached.joinpath(*session_parts[1:]))
    return local, trials


def meso_responsiveness(session, original, labels, subject, subjects):
    from iblatlas.regions import BrainRegions

    local, trials = meso_source(session, original, labels, subject, subjects)
    iv = intervals(trials, labels["acquisition"])
    rewarded = trials["feedbackType"].to_numpy()[labels["acquisition"]] == 1
    xyz_key = f"mpciROIs.{original['xyz_source']}.npy"
    skipped = {entry.split(":", 1)[0] for entry in original["skipped_fovs"]}
    regions = BrainRegions()
    tables, coords, atlas = [], [], []
    offset = 0
    for fov in sorted(local.list_collections(session, collection="alf/FOV_*")):
        if fov.rsplit("/", 1)[-1] in skipped:
            continue
        names = {Path(p).name for p in local.list_datasets(session, collection=fov)}
        try:
            values, xyz, ids, signal, (times, shifts) = fov_features(
                local, session, fov, names, regions, iv, xyz_key, timing=True, sparse_frames=True
            )
        except SkipFOV:
            # The share can contain placeholder FOV directories. The unit
            # identities and cached task windows below must still match.
            continue
        if signal != str(original["signal"]):
            raise ValueError(f"{session} {fov}: unexpected imaging signal.")
        if len(xyz):
            count = len(xyz)
            check_existing(values, original["X_task"][offset:offset + count], labels)
            offset += count
            covered = (iv[:, :, 0] >= times[0] + max(shifts)) & (iv[:, :, 1] <= times[-1] + min(shifts))
            values = np.where(covered[None], values, np.nan)
        tables.append(response_tests(values, rewarded))
        coords.append(xyz / 1000)
        atlas.append(ids)
    check_units(np.concatenate(coords), np.concatenate(atlas), original)
    return pd.concat(tables, ignore_index=True)


def check_units(xyz, ids, original):
    np.testing.assert_allclose(xyz, original["xyz"], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(ids, original["atlas_id"])


def check_existing(values, existing, labels):
    np.testing.assert_allclose(values[:, :, EXISTING], existing[:, labels["feature_index"]],
                               atol=1e-5, rtol=1e-5)


def import_bwm():
    try:
        import brainwidemap
    except ModuleNotFoundError:
        repository = Path(__file__).resolve().parents[3] / "paper-brain-wide-map"
        sys.path.insert(0, str(repository))
        import brainwidemap
    return brainwidemap


def bwm_trials(session, original, labels, session_path):
    alf = session_path / "alf"
    candidates = sorted(alf.glob("#*/_ibl_trials.table*.pqt"), reverse=True)
    candidates.extend(alf.glob("_ibl_trials.table*.pqt"))
    trials, _ = aligned_table(candidates, original, labels, session)
    return trials


@contextmanager
def bwm_source(pid, original, session_path, probe):
    from iblatlas.regions import BrainRegions
    from one.api import ONE

    probe_path = session_path / "alf" / probe
    # Clean up large spike files fetched by this analysis and leave pre-existing data intact.
    prior = set(probe_path.rglob("*pikes*"))
    try:
        one = ONE(silent=True)
        for attempt in range(3):
            try:
                spikes, clusters = import_bwm().load_good_units(one, pid)
                break
            except (ConnectionError, HTTPError, Timeout) as exc:
                if attempt == 2 or (isinstance(exc, HTTPError) and exc.response is not None
                                    and exc.response.status_code not in (429, 500, 502, 503, 504)):
                    raise
                time.sleep(10 * (attempt + 1))
        units = clusters.loc[isocortex_mask(clusters.atlas_id.to_numpy(), BrainRegions())]
        check_units(units[["x", "y", "z"]].to_numpy() * 1000, units.atlas_id.to_numpy(), original)
        yield spikes, units
    finally:
        for downloaded in set(probe_path.rglob("*pikes*")) - prior:
            if downloaded.is_file():
                downloaded.unlink()


def bwm_responsiveness(session, pid, original, labels, session_path, probe):
    trials = bwm_trials(session, original, labels, session_path)
    iv = intervals(trials, labels["acquisition"])
    rewarded = trials["feedbackType"].to_numpy()[labels["acquisition"]] == 1
    with bwm_source(pid, original, session_path, probe) as (spikes, units):
        values = spike_window_rates(spikes["times"], spikes["clusters"], units.index.to_numpy(), iv)
        check_existing(values, original["X_task"], labels)
        covered = (iv[:, :, 0] >= spikes["times"].min()) & (iv[:, :, 1] <= spikes["times"].max())
        return response_tests(np.where(covered[None], values, np.nan), rewarded)


def run_feature(job):
    modality, session, file, offset, record, source, subjects = job
    destination = OUT / modality / f"{file.stem}_{record[:12]}_rewarded.pqt"
    if destination.exists():
        return destination
    with np.load(file) as feature:
        keys = ["xyz", "atlas_id", "X_task", *LABEL_KEYS]
        if modality == "meso":
            keys.extend(("task_collection", "xyz_source", "signal", "skipped_fovs"))
        original = {key: feature[key] for key in keys}
    with np.load(source) as saved:
        labels = {key: saved[key] for key in ("acquisition", "feature_index")}
    if modality == "meso":
        table = meso_responsiveness(session, original, labels, subjects[0], subjects[1])
    else:
        table = bwm_responsiveness(session, file.stem, original, labels, subjects[0], subjects[1])
    if len(table) != len(original["atlas_id"]):
        raise ValueError(f"{file.stem}: neuron count mismatch.")
    table = table.assign(modality=modality, session=session, pid=file.stem, unit=np.arange(len(table)) + offset,
                         atlas_id=original["atlas_id"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    table.to_parquet(temporary, index=False)
    temporary.replace(destination)
    return destination


def cohort_jobs(modality, subjects, selected):
    catalog = NullCatalog(modality)
    if modality == "meso":
        names = pd.read_csv(Path(__file__).parent / "output" / "session_subjects.csv")
        subject_names = names.loc[names.modality.eq("meso")].set_index("session").subject.to_dict()
    else:
        probes = import_bwm().bwm_query().set_index("pid")
    jobs = []
    for session, files in session_files(modality, report=True).items():
        if session not in catalog.donors or (selected and session not in selected):
            continue
        offset = 0
        for file in files:
            if modality == "meso":
                metadata = subject_names[session], subjects
            else:
                row = probes.loc[file.stem]
                path = FEATURE_ROOT.parent / row.lab / "Subjects" / row.subject / str(row.date) / f"{row.session_number:03d}"
                metadata = path, row.probe_name
            record = catalog.donors[session]["fingerprint"]
            source = catalog.base / "sessions" / f"{session}.npz"
            jobs.append((modality, session, file, offset, record, source, metadata))
            with np.load(file) as feature:
                offset += len(feature["atlas_id"])
    return jobs


def summarize(table):
    rows = []
    for name, group in [("all", table), *table.groupby("modality")]:
        row = dict(modality=name, neurons=len(group), responsive=int(group.responsive.sum()))
        row["tested_any"] = int(group[P_COLS].notna().any(axis=1).sum())
        for comparison, col in zip(COMPARISONS, P_COLS):
            row[f"{comparison}_tested"] = int(group[col].notna().sum())
            row[comparison] = int(group[col].lt(ALPHA).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def write_results(table, summary, modality):
    units = OUT / f"neurons_{modality}.pqt"
    temporary = units.with_suffix(".tmp")
    table.to_parquet(temporary, index=False)
    temporary.replace(units)
    totals = OUT / f"summary_{modality}.csv"
    temporary = totals.with_suffix(".tmp")
    summary.to_csv(temporary, index=False)
    temporary.replace(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=("meso", "bwm", "all"))
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    parser.add_argument("--session", action="append")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    modalities = ("meso", "bwm") if args.modality == "all" else (args.modality,)
    jobs = [job for modality in modalities for job in cohort_jobs(modality, args.subjects, args.session)]
    if not jobs:
        parser.error("No report-cohort feature files match the selection.")
    paths, failures = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(run_feature, job): job[2].stem for job in jobs}
        for future in as_completed(pending):
            key = pending[future]
            try:
                paths.append(future.result())
                print(f"{len(paths)}/{len(jobs)} {key}", flush=True)
            except Exception as exc:
                failures.append(key)
                print(f"FAILED {key}: {exc}", file=sys.stderr, flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} feature files failed. Successful files can be reused.")
    table = pd.concat([pd.read_parquet(path) for path in sorted(paths)], ignore_index=True)
    if table.duplicated(["modality", "session", "unit"]).any():
        raise ValueError("Duplicate neuron keys.")
    summary = summarize(table)
    if not args.session:
        write_results(table, summary, args.modality)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
