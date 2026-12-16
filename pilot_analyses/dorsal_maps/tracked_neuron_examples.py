"""Make mean-stratified PETH examples from a chronic mesoscope cohort."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import UUID

from iblatlas.regions import BrainRegions
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from common import FEATURE_ROOT, HERE
from conditional_tuning import POOLED_CCU_VERSION, load_conditional_tuning, tuning_calls
from decode_v2 import BINARY, OUT_V2
from fov_decoder_maps import canonical_features
from mannwhitney_figure import (
    EXAMPLES_DIR, EXAMPLES_PER_TARGET, GALLERY_HEIGHT_IN, aligned_events, event_activity,
    load_example_session, plot_meanstratified_unit, roi_locations, save_figure_exports,
)
from responsiveness import OUT as RESPONSE_OUT, aligned_table
from sessions import session_files


def read_tracking(session_path, *, roi_metadata_path=None):
    """Read headerless tracking CSVs in ROI order, preserving empty entries."""
    fields = {}
    fovs = sorted((session_path / "alf").glob("FOV_*"))
    if not fovs:
        raise FileNotFoundError(f"No FOVs found for {session_path}")
    for fov in fovs:
        path = fov / "mpciROIs.clusterUIDs.csv"
        if path.is_file():
            metadata_fov = fov if roi_metadata_path is None else roi_metadata_path / "alf" / fov.name
            n = len(np.load(metadata_fov / "mpciROIs.mpciROITypes.npy", mmap_mode="r"))
            rows = [row.strip() for row in path.read_text(encoding="utf-8-sig").splitlines()]
            if len(rows) < n or any(rows[n:]):
                raise ValueError(f"{path} does not align with {n} ROI rows.")
            fields[fov] = [str(UUID(row)) if row else "" for row in rows[:n]]
    return fields, len(fovs)


def select_examples(units, tests, *, prefer_tuning=False):
    """Assign distinct significant neurons, ranked by coverage or strength of tuning."""
    calls = np.stack([tuning_calls(units, target).eq(True) for target in BINARY])
    if not calls.any():
        raise ValueError("No significantly tuned neurons meet the tracking criterion.")
    costs = np.stack([tests[target].loc[units.index, "statistic"] for target in BINARY])
    if "sharpness" in units:
        costs = -units.sharpness.to_numpy() + 1e-6 * costs
    elif not prefer_tuning:
        costs += 100 * (units.n_followups.max() - units.n_followups.to_numpy())
    costs = np.where(calls, costs, np.inf)
    slots = np.repeat(BINARY, EXAMPLES_PER_TARGET)
    costs = np.repeat(costs, EXAMPLES_PER_TARGET, axis=0)
    # Allow empty slots if too few distinct neurons pass for a target.
    rows, cols = linear_sum_assignment(np.column_stack([costs, np.full((len(slots), len(slots)), 1e6)]))
    return [(units.index[col], slots[row]) for row, col in zip(rows, cols) if col < len(units)]


def tracked_trials(path, session_path, sid, feature, source, metadata):
    collection = metadata["task_collection"]
    cached = FEATURE_ROOT.parent / "cortexlab" / "Subjects" / path / collection
    candidates = [*cached.glob("_ibl_trials.table*.pqt"),
                  *(session_path / collection).glob("_ibl_trials.table*.pqt")]
    with np.load(feature) as original:
        return aligned_table(candidates, original, source.labels, sid)


def tracked_events(path, session_path, sid, feature, session, source, metadata):
    _, trials_path = tracked_trials(path, session_path, sid, feature, source, metadata)
    collection = metadata["task_collection"]
    return aligned_events(session_path, collection, source.labels["acquisition"], session, trials_path)


def main(subjects, subject="SP058", *, last_day_gallery=None, sharp=False):
    canonical = (HERE.parents[1] / "canonical_sessions.txt").read_text().split(",")
    paths = sorted(path.strip() for path in canonical if path.strip().startswith(f"{subject}/"))
    if subject == "SP058":
        paths = paths[:19]
    features = {path: feature.stem for path, feature in canonical_features(subject, allow_missing=True)}
    report_sessions = session_files("meso", report=True)
    seen, incomplete, unavailable = defaultdict(list), [], []
    anchor_path = None
    last_day = last_day_gallery is not None
    for path in reversed(paths) if last_day else paths:
        fields, n_fovs = read_tracking(subjects / path)
        sid = features.get(path)
        if sid not in report_sessions:
            unavailable.append(path)
        if len(fields) != n_fovs:
            incomplete.append(path)
            print(f"{path}: tracking CSVs in {len(fields)}/{n_fovs} FOVs.", flush=True)
        if anchor_path is None:
            tracking_available = bool(fields) if last_day else len(fields) == n_fovs
            if tracking_available and sid in report_sessions:
                anchor_path, first = path, fields
            continue
        if sid in report_sessions:
            for uid, count in Counter(uid for uids in fields.values() for uid in uids if uid).items():
                if count == 1:
                    seen[uid].append(path)
    if anchor_path is None:
        raise ValueError(f"No reference session with complete tracking and report features for {subject}.")
    anchor = subjects / anchor_path
    sid = features[anchor_path]
    n_followups = paths.index(anchor_path) if last_day else len(paths) - paths.index(anchor_path) - 1
    first_counts = Counter(uid for uids in first.values() for uid in uids if uid)

    session, tests, source, metadata = load_example_session(sid)
    units = load_conditional_tuning("meso", targets=BINARY, sessions=[sid]).set_index("unit")
    regions = BrainRegions()
    locations = roi_locations(anchor, session, metadata, regions)
    units["cluster_uid"] = [first[fov][roi] if fov in first else "" for fov, roi in locations]
    units["n_followups"] = units.cluster_uid.map(lambda uid: len(seen.get(uid, ())))
    areas = regions.id2acronym(session["atlas_id"], mapping="Beryl")
    if last_day:
        previous = pd.read_csv(last_day_gallery / "examples.csv", usecols=["cluster_uid"])
        if sharp:
            previous = pd.concat([previous, pd.read_csv(last_day_gallery / "last_day_examples.csv",
                                                        usecols=["cluster_uid"])])
        units = units.loc[(areas != "VISp") & ~units.cluster_uid.isin(previous.cluster_uid)]
    units = units.loc[units.n_followups.gt(n_followups / 2) & units.cluster_uid.map(first_counts).eq(1)]
    feature, = session_files("meso", report=True)[sid]
    events = tracked_events(anchor_path, anchor, sid, feature, session, source, metadata)
    peth_examples = {}
    if sharp:
        from tracked_peth_sharpness import sharpest_response

        path = RESPONSE_OUT / "meso" / f"{sid}_{source.fingerprint[:12]}_rewarded.pqt"
        responses = pd.read_parquet(path).set_index("unit")
        np.testing.assert_array_equal(responses.sort_index().atlas_id, session["atlas_id"])
        tuned = pd.concat([tuning_calls(units, target).eq(True) for target in BINARY], axis=1).any(axis=1)
        screening = units.index[tuned & responses.loc[units.index, "responsive"]]
        trials, _ = tracked_trials(anchor_path, anchor, sid, feature, source, metadata)
        task = (trials["intervals_0"].min(), trials["intervals_1"].max())
        metrics = {}
        for unit in screening:
            fov, roi = locations[unit]
            time, peths = event_activity(fov, roi, unit, metadata, events, session, normalize_task=task)
            result = sharpest_response(session, time, peths)
            if result is not None:
                metrics[unit] = result
                peth_examples[unit] = (time, peths)
        print(f"{subject}: {len(metrics)} sharp PETH candidates among {len(screening)} tuned and responsive neurons.",
              flush=True)
        if not metrics:
            raise ValueError(f"{subject}: no PETHs met the sharpness criteria.")
        units = units.join(pd.DataFrame.from_dict(metrics, orient="index"), how="inner")
    picked = select_examples(units, tests, prefer_tuning=last_day)
    output = last_day_gallery if last_day else EXAMPLES_DIR / POOLED_CCU_VERSION / f"{subject}_{sid[:8]}_tracked"
    manifest = "sharp_last_day_examples.csv" if sharp else ("last_day_examples.csv" if last_day else "examples.csv")
    count_columns = ("n_tracked_prior_sessions", "n_possible_prior_sessions") if last_day else (
        "n_tracked_followups", "n_possible_followups")
    rows = []
    with TemporaryDirectory(dir=OUT_V2) as temp:
        for unit, target in picked:
            fov, roi = locations[unit]
            uid = units.at[unit, "cluster_uid"]
            region = areas[unit]
            title = f"{uid} ({region})"
            if sharp:
                time, peths = peth_examples[unit]
            else:
                time, peths = event_activity(fov, roi, unit, metadata, events, session)
            fig, bounds = plot_meanstratified_unit(session, time, peths, title, height=GALLERY_HEIGHT_IN)
            stem = f"{target}_{region}_{uid}_meanstratified"
            save_figure_exports(fig, Path(temp) / f"{stem}.svg", title, bbox_inches=bounds)
            plt.close(fig)
            row = dict(session=anchor_path, session_id=sid, unit=unit, fov=fov.name, roi=roi,
                       cluster_uid=uid, region=region, target=target, ccU=tests[target].at[unit, "statistic"],
                       p_ccU=units.at[unit, f"p_{target}"], p_U=units.at[unit, f"p_u_{target}"],
                       tracked_sessions="; ".join(sorted(seen[uid])), incomplete_sessions="; ".join(sorted(incomplete)),
                       unavailable_report_sessions="; ".join(unavailable),
                       figure=stem)
            row.update({count_columns[0]: len(seen[uid]), count_columns[1]: n_followups})
            if sharp:
                row.update(metrics[unit])
                row["responsive"] = True
            rows.append(row)
            print(f"{target}: {title}, tracked in {len(seen[uid])} of {n_followups} other sessions", flush=True)
        pd.DataFrame(rows).to_csv(Path(temp) / manifest, index=False)
        output.mkdir(parents=True, exist_ok=True)
        for path in Path(temp).iterdir():
            destination = output / path.name
            staged = destination.with_suffix(f"{destination.suffix}.tmp")
            copyfile(path, staged)
            staged.replace(destination)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=Path, default=Path("Y:/Subjects"))
    parser.add_argument("--subject", default="SP058")
    parser.add_argument("--last-day-gallery", type=Path,
                        help="Select on the last day with tracking and append a separate manifest to this gallery.")
    parser.add_argument("--sharp", action="store_true", help="Require responsiveness and rank positive PETH peaks.")
    args = parser.parse_args()
    if args.sharp and args.last_day_gallery is None:
        parser.error("--sharp requires --last-day-gallery.")
    main(args.subjects, args.subject, last_day_gallery=args.last_day_gallery, sharp=args.sharp)
