"""Re-extract the tracked sessions in 0.1 s bins for the 20-value response
profile (collaborator's scheme, see profile20.py).

For every session file of data.py (OUT/sessions/<subject>/<session>.npz) the
same feature rows (same FOVs, same ROI selection, checked by row count and
region id) are re-extracted from the deconvolved traces as per-trial means in
0.1 s bins:
  stim      0 .. 0.4 s after stimulus onset          (4 bins)
  move   -0.4 .. 0.4 s around first movement          (8 bins)
  fback     0 .. 0.4 s after feedback                 (4 bins)
  base   -0.2 .. 0   s before stimulus onset (baseline, 2 bins, last)
Output: OUT/sessions20/<subject>/<session>.npz with B (n, trials, 18) float16
and the trial labels of the current trials table (a few tables were re-extracted
on Alyx after data.py; trials_changed flags them). UIDs etc. stay in the data.py file.
Signal files downloaded here are deleted afterwards.
"""
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pilot_analyses" / "dorsal_maps"))
OUT = HERE / "output"
EVENTS = [("stimOn_times", 0.0, 0.4), ("firstMovement_times", -0.4, 0.4), ("feedback_times", 0.0, 0.4),
          ("stimOn_times", -0.2, 0.0)]
DT = 0.1
N_WORKERS = 2


def bin_intervals(trials, mask):
    out = []
    for ev, a, b in EVENTS:
        t = np.asarray(trials[ev], float)[mask]
        edges = np.arange(a, b + 1e-9, DT)
        for lo, hi in zip(edges[:-1], edges[1:]):
            out.append(np.c_[t + lo, t + hi])
    return np.stack(out, axis=1)          # (trials, 18, 2)


def extract(f):
    out = OUT / "sessions20" / f.parent.name / f.name
    if out.exists():
        return f.stem, "exists"
    from iblatlas.regions import BrainRegions
    from one.api import ONE
    from common import trial_labels, trial_mask
    from extract_meso import SkipFOV, fov_features, task_collection
    one, regions = ONE(), BrainRegions()
    z = np.load(f, allow_pickle=True)
    eid = str(z["eid"])
    sess = Path(one.eid2path(eid))
    before = set(sess.rglob("mpci.ROIActivity*.npy"))
    try:
        trials = one.load_object(eid, "trials", collection=task_collection(one, eid))
        mask = trial_mask(trials)
        lab = trial_labels(trials, mask)
        same = mask.sum() == len(z["choice"]) and np.array_equal(lab["choice"], z["choice"])
        iv = bin_intervals(trials, mask)
        fovs = np.unique(z["fov"])
        all_names = {v: {d.split("/")[-1] for d in one.list_datasets(eid, collection=f"alf/FOV_{v:02d}")}
                     for v in fovs}
        xyz_key = ("mpciROIs.mlapdv.npy" if all("mpciROIs.mlapdv.npy" in n for n in all_names.values())
                   else "mpciROIs.mlapdv_estimate.npy")
        B, rid = [], []
        for v in fovs:                       # data.py rows are in FOV order
            try:
                x, _, r, _ = fov_features(one, eid, f"alf/FOV_{v:02d}", all_names[v], regions, iv, xyz_key)
            except SkipFOV as e:
                raise ValueError(f"FOV_{v:02d} skipped now but not before: {e}")
            if len(x) != (z["fov"] == v).sum():
                raise ValueError(f"FOV_{v:02d}: {len(x)} rows vs {(z['fov'] == v).sum()}")
            B.append(x), rid.append(r)
        B, rid = np.concatenate(B), np.concatenate(rid)
        # per-FOV row counts already match; a histology re-upload can relabel ROIs,
        # mostly between layers 1 and 2/3 (SP058 2024-07-30: 9% of ids), which leaves
        # the rows intact. Count changes of the Beryl region used by the analyses.
        beryl = lambda x: regions.remap(x, source_map="Allen", target_map="Beryl")  # noqa: E731
        n_relabel = int((beryl(rid) != beryl(z["atlas_id"])).sum())
        if n_relabel > 0.1 * len(rid):
            raise ValueError(f"{n_relabel} region ids differ from the data.py file")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, B=B.astype(np.float16), trials_changed=not same, n_relabel=n_relabel,
                            **{k: lab[k] for k in ("choice", "reward", "stim_left", "c_L", "c_R", "block")})
        tmp.replace(out)                                  # atomic: parallel runners never see half files
        msg = f"ok n={len(B)} trials={B.shape[1]}"
        if not same:
            msg += f" (trials table changed: was {len(z['choice'])})"
        if n_relabel:
            msg += f" ({n_relabel} Beryl regions relabelled)"
        return f.stem, msg
    except Exception:
        return f.stem, "FAILED\n" + traceback.format_exc()
    finally:
        for g in set(sess.rglob("mpci.ROIActivity*.npy")) - before:
            g.unlink(missing_ok=True)


if __name__ == "__main__":
    files = sorted((OUT / "sessions").glob("*/*.npz"))
    if len(sys.argv) > 1 and sys.argv[1] == "reverse":       # a second runner from the other end
        files = files[::-1]
    elif len(sys.argv) > 1:
        files = files[: int(sys.argv[1])]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for name, status in ex.map(extract, files):
            print(name, status, flush=True)
