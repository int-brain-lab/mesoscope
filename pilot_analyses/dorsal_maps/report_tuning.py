"""Cache single-unit task and wheel tests for the matched-window report."""
import argparse
import zlib

import numpy as np
import pandas as pd

from common import VARIABLES, tuning_pvalues
from decode_v2 import MIN_TRIALS, OUT_V2, apply_coverage, excluded_sessions, valid_neurons
from sessions import load_session, session_files
from wheel_tuning import wheel_tuning


def session_tuning(session_id, paths, modality):
    rows = []
    for path in paths:
        session = apply_coverage(session_id, load_session([path]), modality)
        trials = len(session["choice"])
        n = len(session["xyz"])
        data = pd.DataFrame(session["xyz"], columns=["x", "y", "z"]).assign(
            session=session_id, pid=path.stem, atlas_id=session["atlas_id"], n_trials=trials
        )
        for target in VARIABLES:
            data[f"p_{target}"] = np.nan
        for target in ("wheel", "wheel_trial"):
            data[[f"r_{target}", f"lo_{target}", f"hi_{target}"]] = np.full((n, 3), np.nan)
        if trials >= MIN_TRIALS and n:
            seed = zlib.crc32(session_id.encode())
            for i, target in enumerate(VARIABLES):
                valid = np.flatnonzero(valid_neurons(session, target))
                if len(valid):
                    p = [tuning_pvalues(session["X_task"][idx, :, i].T, session, target, seed=seed)
                         for idx in np.array_split(valid, (len(valid) + 511) // 512)]
                    data.loc[valid, f"p_{target}"] = np.concatenate(p)
            for target, stats in wheel_tuning(session["X_wheel"], session["wheel_y"], seed=seed).items():
                data[[f"r_{target}", f"lo_{target}", f"hi_{target}"]] = stats
        rows.append(data)
    return pd.concat(rows, ignore_index=True)


def run(modality):
    groups = session_files(modality, report=True)
    excluded = excluded_sessions() if modality == "meso" else set()
    checkpoints = OUT_V2 / f"tuning_{modality}_sessions"
    checkpoints.mkdir(parents=True, exist_ok=True)
    rows = []
    for position, (sid, paths) in enumerate(groups.items(), start=1):
        if sid in excluded:
            continue
        path = checkpoints / f"{sid}.pqt"
        if not path.exists():
            df = session_tuning(sid, paths, modality)
            tmp = path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(path)
        rows.append(pd.read_parquet(path))
        print(f"{modality} tuning {position}/{len(groups)}", flush=True)
    if not rows:
        raise ValueError(f"No tuning features for {modality}")
    pd.concat(rows, ignore_index=True).to_parquet(OUT_V2 / f"tuning_{modality}.pqt", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", nargs="+", choices=("meso", "bwm"))
    for modality in parser.parse_args().modality:
        run(modality)
