#!/usr/bin/env python3
"""Decode BWM activity per probe from eligible isocortex units.

Use decode_top10.py --centroids-only to compute map locations for the decoders.

Usage: python decode_probe.py [bwm bwm_pial50pct]
Writes output/v7_matched/decoding_<modality>_probe_auc.pqt.
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from common import feature_dir
from decode_v2 import MIN_TRIALS, N_PICK, OUT_V2, all_score_rows
from make_bwm_depth import STREAMLINE_MODALITY
from sessions import load_session

XYZ = ["x", "y", "z"]


def probe_centroids(units):
    """Mean registered coordinates in mm, before folding hemispheres for display."""
    return units.groupby("pid")[XYZ].mean()


def probe_output(modality, *, legacy=False):
    suffix = "" if legacy else "_auc"
    return OUT_V2 / f"decoding_{modality}_probe{suffix}.pqt"


def decode_insertion(path, checkpoint_dir):
    cache = checkpoint_dir / f"{path.stem}.pqt"
    if not cache.exists():
        session = load_session([path])
        n = len(session["xyz"])
        if n < N_PICK or len(session["choice"]) < MIN_TRIALS:
            return []
        with np.load(path) as z:
            eid = str(z["eid"])
        rows = all_score_rows(session, [np.arange(n)], [dict(pid=path.stem, session=eid)])
        tmp = cache.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        tmp.replace(cache)
        return rows
    return pd.read_parquet(cache).to_dict("records")


def run(modality="bwm"):
    warnings.filterwarnings("ignore")
    files = sorted(feature_dir(modality).glob("*.npz"))
    checkpoints = OUT_V2 / f"all_probe_{modality}"
    checkpoints.mkdir(parents=True, exist_ok=True)
    res = []
    for i, f in enumerate(files, start=1):
        rows = decode_insertion(f, checkpoints)
        res.extend(rows)
        print(i, len(files), f.stem, len(rows), flush=True)
    if not res:
        raise ValueError(f"No eligible probe features for {modality} in {feature_dir(modality)}")
    d = pd.DataFrame(res)
    OUT_V2.mkdir(parents=True, exist_ok=True)
    d.to_parquet(probe_output(modality))
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", nargs="*", default=["bwm", STREAMLINE_MODALITY])
    args = parser.parse_args()
    for modality in args.modality:
        if modality not in ("bwm", STREAMLINE_MODALITY):
            parser.error(f"unsupported BWM modality: {modality}")
        d = run(modality)
        print(d.groupby("target")[["all"]].describe())
