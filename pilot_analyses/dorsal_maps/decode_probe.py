#!/usr/bin/env python3
"""Decode BWM activity per probe and attach its insertion coordinates.

Use all eligible isocortex units on each probe. Coordinates are Alyx trajectory entry points, preferring aligned
histology, then histology, then micro-manipulator records.

Usage: python decode_probe.py [bwm bwm_pial50pct]
Writes output/v7_matched/decoding_<modality>_probe_auc.pqt.
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from common import OUT, feature_dir
from decode_v2 import MIN_TRIALS, N_PICK, OUT_V2, all_score_rows
from make_bwm_depth import STREAMLINE_MODALITY
from sessions import load_session

PROVENANCE = ("Ephys aligned histology track", "Histology track", "Micro-manipulator")


def entry_points(pids):
    from one.api import ONE
    one = ONE(base_url="https://alyx.internationalbrainlab.org")
    rows = {}
    for prov in PROVENANCE:
        todo = [p for p in pids if p not in rows]
        for i in range(0, len(todo), 50):
            for t in one.alyx.rest("trajectories", "list", provenance=prov,
                                   django=f"probe_insertion__in,{todo[i:i + 50]}"):
                rows.setdefault(t["probe_insertion"], dict(entry_x=t["x"] / 1e3, entry_y=t["y"] / 1e3,
                                                           provenance=prov))
    return pd.DataFrame.from_dict(rows, orient="index",
                                  columns=["entry_x", "entry_y", "provenance"])


def probe_output(modality, *, legacy=False):
    suffix = "" if legacy else "_auc"
    return OUT_V2 / f"decoding_{modality}_probe{suffix}.pqt"


def probe_positions(pids):
    path = OUT_V2 / "probe_positions.pqt"
    columns = ["entry_x", "entry_y", "provenance"]
    prior = OUT / "v2" / "decoding_bwm_probe_auc.pqt"
    if path.exists():
        positions = pd.read_parquet(path)
    elif prior.exists():
        positions = pd.read_parquet(prior).drop_duplicates("pid").set_index("pid")[columns]
        positions = positions.dropna(subset=["entry_x", "entry_y"])
    else:
        positions = pd.DataFrame(columns=columns)
    missing = sorted(set(pids) - set(positions.index))
    if missing:
        new = entry_points(missing).reindex(missing)
        positions = pd.concat([positions, new])
        OUT_V2.mkdir(exist_ok=True)
        positions.to_parquet(path)
    return positions.reindex(pids)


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
    d = d.join(probe_positions(d.pid.unique().tolist()), on="pid")
    if d.entry_x.isna().all():
        raise ValueError(f"No Alyx insertion positions returned for {modality}")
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
        print(d.drop_duplicates("pid").provenance.value_counts(dropna=False))
