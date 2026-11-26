#!/usr/bin/env python3
"""Decoding per region instead of per bin, for the region / session variance figure
(region_variance.py).

Mesoscope: per session and Beryl region, all isocortex neurons of the session in
that region (>= N_PICK), hemispheres pooled, same decoders and trial handling as
decode_v2 (coverage, excluded sessions).
BWM: the full-probe decodes of decode_probe.py; each probe gets the Beryl region
at its brain entry point (histology-aligned trajectory), read off the atlas
ENTRY_DEPTH_UM below the cortical surface. The majority Beryl region of the
probe's isocortex units within the relative cutoff is stored as a check.

Shuffle control (--shuffle): the same decoders with the trials of all labels and of wheel
speed permuted jointly (neural data untouched), N_SHUFFLE permutations per set; columns
shuf_0.. in output/v2/decoding_{meso_region,bwm_probe}_shuf_auc.pqt.

Usage: python decode_region.py [--shuffle [--meso-only]]
Writes output/v2/decoding_meso_region_auc.pqt and output/v2/decoding_bwm_probe_region_auc.pqt.
"""
import warnings
import zlib

import numpy as np
import pandas as pd

from common import OUT, feature_dir
from decode_probe import probe_output
from decode_v2 import (MIN_TRIALS, N_PICK, OUT_V2, apply_coverage, decode_sets,
                       TARGETS, excluded_sessions, valid_pools)
from sessions import load_session, session_files

ENTRY_DEPTH_PCT = 25
N_SHUFFLE = 1
LABELS = ("stim_left", "choice", "reward", "wheel_y")


def decode_shuffled(s, sets, seed, n_shuffle=N_SHUFFLE, *, wheel=True):
    """{target: (n_sets, N_SHUFFLE)} scores with trials of labels and wheel speed permuted."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_shuffle):
        perm = rng.permutation(len(s["choice"]))
        out.append(decode_sets(dict(s, **{k: s[k][perm] for k in LABELS}), sets, wheel=wheel))
    return {t: np.stack([o[t] for o in out], axis=1) for t in out[0]}


def shuffled_rows(sc, keys):
    return [dict(**key, target=t, **{f"shuf_{i}": v for i, v in enumerate(sc[t][j])})
            for j, key in enumerate(keys) for t in sc if j < len(sc[t])]


def meso(shuffle=False):
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    warnings.filterwarnings("ignore")
    excl = excluded_sessions()
    rows = []
    groups = [(k, v) for k, v in session_files("meso").items() if k not in excl]
    suffix = "_shuf" if shuffle else ""
    prior_path = OUT / "v2" / f"decoding_meso_region{suffix}_auc.pqt"
    prior = pd.read_parquet(prior_path) if prior_path.exists() else pd.DataFrame()
    previous = dict(tuple(prior.groupby("session"))) if len(prior) else {}
    for i, (sid, files) in enumerate(groups):
        s = apply_coverage(sid, load_session(files), "meso")
        if len(s["choice"]) < MIN_TRIALS:
            continue
        reg = br.id2acronym(s["atlas_id"], mapping="Beryl")
        regions = [r for r in np.unique(reg) if (reg == r).sum() >= N_PICK]
        old = previous.get(sid)
        if old is not None:
            reused = old.loc[old.region.isin(regions)]
            complete = reused.groupby("region").target.nunique().eq(len(TARGETS))
            keep = complete[complete].index
            rows.extend(reused.loc[reused.region.isin(keep)].to_dict("records"))
            regions = [r for r in regions if r not in keep]
        if not regions:
            continue
        sets = [np.flatnonzero(reg == r) for r in regions]
        if shuffle:
            rows += shuffled_rows(decode_shuffled(s, sets, zlib.crc32(sid.encode())),
                                  [dict(session=sid, region=r) for r in regions])
            print("meso shuffle", i + 1, len(groups), sid, flush=True)
            continue
        sc = decode_sets(s, sets)
        rows += [dict(session=sid, region=r, n_neurons=len(idx), n_trials=len(s["choice"]), target=t, all=sc[t][j])
                 for j, (r, idx) in enumerate(zip(regions, sets)) for t in sc]
        print("meso", i + 1, len(groups), sid, regions, flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(OUT_V2 / f"decoding_meso_region{'_shuf' if shuffle else ''}_auc.pqt")
    return d


def bwm_shuffle(*, wheel=True):
    warnings.filterwarnings("ignore")
    pids = pd.read_parquet(probe_output("bwm")).pid.unique()
    prior_path = OUT / "v2" / "decoding_bwm_probe_shuf_auc.pqt"
    previous = {}
    if wheel and prior_path.exists():
        prior = pd.read_parquet(prior_path)
        previous = dict(tuple(prior.loc[prior.target.isin(("wheel", "wheel_trial"))].groupby("pid")))
    rows = []
    for i, pid in enumerate(pids):
        s = load_session([feature_dir("bwm") / f"{pid}.npz"])
        units = [np.arange(len(s["xyz"]))]
        pools = {t: [p for p in valid_pools(s, units, t) if len(p) >= N_PICK] for t in TARGETS}
        old = previous.get(pid)
        reuse_wheel = (old is not None and old.target.nunique() == 2 and pools["wheel"]
                       and len(pools["wheel"][0]) == len(units[0]))
        if reuse_wheel:
            rows.extend(old.to_dict("records"))
        rows += shuffled_rows(decode_shuffled(s, pools, zlib.crc32(pid.encode()),
                                            n_shuffle=3, wheel=wheel and not reuse_wheel),
                              [dict(pid=pid)])
        print("bwm shuffle", i + 1, len(pids), pid, flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(OUT_V2 / "decoding_bwm_probe_shuf_auc.pqt")
    return d


def entry_regions(positions, atlas):
    """Beryl region nearest 25% relative depth in each entry column."""
    from make_bwm_depth import streamline_depth_percent

    regions = np.full(len(positions), None, dtype=object)
    finite = np.isfinite(positions).all(axis=1)
    if not finite.any():
        return regions
    xy = positions[finite] / 1e3
    nz = atlas.bc.nz
    x = np.repeat(atlas.bc.x2i(xy[:, 0], mode="clip"), nz)
    y = np.repeat(atlas.bc.y2i(xy[:, 1], mode="clip"), nz)
    z = np.tile(np.arange(nz), len(xy))
    xyz = atlas.bc.i2xyz(np.c_[x, y, z])
    depths = streamline_depth_percent(xyz * 1e3).reshape(len(xy), nz)
    selected = []
    rows = []
    for i, (row, d) in enumerate(zip(np.flatnonzero(finite), depths)):
        cortex = np.flatnonzero(np.isfinite(d))
        if cortex.size:
            first = np.split(cortex, np.flatnonzero(np.diff(cortex) > 1) + 1)[0]
            selected.append(i * nz + first[np.argmin(abs(d[first] - ENTRY_DEPTH_PCT))])
            rows.append(row)
    if rows:
        labels = atlas.get_labels(xyz[selected], mapping="Beryl")
        regions[rows] = atlas.regions.id2acronym(labels)
    return regions


def bwm():
    from iblatlas.atlas import AllenAtlas
    from make_bwm_depth import STREAMLINE_MODALITY

    ba = AllenAtlas()
    d = pd.read_parquet(probe_output("bwm"))
    p = d.drop_duplicates("pid").set_index("pid")
    p["region"] = entry_regions(p[["entry_x", "entry_y"]].to_numpy(), ba)
    major = {}
    for pid in p.index:
        f = feature_dir(STREAMLINE_MODALITY) / f"{pid}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            acr = ba.regions.id2acronym(z["atlas_id"], mapping="Beryl")
        major[pid] = pd.Series(acr).mode().iloc[0]
    p["region_units"] = pd.Series(major)
    prior_path = OUT / "v2" / "decoding_bwm_probe_region_auc.pqt"
    if prior_path.exists():
        prior = pd.read_parquet(prior_path).drop_duplicates("pid").set_index("pid")
        p[["region", "region_units"]].join(prior.region.rename("former_region")).to_csv(
            OUT_V2 / "bwm_probe_region_audit.csv")
    d = d.join(p[["region", "region_units"]], on="pid")
    d.to_parquet(OUT_V2 / "decoding_bwm_probe_region_auc.pqt")
    return d


if __name__ == "__main__":
    import sys
    if "--shuffle" in sys.argv:
        if "--meso-only" not in sys.argv:
            bwm_shuffle()
        meso(shuffle=True)
        sys.exit()
    b = bwm().drop_duplicates("pid")
    print(b.region.value_counts().head(20))
    print("entry region == majority superficial-unit region:", (b.region == b.region_units).mean())
    m = meso()
    print(m.drop_duplicates(["session", "region"]).region.value_counts())
