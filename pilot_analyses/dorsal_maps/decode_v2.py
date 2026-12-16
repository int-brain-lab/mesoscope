#!/usr/bin/env python3
"""All-neuron decoding and shared decoder settings for the dorsal report.

Use decode_v2.py for mesoscope hexagons, decode_probe.py for BWM insertions,
and decode_top10.py for full-session best-ten scores.
"""
import sys
import warnings
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
import torch

from common import FEATURE_ROOT, MIN_NEURONS, OUT, REPORT_OUT, bin_neurons
from gpu_decode import DEVICE, decode_binary
from sessions import load_session, session_files

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wheel_decoding2"))
import ridge  # noqa: E402

HEX_V2 = 0.5
REPORT_HEX_SIZE = 0.25  # mm, centre to vertex
REPORT_HEX_MIN_NEURONS = 100
N_PICK = MIN_NEURONS
MIN_TRIALS = 50
WHEEL = dict(inner="loto", lags=(-1, 0, 1))
BINARY = ("stim", "choice", "feedback")
TARGETS = BINARY + ("wheel", "wheel_trial")
OUT_V2 = REPORT_OUT


def decode_sets(s, sets, binary=True, *, wheel=True):
    target_sets = sets if isinstance(sets, dict) else dict.fromkeys(TARGETS, sets)
    out = {}
    if binary:
        labels = {"stim": s["stim_left"], "choice": (s["choice"] == 1).astype(int), "feedback": s["reward"]}
        Xt = torch.as_tensor(s["X_task"], device=DEVICE, dtype=torch.float64)
        out = {t: decode_binary(Xt[:, :, j].T, target_sets[t], labels[t], roc_auc=True)
               for j, t in enumerate(BINARY)}
    if not wheel:
        return out
    F = s["X_wheel"].astype(np.float64).transpose(1, 2, 0)
    for target, mode in (("wheel", "speed"), ("wheel_trial", "residual")):
        pool = target_sets[target]
        out[target] = ridge.decode(F, pool, s["wheel_y"], target=mode, **WHEEL) if pool else []
    return out


def valid_neurons(session, target):
    """Finite, nonconstant features for a decoder target after trial QC."""
    x = (session["X_task"][:, :, BINARY.index(target)] if target in BINARY
         else session["X_wheel"].reshape(len(session["xyz"]), -1))
    valid = np.isfinite(x).all(axis=1) & (np.ptp(x, axis=1) > 0)
    if target not in BINARY and not np.isfinite(session["wheel_y"]).all():
        valid[:] = False
    return valid


def valid_pools(session, pools, target):
    valid = valid_neurons(session, target)
    return [pool[valid[pool]] for pool in pools]


def sample_decoder_units(pool, candidates, size, *, seed, session, location):
    """Use the same random neuron ordering for a location across decoder targets."""
    rng = np.random.default_rng(crc32(f"{seed}:{session}:{location}".encode()))
    order = rng.permutation(pool)
    return np.sort(order[np.isin(order, candidates)][:size])


def all_score_rows(session, pools, locations, cached=None, *, min_neurons=N_PICK):
    target_pools = {t: valid_pools(session, pools, t) for t in TARGETS}
    keep = {t: [i for i, p in enumerate(target_pools[t]) if len(p) >= min_neurons] for t in TARGETS}
    n_trials = len(session["choice"])
    reused = {}
    if cached:
        for t, indices in keep.items():
            for i in indices:
                key = (locations[i]["hex"], t, len(target_pools[t][i]), n_trials)
                if key in cached:
                    reused[t, i] = cached[key]
    pending = {t: [i for i in indices if (t, i) not in reused] for t, indices in keep.items()}
    sets = {t: [target_pools[t][i] for i in pending[t]] for t in TARGETS}
    scores = decode_sets(session, sets) if any(sets.values()) else {t: [] for t in TARGETS}
    values = {(t, i): score for t in TARGETS for i, score in zip(pending[t], scores[t])}
    values.update(reused)
    return [
        dict(**locations[i], target=t, n_neurons=len(target_pools[t][i]),
             n_trials=n_trials, all=values[t, i])
        for t in TARGETS for i in keep[t]
    ]


TRIAL_KEYS = ("X_task", "X_wheel")
MIN_COVERED = 0.5


def apply_coverage(sid, s, modality):
    """Drop mesoscope trials whose windows are not covered by imaging."""
    f = FEATURE_ROOT / "meso_trial_coverage" / f"{sid}.npy"
    if modality != "meso" or not f.exists():
        return s
    ok = np.load(f)
    if ok.all() or len(ok) != len(s["choice"]):
        return s
    if ok.mean() < MIN_COVERED:      # mostly outside the imaging: clock alignment suspect, drop the session
        ok[:] = False
    s = dict(s)
    for k, v in s.items():
        if k in TRIAL_KEYS:
            s[k] = v[:, ok]
        elif k not in ("xyz", "atlas_id") and np.ndim(v) and len(v) == len(ok):
            s[k] = v[ok]
    return s


# Mesoscope sessions whose task and imaging clocks disagree: the cross-correlation of
# population activity (FOV_00) with wheel speed peaks far from lag 0 (good sessions peak
# within +-0.4 s), and all-neuron decoding of every variable is at chance.
CLOCK_OFFSET = {"bd92d5ef-0f42-4643-a7d2-110a8843e557": -146.0,   # s, r 0.11 there vs -0.01 at 0
                "38438b7d-dc9d-4540-9b85-60571629b886": -337.6}   # 333 s gap in mpci.times


def excluded_sessions():
    """Mesoscope sessions left out: clock offsets (CLOCK_OFFSET) and sessions with fewer
    than MIN_COVERED of their trials inside the imaging."""
    d = FEATURE_ROOT / "meso_trial_coverage"
    low = {f.stem for f in d.glob("*.npy") if 0 < np.load(f).size and np.load(f).mean() < MIN_COVERED} \
        if d.exists() else set()
    return low | set(CLOCK_OFFSET)


def run_session(sid, s, hex_size, cached=None, *, min_neurons=None):
    if len(s["choice"]) < MIN_TRIALS:
        return pd.DataFrame()
    if min_neurons is None:
        min_neurons = REPORT_HEX_MIN_NEURONS if hex_size == REPORT_HEX_SIZE else N_PICK
    keys = bin_neurons(s["xyz"], size=hex_size)
    bins, counts = np.unique(keys, return_counts=True)
    bins = bins[counts >= min_neurons]
    pools = [np.flatnonzero(keys == k) for k in bins]
    locations = [dict(session=sid, hex=k) for k in bins]
    return pd.DataFrame(all_score_rows(s, pools, locations, cached, min_neurons=min_neurons)) if pools else pd.DataFrame()


def eligible_meso_hex_scores(scores):
    """Apply the report hex-grid cutoff to cached all-neuron or best-ten scores."""
    return scores if scores.empty else scores.loc[scores.n_neurons.ge(REPORT_HEX_MIN_NEURONS)]


def out_name(modality, hex_size=HEX_V2, *, legacy=False):
    metric = '' if legacy else '_auc'
    return OUT_V2 / f"decoding_{modality}{'' if hex_size == HEX_V2 else f'_hex{hex_size:g}'}{metric}.pqt"


def run(modality, hex_size=HEX_V2):
    warnings.filterwarnings("ignore")
    OUT_V2.mkdir(exist_ok=True)
    excluded = excluded_sessions() if modality == "meso" else set()
    groups = [(sid, files) for sid, files in session_files(modality, report=True).items()
              if sid not in excluded]
    res, base = [], []
    prior = {}
    path = OUT / "v2" / out_name(modality, hex_size).name
    standard_meso = modality == "meso" and hex_size == REPORT_HEX_SIZE
    min_neurons = REPORT_HEX_MIN_NEURONS if standard_meso else N_PICK
    if standard_meso and path.exists():
        # Meso task/wheel features, coverage masks, folds and decoder scores are unchanged.
        old = pd.read_parquet(path).dropna(subset=["all"])
        prior = {sid: g.set_index(["hex", "target", "n_neurons", "n_trials"])["all"].to_dict()
                 for sid, g in old.groupby("session")}
    checkpoint = OUT_V2 / f"all_{modality}_hex{hex_size:g}"
    checkpoint.mkdir(exist_ok=True)
    for i, (sid, files) in enumerate(groups, start=1):
        s = apply_coverage(sid, load_session(files), modality)
        path = checkpoint / f"{sid}.pqt"
        if path.exists():
            df = pd.read_parquet(path)
        else:
            df = run_session(sid, s, hex_size, prior.get(sid), min_neurons=min_neurons)
            tmp = path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(path)
        res.append(eligible_meso_hex_scores(df) if standard_meso else df)
        if len(s["choice"]) >= MIN_TRIALS:
            base.append(dict(session=sid, bin_baseline=ridge.bin_baseline(s["wheel_y"])))
        print(modality, i, len(groups), sid, len(df), flush=True)
    out = pd.concat(res, ignore_index=True)
    out.to_parquet(out_name(modality, hex_size))
    pd.DataFrame(base).to_parquet(OUT_V2 / f"wheel_baseline_{modality}.pqt")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("modality", nargs="*", default=["meso"])
    ap.add_argument("--hex", type=float, default=REPORT_HEX_SIZE, help="hexagon centre-to-vertex size, mm")
    a = ap.parse_args()
    for m in a.modality:
        run(m, a.hex)
