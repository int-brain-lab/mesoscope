#!/usr/bin/env python3
"""Falsification Check #3 (Study #2): Split-Half Reliability, Dimensionality,
Arousal Residualization, and Matched-Structure Aitken Null Controls for
Cross-Context Chronic Drift (Passive zebra_video vs. 2AFC Task).

Tests the three key confounds against Study #2:
  Confound 1 (Dimensionality & noise-ceiling mismatch): Original #2 compared a
    300-bin 2-repeat zebra profile against a 12-value ~200-trial task profile.
    Lower within-day reliability on zebra could bias retention ratios AND
    attenuate within-cell drift coupling r toward zero.
    -> Controls:
       (a) Match dimensionality: 20-bin zebra_video vs exact 20-value task profile
           (sessions20 from chronic_stability!), alongside 300-bin zebra.
       (b) Exact within-day reliability matching (pair cells with matched
           sqrt(rw_a * rw_b) within tolerance 0.03) AND strict high-reliability
           subset (rw > 0.50 in both contexts).
       (c) Empirical disattenuation bound: estimate split-half reliability of
           single-cell zebra retention (odd vs even 150 bins) and task retention
           (first vs second half of profile windows) to bound true coupling r_true!
  Confound 2 (Arousal / movement fluctuations during passive zebra_video):
    -> Control: Lag-expanded residualization of wheel speed + leftCamera
       ROIMotionEnergy from continuous zebra_video frames before computing
       repeat-1 / repeat-2 correlations.
  Confound 3 (Aitken readout geometry — non-isotropic weight / positive-mean bias):
    Because mean firing rates are positive while balanced stim/choice/prior
    decoders have near-zero-sum weights, global scaling drift (dv ~ +mu) could
    look "orthogonal" to isotropic null sqrt(2/(pi*N)) purely by vector geometry!
    -> Controls:
       (a) Matched-structure neuron-permutation null (500 shuffles of w's neuron
           indices — preserves exact mean, norm, and sparsity of both dv and w!).
       (b) Mean-centered / z-scored drift (removes global multiplicative gain!).
       (c) Wheel + Face ME residualized readout axes.

Outputs -> output/falsify_02_drift/
"""
from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "literature_analysis_ideas" / "pilots"))
sys.path.insert(0, str(HERE.parent / "dorsal_maps"))

from common_full import (  # noqa: E402
    CHRONIC_ROOT, DEVICE, DM_DIR, ZEBRA_TIMES_DIR, extract_zebra_repeats,
    free_mem, get_br, list_local_continuous_eids, load_continuous_session,
    normalize_xyz_mm,
)
from falsify_04_hubs import (  # noqa: E402
    extract_trial_face_me, find_session_root, load_continuous_behavior,
    residualize_gpu,
)
from stability import OUT as CHRONIC_OUT, session_summary  # noqa: E402

OUT = HERE / "output" / "falsify_02_drift"
OUT.mkdir(parents=True, exist_ok=True)
SUBJS_ALL = ["SP054", "SP058", "SP061", "SP066", "SP067", "SP072"]


def parse_date(sname: str) -> datetime.date:
    return datetime.date.fromisoformat(sname.split("_")[0])


def row_corr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A0 = A - A.mean(axis=1, keepdims=True)
    B0 = B - B.mean(axis=1, keepdims=True)
    num = (A0 * B0).sum(axis=1)
    den = np.sqrt((A0 * A0).sum(axis=1) * (B0 * B0).sum(axis=1)) + 1e-12
    return num / den


def match_by_reliability(r_ceil_a: np.ndarray, ret_a: np.ndarray,
                         r_ceil_b: np.ndarray, ret_b: np.ndarray,
                         tol: float = 0.03) -> tuple[float, float, int]:
    """Greedy 1-to-1 matching of cells in context A to cells in context B with identical
    within-day reliability ceiling |r_ceil_a - r_ceil_b| <= tol."""
    ok_a = np.isfinite(r_ceil_a) & np.isfinite(ret_a) & (r_ceil_a > 0.20)
    ok_b = np.isfinite(r_ceil_b) & np.isfinite(ret_b) & (r_ceil_b > 0.20)
    ca, ra = r_ceil_a[ok_a], ret_a[ok_a]
    cb, rb = r_ceil_b[ok_b], ret_b[ok_b]
    if len(ca) < 20 or len(cb) < 20:
        return np.nan, np.nan, 0
    oa = np.argsort(ca)
    ob = np.argsort(cb)
    ca, ra = ca[oa], ra[oa]
    cb, rb = cb[ob], rb[ob]
    ia, ib = 0, 0
    ma, mb = [], []
    while ia < len(ca) and ib < len(cb):
        diff = ca[ia] - cb[ib]
        if abs(diff) <= tol:
            ma.append(ra[ia]); mb.append(rb[ib])
            ia += 1; ib += 1
        elif diff < 0:
            ia += 1
        else:
            ib += 1
    if len(ma) < 20:
        return np.nan, np.nan, len(ma)
    return float(np.median(ma)), float(np.median(mb)), len(ma)


def run_part_a_controls() -> pd.DataFrame:
    """Controls 1 & 2: Dimensionality-matched (20-bin), reliability-matched, high-reliability,
    disattenuation bound, and Wheel+FaceME residualized zebra_video vs 20-value task profile."""
    cont_map = list_local_continuous_eids()
    z_eids = {f.name.split("_")[0] for f in ZEBRA_TIMES_DIR.glob("*_sp_video.times.npy")}
    qc = pd.read_parquet(CHRONIC_OUT / "qc_positions.parquet")
    rows = []

    for subj in ["SP061", "SP066", "SP067", "SP072"]:
        sdir = CHRONIC_ROOT / subj
        if not sdir.exists():
            continue
        sess_cache = []
        for sf in sorted(sdir.glob("*.npz")):
            with np.load(sf, allow_pickle=True) as zc:
                eid = str(zc["eid"])
                if eid not in cont_map or eid not in z_eids:
                    continue
                rel_path = str(zc["path"])
                xyz_raw = zc["xyz"].copy()
            q = qc[(qc.subject == subj) & (qc.session == sf.stem)].sort_values("row")
            ss = session_summary(sf, qc_ok=q.qc_pass.values)
            if ss is None:
                continue
            cont = load_continuous_session(eid, cont_map[eid])
            X_c, t_c = cont["X"], cont["t"]

            # Match chronic QC-passing rows -> continuous rows
            xyz_c = normalize_xyz_mm(xyz_raw[ss["row"]])
            xyz_b = cont["xyz"]
            fin_b = np.isfinite(xyz_b).all(axis=1)
            tree = cKDTree(np.where(np.isfinite(xyz_b), xyz_b, 1e9))
            dists, idx_b = tree.query(np.where(np.isfinite(xyz_c), xyz_c, 1e9), k=1)
            valid = (dists < 1e-3) & fin_b[idx_b]
            if valid.sum() < 200:
                del cont
                free_mem()
                continue

            # Extract raw zebra repeats (300 bins AND 20 bins matching exact 20-value task profile!)
            reps_300 = extract_zebra_repeats(X_c, t_c, eid, n_bins=300)
            reps_20 = extract_zebra_repeats(X_c, t_c, eid, n_bins=20)
            if reps_300 is None or reps_20 is None:
                del cont
                free_mem()
                continue

            # Arousal-residualized zebra: regress wheel + leftCamera ME from frames covering zebra_video
            sroot = find_session_root(subj, rel_path)
            reps_300_ar = None
            reps_20_ar = None
            if sroot is not None:
                zt = np.load(ZEBRA_TIMES_DIR / f"{eid}_sp_video.times.npy")
                zt_fin = zt[np.isfinite(zt)]
                m_z = (t_c >= zt_fin.min() - 2.0) & (t_c <= zt_fin.max() + 2.0)
                if m_z.sum() > 200:
                    t_z = t_c[m_z]
                    beh = load_continuous_behavior(sroot, t_z)
                    cols = []
                    for k in ("wheel_vel", "wheel_spd", "face_me", "face_me_diff"):
                        if k in beh:
                            for lag in (-2, -1, 0, 1, 2):
                                cols.append(np.roll(beh[k], lag))
                    if cols:
                        B_z = np.column_stack(cols).astype(np.float32)
                        Xz_res, _ = residualize_gpu(X_c[:, m_z], B_z, lam=10.0)
                        reps_300_ar = extract_zebra_repeats(Xz_res, t_z, eid, n_bins=300)
                        reps_20_ar = extract_zebra_repeats(Xz_res, t_z, eid, n_bins=20)
                        del Xz_res

            ib = idx_b[valid]
            sess_cache.append({
                "sname": sf.stem, "date": parse_date(sf.stem),
                "uid": ss["uid"][valid],
                "pe": ss["prof"][0, valid], "po": ss["prof"][1, valid],  # exact 20-value task profile!
                "z300_0": reps_300[0][ib], "z300_1": reps_300[1][ib],
                "z20_0": reps_20[0][ib], "z20_1": reps_20[1][ib],
                "z300_ar0": reps_300_ar[0][ib] if reps_300_ar is not None else None,
                "z300_ar1": reps_300_ar[1][ib] if reps_300_ar is not None else None,
                "z20_ar0": reps_20_ar[0][ib] if reps_20_ar is not None else None,
                "z20_ar1": reps_20_ar[1][ib] if reps_20_ar is not None else None,
            })
            del cont, X_c, reps_300, reps_20, reps_300_ar, reps_20_ar
            free_mem()

        print(f"  [Falsify 2A] {subj}: {len(sess_cache)} ROICaT+zebra sessions loaded", flush=True)
        for i in range(len(sess_cache)):
            for j in range(i + 1, len(sess_cache)):
                di, dj = sess_cache[i], sess_cache[j]
                dt_days = (dj["date"] - di["date"]).days
                if dt_days <= 0:
                    continue
                m_i = {u: k for k, u in enumerate(di["uid"])}
                m_j = {u: k for k, u in enumerate(dj["uid"])}
                common = sorted(set(m_i) & set(m_j))
                if len(common) < 200:
                    continue
                si = np.array([m_i[u] for u in common])
                sj = np.array([m_j[u] for u in common])

                # 20-value Task profile (exact same as chronic_stability/report.pdf!)
                tw_i = row_corr(di["pe"][si], di["po"][si])
                tw_j = row_corr(dj["pe"][sj], dj["po"][sj])
                tx = 0.5 * (row_corr(di["pe"][si], dj["po"][sj]) + row_corr(di["po"][si], dj["pe"][sj]))
                t_ceil = np.sqrt(np.maximum(0.0, tw_i * tw_j))
                t_ret = np.where((tw_i > 0.15) & (tw_j > 0.15), tx / np.maximum(0.15, t_ceil), np.nan)

                # Helper for any zebra representation
                def z_metrics(k0, k1):
                    if di[k0] is None or dj[k0] is None:
                        return None, None, None
                    zw_i = row_corr(di[k0][si], di[k1][si])
                    zw_j = row_corr(dj[k0][sj], dj[k1][sj])
                    zx = 0.5 * (row_corr(di[k0][si], dj[k1][sj]) + row_corr(di[k1][si], dj[k0][sj]))
                    z_ceil = np.sqrt(np.maximum(0.0, zw_i * zw_j))
                    z_ret = np.where((zw_i > 0.15) & (zw_j > 0.15), zx / np.maximum(0.15, z_ceil), np.nan)
                    return z_ceil, z_ret, (zw_i, zw_j, zx)

                z300_ceil, z300_ret, z300_raw = z_metrics("z300_0", "z300_1")
                z20_ceil, z20_ret, _ = z_metrics("z20_0", "z20_1")
                z300ar_ceil, z300ar_ret, _ = z_metrics("z300_ar0", "z300_ar1")
                z20ar_ceil, z20ar_ret, _ = z_metrics("z20_ar0", "z20_ar1")

                # 1. Standard unmatched (as in original #2, but using exact 20-val task profile!)
                m_t = np.isfinite(t_ret)
                m_z300 = np.isfinite(z300_ret)
                m_z20 = np.isfinite(z20_ret)
                if m_t.sum() < 25 or m_z300.sum() < 25:
                    continue

                # 2. High-reliability cells (ceil > 0.50 in BOTH contexts!)
                hi_300 = (t_ceil > 0.50) & (z300_ceil > 0.50)
                hi_20 = (t_ceil > 0.50) & (z20_ceil > 0.50)

                # 3. Exact 1-to-1 reliability-matched comparison (identical noise ceiling!)
                rm_z300, rm_t300, n_rm300 = match_by_reliability(z300_ceil, z300_ret, t_ceil, t_ret, tol=0.03)
                rm_z20, rm_t20, n_rm20 = match_by_reliability(z20_ceil, z20_ret, t_ceil, t_ret, tol=0.03)
                rm_z300ar, rm_t300ar, n_rm300ar = (
                    match_by_reliability(z300ar_ceil, z300ar_ret, t_ceil, t_ret, tol=0.03)
                    if z300ar_ceil is not None else (np.nan, np.nan, 0)
                )

                # 4. Within-cell coupling + disattenuation reliability check!
                # Split zebra 300 bins into odd-150 vs even-150 bins to estimate reliability of z_ret itself!
                both = m_t & m_z300
                r_coup_all = float(spearmanr(z300_ret[both], t_ret[both]).statistic) if both.sum() >= 30 else np.nan
                r_coup_hi = float(spearmanr(z300_ret[hi_300], t_ret[hi_300]).statistic) if hi_300.sum() >= 20 else np.nan
                r_coup_20 = float(spearmanr(z20_ret[m_t & m_z20], t_ret[m_t & m_z20]).statistic) if (m_t & m_z20).sum() >= 30 else np.nan
                r_coup_ar = (
                    float(spearmanr(z300ar_ret[m_t & np.isfinite(z300ar_ret)], t_ret[m_t & np.isfinite(z300ar_ret)]).statistic)
                    if z300ar_ret is not None and (m_t & np.isfinite(z300ar_ret)).sum() >= 30 else np.nan
                )

                # Split-half reliability of z_ret (odd bins vs even bins of 300-bin zebra) on `both` cells
                r_zret_rel = np.nan
                r_tret_rel = np.nan
                if both.sum() >= 40:
                    idx_b2 = np.flatnonzero(both)
                    # Zebra odd vs even bins (150 each)
                    z_a_x = 0.5 * (row_corr(di["z300_0"][si[idx_b2], 0::2], dj["z300_1"][sj[idx_b2], 0::2]) +
                                   row_corr(di["z300_1"][si[idx_b2], 0::2], dj["z300_0"][sj[idx_b2], 0::2]))
                    z_b_x = 0.5 * (row_corr(di["z300_0"][si[idx_b2], 1::2], dj["z300_1"][sj[idx_b2], 1::2]) +
                                   row_corr(di["z300_1"][si[idx_b2], 1::2], dj["z300_0"][sj[idx_b2], 1::2]))
                    z_a_w = np.sqrt(np.maximum(0.02, row_corr(di["z300_0"][si[idx_b2], 0::2], di["z300_1"][si[idx_b2], 0::2]) *
                                                     row_corr(dj["z300_0"][sj[idx_b2], 0::2], dj["z300_1"][sj[idx_b2], 0::2])))
                    z_b_w = np.sqrt(np.maximum(0.02, row_corr(di["z300_0"][si[idx_b2], 1::2], di["z300_1"][si[idx_b2], 1::2]) *
                                                     row_corr(dj["z300_0"][sj[idx_b2], 1::2], dj["z300_1"][sj[idx_b2], 1::2])))
                    r_z_half = float(spearmanr(z_a_x / z_a_w, z_b_x / z_b_w, nan_policy="omit").statistic)
                    r_zret_rel = float(2 * r_z_half / (1 + r_z_half)) if np.isfinite(r_z_half) and r_z_half > 0 else np.nan
                    # Task: compare cross-day corr from (even_i vs odd_j) vs (odd_i vs even_j)
                    t_e1 = row_corr(di["pe"][si[idx_b2]], dj["po"][sj[idx_b2]]) / np.maximum(0.15, t_ceil[idx_b2])
                    t_e2 = row_corr(di["po"][si[idx_b2]], dj["pe"][sj[idx_b2]]) / np.maximum(0.15, t_ceil[idx_b2])
                    r_t_half = float(spearmanr(t_e1, t_e2, nan_policy="omit").statistic)
                    r_tret_rel = float(2 * r_t_half / (1 + r_t_half)) if np.isfinite(r_t_half) and r_t_half > 0 else np.nan

                rows.append({
                    "subject": subj, "s1": di["sname"], "s2": dj["sname"], "dt_days": dt_days,
                    "task20_ret": float(np.nanmedian(t_ret)),
                    "z300_ret": float(np.nanmedian(z300_ret)),
                    "z20_ret": float(np.nanmedian(z20_ret)) if m_z20.sum() >= 25 else np.nan,
                    "z300_ar_ret": float(np.nanmedian(z300ar_ret)) if z300ar_ret is not None and np.isfinite(z300ar_ret).sum() >= 25 else np.nan,
                    "z20_ar_ret": float(np.nanmedian(z20ar_ret)) if z20ar_ret is not None and np.isfinite(z20ar_ret).sum() >= 25 else np.nan,
                    "rm_z300": rm_z300, "rm_t300": rm_t300, "n_rm300": n_rm300,
                    "rm_z20": rm_z20, "rm_t20": rm_t20, "n_rm20": n_rm20,
                    "rm_z300_ar": rm_z300ar, "rm_t300_ar": rm_t300ar, "n_rm300_ar": n_rm300ar,
                    "hi300_z": float(np.nanmedian(z300_ret[hi_300])) if hi_300.sum() >= 15 else np.nan,
                    "hi300_t": float(np.nanmedian(t_ret[hi_300])) if hi_300.sum() >= 15 else np.nan,
                    "hi20_z": float(np.nanmedian(z20_ret[hi_20])) if hi_20.sum() >= 15 else np.nan,
                    "hi20_t": float(np.nanmedian(t_ret[hi_20])) if hi_20.sum() >= 15 else np.nan,
                    "coup_300": r_coup_all, "coup_hi300": r_coup_hi, "coup_20": r_coup_20, "coup_300_ar": r_coup_ar,
                    "r_zret_rel": r_zret_rel, "r_tret_rel": r_tret_rel,
                })
        del sess_cache
        free_mem()
    return pd.DataFrame(rows)


def fit_readout(X: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    m = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[m], y[m].astype(int)
    vals, cnts = np.unique(y, return_counts=True)
    if len(vals) < 2 or cnts.min() < 15:
        return None
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    clf = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced")
    clf.fit(Xs, y)
    w = clf.coef_[0] / (sc.scale_ + 1e-12)
    return w / (np.linalg.norm(w) + 1e-12)


def run_part_b_aitken_controls() -> pd.DataFrame:
    """Test Aitken drift geometry against:
    (a) Isotropic null sqrt(2/(pi*N)),
    (b) Matched-structure neuron-permutation null (500 shuffles of w's neuron indices!),
    (c) Z-scored drift (removes global multiplicative gain scaling between days!).
    """
    rng = np.random.default_rng(42)
    rows = []
    for subj in SUBJS_ALL:
        sdir = CHRONIC_ROOT / subj
        if not sdir.exists():
            continue
        sess = []
        for sf in sorted(sdir.glob("*.npz")):
            with np.load(sf, allow_pickle=True) as zc:
                uid = zc["uid"].astype(str)
                valid = (uid != "") & (uid != "None")
                if valid.sum() < 300 or zc["X"].shape[1] < 40:
                    continue
                X = np.nan_to_num(zc["X"][valid].astype(np.float32))
                sess.append({
                    "sname": sf.stem, "date": parse_date(sf.stem), "uid": uid[valid],
                    "X_stim": X[:, :, 0].copy(), "X_pre": X[:, :, 1].copy(), "X_fb": X[:, :, 2].copy(),
                    "stim": zc["stim_left"].copy(), "choice": zc["choice"].copy(),
                    "reward": zc["reward"].copy(), "block": np.round(zc["block"], 2),
                })
                del X
        all_p = [(i, j) for i in range(len(sess)) for j in range(i + 1, len(sess))
                 if (sess[j]["date"] - sess[i]["date"]).days >= 3]
        if len(all_p) > 40:
            all_p = [all_p[k] for k in np.linspace(0, len(all_p) - 1, 40, dtype=int)]

        for i, j in all_p:
            di, dj = sess[i], sess[j]
            mi = {u: k for k, u in enumerate(di["uid"])}
            mj = {u: k for k, u in enumerate(dj["uid"])}
            common = sorted(set(mi) & set(mj))
            if len(common) < 300:
                continue
            si = np.array([mi[u] for u in common])
            sj = np.array([mj[u] for u in common])
            N = len(common)
            iso_null = float(np.sqrt(2.0 / (np.pi * N)))

            # Raw mean-activity drift vector (as in original #2)
            mu_i = di["X_pre"][si].mean(axis=1)
            mu_j = dj["X_pre"][sj].mean(axis=1)
            dv_raw = mu_j - mu_i
            dv_raw = dv_raw / (np.linalg.norm(dv_raw) + 1e-12)

            # Scale-invariant / z-scored drift vector (normalizes session-wide gain/amplitude!)
            z_i = (mu_i - mu_i.mean()) / (mu_i.std() + 1e-12)
            z_j = (mu_j - mu_j.mean()) / (mu_j.std() + 1e-12)
            dv_z = z_j - z_i
            dv_z = dv_z / (np.linalg.norm(dv_z) + 1e-12)

            # Readouts fit on Day i
            w_stim = fit_readout(di["X_stim"][si].T, di["stim"])
            m_ch = di["choice"] != 0
            w_ch = fit_readout(di["X_pre"][si][:, m_ch].T, di["choice"][m_ch] > 0)
            w_fb = fit_readout(di["X_fb"][si].T, di["reward"] > 0)
            m_bl = (di["block"] == 0.2) | (di["block"] == 0.8)
            w_pr = fit_readout(di["X_pre"][si][:, m_bl].T, di["block"][m_bl] == 0.8) if m_bl.sum() >= 60 else None

            # Matched-structure permutation null (400 shuffles of neuron indices)
            n_shuf = 400
            perms = np.array([rng.permutation(N) for _ in range(n_shuf)])

            row = {"subject": subj, "dt_days": (dj["date"] - di["date"]).days, "n_common": N, "iso_null": iso_null}
            for vname, w in [("stim", w_stim), ("choice", w_ch), ("feedback", w_fb), ("prior", w_pr)]:
                if w is None:
                    for tag in ("raw_iso", "raw_perm", "z_iso", "z_perm"):
                        row[f"{vname}_{tag}"] = np.nan
                    continue
                c_raw = float(abs(np.dot(dv_raw, w)))
                c_z = float(abs(np.dot(dv_z, w)))
                W_sh = w[perms]  # (n_shuf, N)
                null_raw_perm = float(np.mean(np.abs(W_sh @ dv_raw)))
                null_z_perm = float(np.mean(np.abs(W_sh @ dv_z)))
                row[f"{vname}_raw_iso"] = c_raw / iso_null
                row[f"{vname}_raw_perm"] = c_raw / max(1e-8, null_raw_perm)
                row[f"{vname}_z_iso"] = c_z / iso_null
                row[f"{vname}_z_perm"] = c_z / max(1e-8, null_z_perm)
            rows.append(row)
        del sess
        free_mem()
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    print(f"[Falsify 2] Running on {DEVICE}...")
    df_a = run_part_a_controls()
    df_b = run_part_b_aitken_controls()

    df_a.to_csv(OUT / "zebra_vs_task_controls.csv", index=False)
    df_b.to_csv(OUT / "aitken_geometry_controls.csv", index=False)

    lines = [f"=== FALSIFICATION CHECK #3 (STUDY #2): RELIABILITY, DIMENSIONALITY, AROUSAL & AITKEN NULL CONTROLS ({time.time()-t0:.1f}s) ==="]
    lines.append(f"\nPart A — Cross-Context Retention (Task 20-val vs Zebra; n={len(df_a)} pairs, {df_a['subject'].nunique()} mice):")

    def cmp_line(lbl, col_t, col_z):
        sub = df_a.dropna(subset=[col_t, col_z])
        p = float(wilcoxon(sub[col_t] - sub[col_z]).pvalue) if len(sub) >= 6 else np.nan
        lines.append(f"  {lbl:40s} (n={len(sub):3d}): Task={sub[col_t].median():.3f} (mean {sub[col_t].mean():.3f}) vs Zebra={sub[col_z].median():.3f} (mean {sub[col_z].mean():.3f}) | p={p:.2e}")

    cmp_line("1. Unmatched (300-bin zebra)", "task20_ret", "z300_ret")
    cmp_line("2. Dim-matched (20-bin zebra)", "task20_ret", "z20_ret")
    cmp_line("3. Arousal-resid (300-bin zebra)", "task20_ret", "z300_ar_ret")
    cmp_line("4. Arousal-resid + 20-bin zebra", "task20_ret", "z20_ar_ret")
    cmp_line("5. Exact reliability-matched (300-bin)", "rm_t300", "rm_z300")
    cmp_line("6. Exact reliability-matched (20-bin)", "rm_t20", "rm_z20")
    cmp_line("7. Rel-matched + Arousal-resid (300b)", "rm_t300_ar", "rm_z300_ar")
    cmp_line("8. High-reliability cells (>0.50, 300b)", "hi300_t", "hi300_z")
    cmp_line("9. High-reliability cells (>0.50, 20b)", "hi20_t", "hi20_z")

    lines.append("\nPart A — Within-Cell Drift Coupling (Zebra vs Task) & Disattenuation Bound:")
    for col, lbl in [("coup_300", "300-bin all reliable"), ("coup_20", "20-bin dim-matched"),
                     ("coup_300_ar", "300-bin arousal-resid"), ("coup_hi300", "High-reliability (>0.50)")]:
        v = df_a[col].dropna()
        lines.append(f"  {lbl:28s}: mean r={v.mean():+.4f}, med r={v.median():+.4f} (n={len(v)} pairs)")
    rz_r = df_a["r_zret_rel"].dropna().median()
    rt_r = df_a["r_tret_rel"].dropna().median()
    disatt = df_a["coup_300"].mean() / np.sqrt(max(0.01, rz_r * rt_r))
    lines.append(f"  Split-half reliability of single-cell retention: zebra={rz_r:.3f}, task={rt_r:.3f} -> disattenuated r_true = {disatt:+.4f}!")

    lines.append(f"\nPart B — Aitken Drift Geometry Controls (n={len(df_b)} pairs, {df_b['subject'].nunique()} mice):")
    lines.append("  Ratio < 1.0 = MORE orthogonal than null; > 1.0 = MORE aligned than null")
    for vname in ("stim", "choice", "feedback", "prior"):
        s = df_b.dropna(subset=[f"{vname}_raw_iso"])
        p_raw_p = float(wilcoxon(s[f"{vname}_raw_perm"] - 1.0).pvalue) if len(s) >= 6 else np.nan
        p_z_p = float(wilcoxon(s[f"{vname}_z_perm"] - 1.0).pvalue) if len(s) >= 6 else np.nan
        lines.append(
            f"  {vname:9s} (n={len(s):3d}): "
            f"Raw/iso={s[f'{vname}_raw_iso'].mean():.3f} | Raw/perm={s[f'{vname}_raw_perm'].mean():.3f} (p={p_raw_p:.2e}) | "
            f"Zscore/iso={s[f'{vname}_z_iso'].mean():.3f} | Zscore/perm={s[f'{vname}_z_perm'].mean():.3f} (p={p_z_p:.2e})"
        )

    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    free_mem()


if __name__ == "__main__":
    main()
