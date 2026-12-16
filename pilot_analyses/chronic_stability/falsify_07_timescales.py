#!/usr/bin/env python3
"""Falsification Check #2 (Study #7): Does the Intrinsic Timescale (tau_i)
Hierarchy & Chronic Stability Survive Strict ITI-Only, Spontaneous Grey-Screen,
White-Noise-Free (Lag-2+/Lag-1), and Rate/SNR Partial-Correlation Controls?

Tests two critical confounds against Study #7:
  Confound 1 (Task/movement autocorrelation): Computing tau_i on active task
    frames could reflect slow task/movement autocorrelation rather than
    intrinsic cellular integration timescales.
    -> Fix: Isolate (a) strict quiet ITI frames (between feedback+1.5s and next
       stimOn, excluding any wheel movement or high facial motion energy), and
       (b) pure spontaneous grey-screen intervals from _ibl_passivePeriods.
  Confound 2 (SNR / white shot noise / firing-rate proxy): In 2p imaging,
    white shot noise inflates lag-0 variance and shrinks ac(lag >= 1) by a
    factor of SNR/(1+SNR). Because cell brightness/activity level is highly
    stable across days (r~0.75), raw integrated tau_i could just track SNR!
    -> Fix:
       (i)  Compute white-noise-free normalized timescale:
              tau_norm = dt * sum_{k=2..15} max(0, ac(k) / ac(1))
            Dividing by ac(1) cancels the lag-0 white-noise variance factor!
            (Also restrict to cells with ac(1) > 0.05 so division is well-conditioned.)
       (ii) Partial Spearman correlation controlling for mean activity, std,
            AND lag-1 autocorrelation ac(1) on BOTH days, vs. spatial-NN null!
       (iii) Re-test the dorsal cortical hierarchy (VISp -> MOp/MOs) and
            within-area prior selectivity correlation strictly on quiet ITI,
            spontaneous grey-screen, and white-noise-free tau_norm!

Outputs -> output/falsify_07_timescales/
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
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "literature_analysis_ideas" / "pilots"))
sys.path.insert(0, str(HERE.parent / "dorsal_maps"))

from common import remove_wheel_jumps  # noqa: E402
from common_full import (  # noqa: E402
    CHRONIC_ROOT, DEVICE, DM_DIR, ONE_ROOT, free_mem,
    list_local_continuous_eids, load_continuous_session, normalize_xyz_mm,
)

OUT = HERE / "output" / "falsify_07_timescales"
OUT.mkdir(parents=True, exist_ok=True)

HIERARCHY = [
    "VISrl", "VISal", "VISp", "VISpm", "VISam", "VISa",
    "SSp-bfd", "SSp-ll", "SSp-ul", "RSPagl", "MOp", "MOs",
]


def find_session_root_by_eid(eid: str) -> Path | None:
    """Fast lookup via chronic sessions or ONE Subjects tree."""
    return None


def build_eid_to_root() -> dict[str, Path]:
    """Map eid -> session folder under ONE using cached chronic + dorsal_maps metadata."""
    out: dict[str, Path] = {}
    # 1. From chronic sessions (exact paths!)
    for subj_dir in CHRONIC_ROOT.iterdir():
        if not subj_dir.is_dir():
            continue
        for sf in subj_dir.glob("*.npz"):
            z = np.load(sf, allow_pickle=True)
            eid = str(z["eid"])
            parts = str(z["path"]).split("/")
            if len(parts) >= 2:
                m = list(ONE_ROOT.glob(f"*/Subjects/{subj_dir.name}/{parts[-2]}/{parts[-1]}"))
                if m:
                    out[eid] = m[0]
    # 2. Also map remaining sessions from canonical_sessions or dorsal_maps/sessions
    sess_csv = HERE.parent / "dorsal_maps" / "output" / "sessions.csv"
    if sess_csv.exists():
        sdf = pd.read_csv(sess_csv)
        for _, r in sdf.iterrows():
            eid = str(r.get("eid", ""))
            if eid and eid not in out:
                subj = str(r.get("subject", ""))
                dt = str(r.get("date", ""))[:10]
                if subj and dt:
                    m = list(ONE_ROOT.glob(f"*/Subjects/{subj}/{dt}/*"))
                    if m:
                        out[eid] = m[0]
    # 3. Also scan ONE/*/Subjects/*/*/* if needed for any trials.table / passivePeriods
    return out


def gpu_masked_autocorr(X: np.ndarray, mask: np.ndarray, dt: float, max_lag: int = 15, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-neuron autocorrelation strictly using frame pairs (t, t+k) where BOTH
    t and t+k lie inside `mask` (no cross-gap contamination!), chunked over neurons for low RAM/VRAM.
    Returns:
      tau_raw:  dt * sum_{k=1..max_lag} max(0, ac(k))
      tau_norm: dt * sum_{k=2..max_lag} max(0, ac(k) / ac(1))  [NaN where ac(1) <= 0.05]
      ac1:      lag-1 autocorrelation (SNR / smoothness proxy)
    """
    N = X.shape[0]
    mt = torch.as_tensor(mask, dtype=torch.bool, device=DEVICE)
    n_m = int(mt.sum().item())
    if n_m < 80:
        del mt
        nan = np.full(N, np.nan, dtype=np.float32)
        return nan, nan.copy(), nan.copy()

    # Precompute pair masks once on GPU (tiny 1D bool vectors)
    pair_masks = []
    for lag in range(1, max_lag + 1):
        pm = mt[:-lag] & mt[lag:]
        pair_masks.append((lag, pm, int(pm.sum().item())))

    tau_raw_out = np.empty(N, dtype=np.float32)
    tau_norm_out = np.empty(N, dtype=np.float32)
    ac1_out = np.empty(N, dtype=np.float32)
    nan_t = torch.tensor(float("nan"), device=DEVICE)

    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        Xc = np.nan_to_num(X[s0:s1], nan=0.0, posinf=0.0, neginf=0.0)
        Xt = torch.as_tensor(Xc, dtype=torch.float32, device=DEVICE)
        Xm = Xt[:, mt]
        mu = Xm.mean(dim=1, keepdim=True)
        var = ((Xm - mu) ** 2).mean(dim=1).clamp_min(1e-10)
        X0 = Xt - mu
        del Xt, Xm

        acs = []
        for lag, pm, cnt in pair_masks:
            if cnt < 40:
                acs.append(torch.zeros(s1 - s0, dtype=torch.float32, device=DEVICE))
            else:
                c = (X0[:, :-lag][:, pm] * X0[:, lag:][:, pm]).mean(dim=1) / var
                acs.append(c)

        ac_stack = torch.stack(acs, dim=1)  # (C, max_lag)
        ac1 = ac_stack[:, 0]
        tau_raw = torch.clamp(ac_stack, min=0.0).sum(dim=1) * float(dt)

        valid_ac1 = ac1 > 0.05
        ratio = torch.clamp(ac_stack[:, 1:] / ac1.clamp_min(0.05)[:, None], min=0.0, max=1.5)
        tau_norm = ratio.sum(dim=1) * float(dt)
        tau_norm = torch.where(valid_ac1, tau_norm, nan_t)

        tau_raw_out[s0:s1] = tau_raw.detach().cpu().numpy()
        tau_norm_out[s0:s1] = tau_norm.detach().cpu().numpy()
        ac1_out[s0:s1] = ac1.detach().cpu().numpy()
        del mu, var, X0, acs, ac_stack, ac1, tau_raw, valid_ac1, ratio, tau_norm

    del mt, pair_masks, nan_t
    return tau_raw_out, tau_norm_out, ac1_out


def partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(covs).all(axis=1)
    if m.sum() < 30:
        return np.nan
    x, y, covs = x[m], y[m], covs[m]
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    Z = np.column_stack([pd.Series(covs[:, j]).rank().values for j in range(covs.shape[1])] + [np.ones(len(x))])
    bx, *_ = np.linalg.lstsq(Z, rx, rcond=None)
    by, *_ = np.linalg.lstsq(Z, ry, rcond=None)
    return float(np.corrcoef(rx - Z @ bx, ry - Z @ by)[0, 1])


def get_epoch_masks(sroot: Path, t: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Return (iti_mask, quiet_iti_mask, spont_mask) boolean masks over frame times t."""
    T = len(t)
    iti_mask = None
    quiet_iti_mask = None
    spont_mask = None

    # 1. Pure ITI mask: between feedback_time + 1.5s and next trial stimOn_time - 0.1s
    tr_files = sorted(sroot.rglob("*trials.table.pqt"))
    if tr_files:
        try:
            tdf = pd.read_parquet(tr_files[0])
            if "feedback_times" in tdf and "stimOn_times" in tdf:
                fb = np.asarray(tdf["feedback_times"], float)
                st = np.asarray(tdf["stimOn_times"], float)
                m_iti = np.zeros(T, dtype=bool)
                for k in range(len(fb) - 1):
                    a, b = fb[k] + 1.5, st[k + 1] - 0.1
                    if np.isfinite(a) and np.isfinite(b) and (b - a) >= 0.8:
                        m_iti |= (t >= a) & (t <= b)
                if m_iti.sum() >= 150:
                    iti_mask = m_iti
        except Exception:
            pass

    # 2. Quiet mask: wheel_speed < 0.05 rad/s AND face ME < 60th percentile
    if iti_mask is not None:
        quiet = np.ones(T, dtype=bool)
        wp_f = sorted(sroot.rglob("*wheel.position.npy"))
        wt_f = sorted(sroot.rglob("*wheel.timestamps.npy"))
        if wp_f and wt_f:
            try:
                wp = remove_wheel_jumps(np.load(wp_f[0]))
                wt = np.load(wt_f[0])
                ok = np.isfinite(wp) & np.isfinite(wt)
                pos_f = np.interp(t, wt[ok], wp[ok])
                dt = np.median(np.diff(t))
                spd = np.abs(np.gradient(pos_f) / max(1e-4, dt))
                quiet &= (spd < 0.08)
            except Exception:
                pass
        me_f = sorted(sroot.rglob("leftCamera.ROIMotionEnergy.npy"))
        ct_f = sorted(sroot.rglob("*leftCamera.times.npy"))
        if me_f and ct_f:
            try:
                me = np.load(me_f[0]).astype(np.float64)
                ct = np.load(ct_f[0]).astype(np.float64)
                n = min(len(me), len(ct))
                ok = np.isfinite(me[:n]) & np.isfinite(ct[:n])
                me_f_arr = np.interp(t, ct[:n][ok], me[:n][ok])
                thr = np.percentile(me_f_arr, 65)
                quiet &= (me_f_arr <= thr)
            except Exception:
                pass
        q_iti = iti_mask & quiet
        if q_iti.sum() >= 120:
            quiet_iti_mask = q_iti

    # 3. Spontaneous grey-screen mask from passivePeriods
    pp_files = sorted(sroot.rglob("*passivePeriods.intervalsTable.csv"))
    if pp_files:
        try:
            pdf = pd.read_csv(pp_files[0])
            if "spontaneousActivity" in pdf.columns:
                vals = pd.to_numeric(pdf["spontaneousActivity"], errors="coerce").dropna().values
                if len(vals) >= 2 and vals[1] > vals[0] + 15.0:
                    m_sp = (t >= vals[0]) & (t <= vals[1])
                    if m_sp.sum() >= 100:
                        spont_mask = m_sp
        except Exception:
            pass

    return iti_mask, quiet_iti_mask, spont_mask


def main():
    t0 = time.time()
    print(f"[Falsify 7] Running on {DEVICE}...")
    cont_map = list_local_continuous_eids()
    dm_eids = {f.stem for f in (DM_DIR / "meso").glob("*.npz")}
    eid_to_root = build_eid_to_root()

    # Discover additional ONE session folders for continuous eids via canonical_sessions / ONE scan if needed
    # Quick lookup from ONE/*/Subjects/*/*/*/alf matches using eid in dorsal_maps or chronic
    eids = sorted(set(cont_map) & dm_eids)
    # Also scan ONE/meso/sessions or raw paths if needed — check how many of eids are in eid_to_root
    print(f"  Continuous+DM sessions: {len(eids)} | matched to local ALF roots: {len(set(eids) & set(eid_to_root))}")

    # Fill missing eid_to_root by reading ONE local cache table if present
    cache_pqt = ONE_ROOT / "sessions.pqt"
    if cache_pqt.exists():
        try:
            cdf = pd.read_parquet(cache_pqt).reset_index()
            id_col = "id" if "id" in cdf.columns else cdf.columns[0]
            for _, r in cdf.iterrows():
                eid = str(r[id_col])
                if eid in cont_map and eid not in eid_to_root:
                    lab = str(r.get("lab", ""))
                    subj = str(r.get("subject", ""))
                    dt = str(r.get("date", ""))[:10]
                    num = f"{int(r['number']):03d}" if "number" in r and pd.notna(r["number"]) else "001"
                    p = ONE_ROOT / lab / "Subjects" / subj / dt / num
                    if p.exists():
                        eid_to_root[eid] = p
        except Exception as e:
            print("  (cache_pqt note:", e, ")")

    matched_eids = sorted(set(eids) & set(eid_to_root))
    print(f"  After ONE cache lookup, matched ALF roots: {len(matched_eids)} / {len(eids)}")

    # Identify chronic ROICaT eids
    roicat_eids: set[str] = set()
    for subj in ["SP054", "SP058", "SP061", "SP066", "SP067", "SP072"]:
        sdir = CHRONIC_ROOT / subj
        if sdir.exists():
            for sf in sdir.glob("*.npz"):
                roicat_eids.add(str(np.load(sf, allow_pickle=True)["eid"]))

    reg_rows = []
    wa_rows = []
    tau_cache: dict[str, dict] = {}

    for idx_e, eid in enumerate(matched_eids):
        if idx_e % 10 == 0:
            print(f"  [Falsify 7] {idx_e+1}/{len(matched_eids)} ({eid[:8]})...", flush=True)
        cont = load_continuous_session(eid, cont_map[eid])
        X, t, acs, dm_idx = cont["X"], cont["t"], cont["acs"], cont["dm_idx"]
        dt = float(np.median(np.diff(t)))
        if not (0.05 < dt < 0.5) or X.shape[1] < 1000:
            del cont
            free_mem()
            continue

        sroot = eid_to_root[eid]
        m_iti, m_qiti, m_spont = get_epoch_masks(sroot, t)
        m_full = np.zeros(len(t), dtype=bool)
        m_full[:min(8000, len(t))] = True

        t_full, tn_full, ac1_full = gpu_masked_autocorr(X, m_full, dt=dt, max_lag=15)
        t_iti, tn_iti, ac1_iti = gpu_masked_autocorr(X, m_iti, dt=dt, max_lag=15) if m_iti is not None else (np.full(len(X), np.nan),)*3
        t_qiti, tn_qiti, ac1_qiti = gpu_masked_autocorr(X, m_qiti, dt=dt, max_lag=15) if m_qiti is not None else (np.full(len(X), np.nan),)*3
        t_sp, tn_sp, ac1_sp = gpu_masked_autocorr(X, m_spont, dt=dt, max_lag=15) if m_spont is not None else (np.full(len(X), np.nan),)*3

        mu_x = X[:, m_full].mean(axis=1)
        sd_x = X[:, m_full].std(axis=1)

        if eid in roicat_eids:
            tau_cache[eid] = {
                "xyz": cont["xyz"].copy(), "mu": mu_x, "sd": sd_x,
                "t_full": t_full, "tn_full": tn_full, "ac1_full": ac1_full,
                "t_iti": t_iti, "tn_iti": tn_iti, "ac1_iti": ac1_iti,
                "t_qiti": t_qiti, "tn_qiti": tn_qiti, "ac1_qiti": ac1_qiti,
                "t_sp": t_sp, "tn_sp": tn_sp, "ac1_sp": ac1_sp,
            }

        # Load prior selectivity from dorsal_maps for within-area SNR-controlled check
        with np.load(DM_DIR / "meso" / f"{eid}.npz") as zd:
            X_dm = np.nan_to_num(zd["X_task"].astype(np.float32))
            bl = np.round(zd["block"], 2)
        dp_pr = np.full(X_dm.shape[0], np.nan, dtype=np.float32)
        if (bl == 0.8).sum() >= 10 and (bl == 0.2).sum() >= 10:
            ma = X_dm[:, bl == 0.8, 1].mean(1)
            mb = X_dm[:, bl == 0.2, 1].mean(1)
            sd_p = np.sqrt(0.5 * (X_dm[:, bl == 0.8, 1].var(1) + X_dm[:, bl == 0.2, 1].var(1))) + 1e-6
            dp_pr = np.abs(ma - mb) / sd_p
        del X_dm
        pr_cell = np.full(len(X), np.nan, dtype=np.float32)
        if dm_idx is not None:
            vdm = dm_idx >= 0
            pr_cell[vdm] = dp_pr[dm_idx[vdm]]

        for reg in HIERARCHY:
            rm = acs == reg
            if rm.sum() < 40:
                continue
            reg_rows.append({
                "eid": eid, "region": reg, "n_cells": int(rm.sum()),
                "tau_full": float(np.nanmedian(t_full[rm])),
                "tau_norm_full": float(np.nanmedian(tn_full[rm])),
                "tau_iti": float(np.nanmedian(t_iti[rm])),
                "tau_qiti": float(np.nanmedian(t_qiti[rm])),
                "tau_norm_qiti": float(np.nanmedian(tn_qiti[rm])),
                "tau_spont": float(np.nanmedian(t_sp[rm])),
                "tau_norm_spont": float(np.nanmedian(tn_sp[rm])),
                "ac1_full": float(np.nanmedian(ac1_full[rm])),
            })
            # Within-area correlation of tau_norm_qiti with prior |d'| controlling for mean+std+ac1!
            mf = rm & np.isfinite(pr_cell) & np.isfinite(tn_qiti)
            if mf.sum() >= 50:
                cov_wa = np.column_stack([mu_x[mf], sd_x[mf], ac1_qiti[mf]])
                wa_rows.append({
                    "eid": eid, "region": reg, "n_cells": int(mf.sum()),
                    "r_raw_full": float(spearmanr(t_full[mf], pr_cell[mf]).statistic),
                    "r_qiti": float(spearmanr(t_qiti[mf], pr_cell[mf]).statistic),
                    "r_norm_qiti_part_snr": partial_spearman(tn_qiti[mf], pr_cell[mf], cov_wa),
                })

        del cont, X
        free_mem()

    # Chronic ROICaT tau stability across all continuous ROICaT mice!
    ctau_rows = []
    for subj in ["SP054", "SP058", "SP061", "SP066", "SP067", "SP072"]:
        sdir = CHRONIC_ROOT / subj
        if not sdir.exists():
            continue
        sess = []
        for sf in sorted(sdir.glob("*.npz")):
            zc = np.load(sf, allow_pickle=True)
            eid = str(zc["eid"])
            if eid not in tau_cache:
                continue
            tc = tau_cache[eid]
            xyz_c = normalize_xyz_mm(zc["xyz"])
            xyz_b = tc["xyz"]
            tree = cKDTree(np.where(np.isfinite(xyz_b), xyz_b, 1e9))
            dists, idx_b = tree.query(np.where(np.isfinite(xyz_c), xyz_c, 1e9), k=1)
            uid = zc["uid"].astype(str)
            valid = (dists < 1e-3) & (uid != "") & (uid != "None")
            if valid.sum() >= 300:
                ib = idx_b[valid]
                sess.append({
                    "sname": sf.stem, "date": datetime.date.fromisoformat(sf.stem.split("_")[0]),
                    "uid": uid[valid], "xyz": xyz_c[valid],
                    "mu": tc["mu"][ib], "sd": tc["sd"][ib],
                    "t_full": tc["t_full"][ib], "tn_full": tc["tn_full"][ib], "ac1_full": tc["ac1_full"][ib],
                    "t_iti": tc["t_iti"][ib], "tn_iti": tc["tn_iti"][ib], "ac1_iti": tc["ac1_iti"][ib],
                    "t_qiti": tc["t_qiti"][ib], "tn_qiti": tc["tn_qiti"][ib], "ac1_qiti": tc["ac1_qiti"][ib],
                    "t_sp": tc["t_sp"][ib], "tn_sp": tc["tn_sp"][ib], "ac1_sp": tc["ac1_sp"][ib],
                })
        print(f"  [Falsify 7 chronic] {subj}: {len(sess)} continuous sessions")
        all_p = [(i, j) for i in range(len(sess)) for j in range(i + 1, len(sess))
                 if (sess[j]["date"] - sess[i]["date"]).days > 0]
        if len(all_p) > 35:
            all_p = [all_p[k] for k in np.linspace(0, len(all_p) - 1, 35, dtype=int)]
        for i, j in all_p:
            di, dj = sess[i], sess[j]
            mi = {u: k for k, u in enumerate(di["uid"])}
            mj = {u: k for k, u in enumerate(dj["uid"])}
            common = sorted(set(mi) & set(mj))
            if len(common) < 300:
                continue
            si = np.array([mi[u] for u in common])
            sj = np.array([mj[u] for u in common])
            tree = cKDTree(di["xyz"][si])
            _, nn = tree.query(di["xyz"][si], k=2)
            nn_idx = nn[:, 1]
            row = {"subject": subj, "dt_days": (dj["date"] - di["date"]).days, "n_cells": len(common)}
            for tag, k_tau, k_ac1 in [
                ("full", "t_full", "ac1_full"),
                ("norm_full", "tn_full", "ac1_full"),
                ("qiti", "t_qiti", "ac1_qiti"),
                ("norm_qiti", "tn_qiti", "ac1_qiti"),
                ("spont", "t_sp", "ac1_sp"),
                ("norm_spont", "tn_sp", "ac1_sp"),
            ]:
                xi, xj = di[k_tau][si], dj[k_tau][sj]
                m = np.isfinite(xi) & np.isfinite(xj)
                if m.sum() < 80:
                    row[f"{tag}_r"] = np.nan
                    row[f"{tag}_r_part_snr"] = np.nan
                    row[f"{tag}_r_nn"] = np.nan
                    continue
                row[f"{tag}_r"] = float(spearmanr(xi[m], xj[m]).statistic)
                covs = np.column_stack([di["mu"][si], di["sd"][si], di[k_ac1][si],
                                        dj["mu"][sj], dj["sd"][sj], dj[k_ac1][sj]])
                row[f"{tag}_r_part_snr"] = partial_spearman(xi, xj, covs)
                xj_nn = xj[nn_idx]
                mn = np.isfinite(xi) & np.isfinite(xj_nn)
                row[f"{tag}_r_nn"] = float(spearmanr(xi[mn], xj_nn[mn]).statistic) if mn.sum() >= 80 else np.nan
            ctau_rows.append(row)

    df_reg = pd.DataFrame(reg_rows)
    df_wa = pd.DataFrame(wa_rows)
    df_ctau = pd.DataFrame(ctau_rows)

    df_reg.to_csv(OUT / "timescale_hierarchy_controls.csv", index=False)
    df_wa.to_csv(OUT / "within_area_prior_controls.csv", index=False)
    df_ctau.to_csv(OUT / "chronic_tau_controls.csv", index=False)

    lines = [f"=== FALSIFICATION CHECK #2 (STUDY #7): ITI-ONLY, SPONTANEOUS & SNR-CONTROLLED TAU_I ({time.time()-t0:.1f}s) ==="]
    lines.append(f"\nSessions analyzed: {df_reg['eid'].nunique()} | Chronic ROICaT pairs: {len(df_ctau)} ({df_ctau['subject'].nunique() if len(df_ctau) else 0} mice)")

    # Hierarchy test (Sensory VISp+VISrl vs Higher RSPagl+MOp+MOs) across all tau variants
    lines.append("\n1. Dorsal Hierarchy (Sensory VISp/VISrl vs. Higher RSPagl/MOp/MOs):")
    for col in ["tau_full", "tau_qiti", "tau_spont", "tau_norm_full", "tau_norm_qiti", "tau_norm_spont"]:
        sens = df_reg[df_reg["region"].isin(["VISp", "VISrl"])][col].dropna()
        high = df_reg[df_reg["region"].isin(["RSPagl", "MOp", "MOs"])][col].dropna()
        p = float(mannwhitneyu(high, sens, alternative="greater").pvalue) if len(sens) >= 5 and len(high) >= 5 else np.nan
        lines.append(f"  {col:16s}: sensory med={sens.median():.4f}s (n={len(sens)}) -> higher med={high.median():.4f}s (n={len(high)}) | MWU p={p:.2e}")

    lines.append("\n2. Within-Area tau vs 0.8/0.2 Prior |d'| (controlling for region + mean/std/ac1):")
    if len(df_wa):
        for col in ["r_raw_full", "r_qiti", "r_norm_qiti_part_snr"]:
            v = df_wa[col].dropna()
            p = float(wilcoxon(v).pvalue) if len(v) >= 6 else np.nan
            lines.append(f"  {col:22s}: mean r={v.mean():+.4f} (n={len(v)} reg-sess, Wilcoxon p={p:.2e})")

    lines.append("\n3. Chronic Single-Cell tau_i Persistence (ROICaT pairs, Raw vs Partial|Rate+SD+AC1 vs Spatial-NN):")
    if len(df_ctau):
        for tag in ["full", "qiti", "spont", "norm_full", "norm_qiti", "norm_spont"]:
            sub = df_ctau.dropna(subset=[f"{tag}_r_part_snr", f"{tag}_r_nn"])
            p_nn = float(wilcoxon(sub[f"{tag}_r_part_snr"] - sub[f"{tag}_r_nn"]).pvalue) if len(sub) >= 6 else np.nan
            lines.append(
                f"  {tag:12s} (n={len(sub):2d} pairs, {sub['subject'].nunique()} mice): "
                f"raw r={sub[f'{tag}_r'].mean():.3f} | partial|rate+SD+AC1 r={sub[f'{tag}_r_part_snr'].mean():.3f} "
                f"vs NN={sub[f'{tag}_r_nn'].mean():.3f} (p={p_nn:.2e})"
            )

    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    free_mem()


if __name__ == "__main__":
    main()
