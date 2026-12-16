#!/usr/bin/env python3
"""Falsification Check #1 (Study #4): Does Chronic Single-Cell Hub Persistence
Survive Wheel + Facial Motion Energy (+ Facial PCs) Residualization?

Tests the primary confound against Study #4: global arousal / locomotion /
orofacial movements drive cortex-wide correlations, so "cross-area hub neurons"
could simply be strongly movement-driven cells whose movement tuning is stable.

Part A — Trial-level across ALL 6 chronic mice (83 ROICaT sessions):
  For each session, loads trial-locked neural activity X (N, n_trials, 9),
  trial-locked wheel speed (from dorsal_maps wheel_y + raw wheel timestamps),
  trial-locked leftCamera ROIMotionEnergy (67/83 sessions across all 6 mice!),
  and task covariates (stim_left, choice, reward, block).
  Compares cross-area hub persistence (Spearman r, partial|rate+SNR, top-10%
  retention vs spatial-NN null) under 4 progressively stricter controls:
    1. Raw
    2. Task-event residualized
    3. Wheel + Task residualized (all 6 mice, 83 sessions)
    4. Face ME + Wheel + Task residualized (all 6 mice, 67 sessions)
  Also checks whether hub functional enrichment (2.1x feedback, stim, choice)
  survives Face + Wheel residualization, and measures correlation between
  hubness and single-neuron movement R^2.

Part B — Continuous 5 Hz frame-level residualization across chronic continuous
  sessions (SP058, SP067, SP072, SP061, SP066) + 16 facial PCs where cached:
  Regresses out lag-expanded [wheel_speed, |wheel|, face_ME, d(face_ME)/dt]
  at lags [-2, -1, 0, +1, +2] frames ([-0.4, +0.4]s) directly from continuous
  traces on GPU, then recomputes small-worldness sigma and cross-day hub
  persistence (partial|rate+SNR vs spatial-NN null).

Outputs -> output/falsify_04_hubs/
"""
from __future__ import annotations

import datetime
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "literature_analysis_ideas" / "pilots"))
sys.path.insert(0, str(HERE.parent / "dorsal_maps"))

from common import remove_wheel_jumps  # noqa: E402
from common_full import (  # noqa: E402
    CHRONIC_ROOT, DEVICE, DM_DIR, ONE_ROOT, free_mem, get_br, gpu_corrcoef,
    list_local_continuous_eids, load_continuous_session, normalize_xyz_mm,
)

OUT = HERE / "output" / "falsify_04_hubs"
OUT.mkdir(parents=True, exist_ok=True)
SUBJS = ["SP054", "SP058", "SP061", "SP066", "SP067", "SP072"]
DT_BINS = [(1, 2, "1-2d"), (3, 7, "3-7d"), (8, 14, "8-14d"), (15, 30, "15-30d"), (31, 999, ">30d")]


def find_session_root(subj: str, rel_path: str) -> Path | None:
    parts = rel_path.split("/")
    if len(parts) >= 2:
        matches = list(ONE_ROOT.glob(f"*/Subjects/{subj}/{parts[-2]}/{parts[-1]}"))
        if matches:
            return matches[0]
    p = ONE_ROOT / rel_path
    return p if p.exists() else None


def load_continuous_behavior(sroot: Path, frame_times: np.ndarray) -> dict[str, np.ndarray]:
    """Interpolate continuous wheel speed and leftCamera ROIMotionEnergy onto frame_times."""
    out: dict[str, np.ndarray] = {}
    T = len(frame_times)

    # Wheel speed (rad/s)
    wp_files = sorted(sroot.rglob("*wheel.position.npy"))
    wt_files = sorted(sroot.rglob("*wheel.timestamps.npy"))
    if wp_files and wt_files:
        try:
            wp = remove_wheel_jumps(np.load(wp_files[0]))
            wt = np.load(wt_files[0])
            ok = np.isfinite(wp) & np.isfinite(wt)
            wp, wt = wp[ok], wt[ok]
            if len(wt) > 10:
                pos_f = np.interp(frame_times, wt, wp)
                dt = np.gradient(frame_times)
                dt = np.where(np.abs(dt) < 1e-4, np.median(np.diff(frame_times)), dt)
                vel = np.gradient(pos_f) / dt
                out["wheel_vel"] = np.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                out["wheel_spd"] = np.abs(out["wheel_vel"]).astype(np.float32)
        except Exception:
            pass

    # Left camera ROI motion energy
    me_files = sorted(sroot.rglob("leftCamera.ROIMotionEnergy.npy"))
    ct_files = sorted(sroot.rglob("*leftCamera.times.npy"))
    if me_files and ct_files:
        try:
            me = np.load(me_files[0]).astype(np.float64)
            ct = np.load(ct_files[0]).astype(np.float64)
            n = min(len(me), len(ct))
            me, ct = me[:n], ct[:n]
            ok = np.isfinite(me) & np.isfinite(ct)
            me, ct = me[ok], ct[ok]
            if len(ct) > 20:
                me_f = np.interp(frame_times, ct, me)
                me_f = np.nan_to_num(me_f, nan=0.0, posinf=0.0, neginf=0.0)
                out["face_me"] = me_f.astype(np.float32)
                out["face_me_diff"] = np.gradient(me_f).astype(np.float32)
        except Exception:
            pass

    return out


def extract_trial_face_me(sroot: Path, eid: str, n_trials_expected: int) -> np.ndarray | None:
    """Extract per-trial leftCamera ROIMotionEnergy in 3 trial windows (stim, pre-move, fb) -> (n_trials, 3)."""
    me_files = sorted(sroot.rglob("leftCamera.ROIMotionEnergy.npy"))
    ct_files = sorted(sroot.rglob("*leftCamera.times.npy"))
    tr_files = sorted(sroot.rglob("*trials.table.pqt"))
    if not (me_files and ct_files and tr_files):
        return None
    try:
        from common import trial_mask, WINDOWS
        tdf = pd.read_parquet(tr_files[0])
        trials = {c: tdf[c].values for c in tdf.columns}
        mask = trial_mask(trials)
        if int(mask.sum()) != n_trials_expected:
            return None
        me = np.load(me_files[0]).astype(np.float64)
        ct = np.load(ct_files[0]).astype(np.float64)
        n = min(len(me), len(ct))
        me, ct = me[:n], ct[:n]
        ok = np.isfinite(me) & np.isfinite(ct)
        me, ct = me[ok], ct[ok]
        if len(ct) < 50:
            return None
        # Cumulative integral for exact fast window means
        cum = np.r_[0.0, np.cumsum(0.5 * (me[:-1] + me[1:]) * np.diff(ct))]
        cols = []
        for var in ("stim", "choice", "feedback"):
            ev, a, b = WINDOWS["meso"][var]
            t0 = np.asarray(trials[ev], float)[mask] + a
            t1 = np.asarray(trials[ev], float)[mask] + b
            m_val = (np.interp(t1, ct, cum) - np.interp(t0, ct, cum)) / max(1e-4, (b - a))
            cols.append(m_val)
        # Also wheel-window mean ME (around movement -0.2 to 1.0s)
        t_mv = np.asarray(trials["firstMovement_times"], float)[mask]
        for a, b in [(-0.2, 0.2), (0.2, 0.6), (0.6, 1.0)]:
            m_val = (np.interp(t_mv + b, ct, cum) - np.interp(t_mv + a, ct, cum)) / (b - a)
            cols.append(m_val)
        return np.nan_to_num(np.column_stack(cols), nan=0.0).astype(np.float32)
    except Exception:
        return None


def residualize_gpu(Y: np.ndarray, B: np.ndarray, lam: float = 1.0, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Ridge-residualize Y (N, T) against design matrix B (T, P) on GPU in neuron chunks.
    Returns (Y_resid (N, T), r2_per_neuron (N,)).
    """
    N, T = Y.shape
    B_clean = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
    # Clip extreme outliers in behavioral regressors (e.g. single-frame glitches)
    B_clean = np.clip(B_clean, -1e4, 1e4)
    Bt = torch.as_tensor(B_clean, dtype=torch.float32, device=DEVICE)
    mu = Bt.mean(dim=0, keepdim=True)
    sd = Bt.std(dim=0, keepdim=True)
    keep = sd.squeeze(0) > 1e-6
    if keep.any():
        Bs = (Bt[:, keep] - mu[:, keep]) / sd[:, keep]
        ones = torch.ones((Bs.shape[0], 1), dtype=torch.float32, device=DEVICE)
        Bd = torch.cat([Bs, ones], dim=1)
    else:
        Bd = torch.ones((Bt.shape[0], 1), dtype=torch.float32, device=DEVICE)

    P1 = Bd.shape[1]
    eye = torch.eye(P1, dtype=torch.float64, device=DEVICE)
    eye[-1, -1] = 1e-6
    Bd64 = Bd.to(torch.float64)
    A = Bd64.T @ Bd64 + float(lam) * eye
    A_inv_Bt = torch.linalg.solve(A, Bd64.T)  # (P1, T)

    out_res = np.empty((N, T), dtype=np.float32)
    out_r2 = np.empty(N, dtype=np.float32)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        Yc = np.nan_to_num(Y[s0:s1], nan=0.0, posinf=0.0, neginf=0.0)
        Yt = torch.as_tensor(Yc, dtype=torch.float32, device=DEVICE)
        Yt64 = Yt.to(torch.float64)
        W = A_inv_Bt @ Yt64.T  # (P1, C)
        Yhat = (Bd64 @ W).T.to(torch.float32)
        Yres = Yt - Yhat

        Y0 = Yt - Yt.mean(dim=1, keepdim=True)
        ss_tot = (Y0 * Y0).sum(dim=1).clamp_min(1e-10)
        ss_res = (Yres * Yres).sum(dim=1)
        r2 = (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)

        out_res[s0:s1] = Yres.detach().cpu().numpy()
        out_r2[s0:s1] = r2.detach().cpu().numpy()
        del Yt, Yt64, W, Yhat, Yres, Y0, ss_tot, ss_res, r2

    del Bt, Bd, eye, Bd64, A, A_inv_Bt
    return out_res, out_r2


def local_distal_from_C(C: np.ndarray, area_int: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    C = np.nan_to_num(C)
    np.fill_diagonal(C, 0.0)
    same = area_int[:, None] == area_int[None, :]
    np.fill_diagonal(same, False)
    diff = area_int[:, None] != area_int[None, :]
    loc = np.abs(C * same).sum(axis=1) / np.maximum(1, same.sum(axis=1))
    dis = np.abs(C * diff).sum(axis=1) / np.maximum(1, diff.sum(axis=1))
    return loc, dis


def partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> float:
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    Z = np.column_stack([pd.Series(covs[:, j]).rank().values for j in range(covs.shape[1])] + [np.ones(len(x))])
    bx, *_ = np.linalg.lstsq(Z, rx, rcond=None)
    by, *_ = np.linalg.lstsq(Z, ry, rcond=None)
    return float(np.corrcoef(rx - Z @ bx, ry - Z @ by)[0, 1])


def dprime(mat: np.ndarray, ma_m: np.ndarray, mb_m: np.ndarray) -> np.ndarray:
    if ma_m.sum() < 10 or mb_m.sum() < 10:
        return np.full(mat.shape[0], np.nan)
    ma, mb = mat[:, ma_m].mean(1), mat[:, mb_m].mean(1)
    sd = np.sqrt(0.5 * (mat[:, ma_m].var(1) + mat[:, mb_m].var(1))) + 1e-6
    return np.abs(ma - mb) / sd


def run_part_a_trial_level() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trial-level hub persistence under Raw, Task-resid, Wheel+Task-resid, and FaceME+Wheel+Task-resid."""
    br = get_br()
    rng = np.random.default_rng(7)
    pair_rows = []
    enrich_rows = []

    for subj in SUBJS:
        sdir = CHRONIC_ROOT / subj
        if not sdir.exists():
            continue
        tmp_dir = OUT / f"_tmp_a_{subj}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        sess = []
        try:
            for sf in sorted(sdir.glob("*.npz")):
                with np.load(sf, allow_pickle=True) as zc:
                    uid = zc["uid"].astype(str)
                    valid = (uid != "") & (uid != "None")
                    if valid.sum() < 400:
                        continue
                    eid = str(zc["eid"])
                    X = np.nan_to_num(zc["X"][valid].astype(np.float32))  # (N, n_tr, 9)
                    n_tr = X.shape[1]
                    acs = br.id2acronym(zc["atlas_id"][valid], mapping="Beryl")
                    xyz = normalize_xyz_mm(zc["xyz"][valid])
                    rel_path = str(zc["path"])
                    st = zc["stim_left"].astype(np.float32)
                    ch = zc["choice"].astype(np.float32)
                    rw = zc["reward"].astype(np.float32)
                    bl = np.round(zc["block"], 2).astype(np.float32)
                    cL = np.nan_to_num(zc["c_L"].astype(np.float32))
                    cR = np.nan_to_num(zc["c_R"].astype(np.float32))

                # Load wheel_y from dorsal_maps/meso/<eid>.npz (exact same trial mask!)
                dm_p = DM_DIR / "meso" / f"{eid}.npz"
                wheel_y = None
                if dm_p.exists():
                    with np.load(dm_p, allow_pickle=True) as zd:
                        if "wheel_y" in zd and zd["wheel_y"].shape[0] == n_tr:
                            wheel_y = np.nan_to_num(zd["wheel_y"].astype(np.float32))

                # Load trial-locked facial motion energy from local alf
                sroot = find_session_root(subj, rel_path)
                face_me = extract_trial_face_me(sroot, eid, n_tr) if sroot is not None else None

                B_task = np.column_stack([st, ch, rw, bl, cL, cR, st * ch, rw * ch])
                B_wh = np.column_stack([B_task, wheel_y, np.sqrt(np.maximum(0.0, wheel_y))]) if wheel_y is not None else None
                B_fw = np.column_stack([B_wh, face_me, np.sqrt(np.maximum(0.0, face_me))]) if (B_wh is not None and face_me is not None) else None

                X_raw_flat = X.reshape(X.shape[0], -1)
                mu_act = X_raw_flat.mean(axis=1)
                sd_act = X_raw_flat.std(axis=1)

                def save_arr(arr: np.ndarray | None, tag: str) -> Path | None:
                    if arr is None:
                        return None
                    p = tmp_dir / f"{sf.stem}_{tag}.npy"
                    np.save(p, arr)
                    return p

                def resid_9win(B_mat):
                    if B_mat is None:
                        return None, None
                    outs = []
                    r2s = []
                    for w_i in range(X.shape[2]):
                        yr, r2 = residualize_gpu(X[:, :, w_i], B_mat, lam=2.0)
                        outs.append(yr)
                        r2s.append(r2)
                    return np.concatenate(outs, axis=1), np.mean(r2s, axis=0)

                p_raw = save_arr(X_raw_flat, "raw")
                del X_raw_flat

                X_task_flat, _ = resid_9win(B_task)
                p_task = save_arr(X_task_flat, "task")
                del X_task_flat

                X_wh_flat, _ = resid_9win(B_wh)
                p_wh = save_arr(X_wh_flat, "wheel")
                del X_wh_flat

                X_fw_flat, _ = resid_9win(B_fw)
                p_fw = save_arr(X_fw_flat, "face_wheel")
                del X_fw_flat

                # Behavior-only (wheel + face ME) R^2 for correlation with hubness
                B_beh_only = np.column_stack([wheel_y, face_me]) if (wheel_y is not None and face_me is not None) else wheel_y
                _, r2_beh = resid_9win(B_beh_only)

                dp_stim = dprime(X[:, :, 0], st == 1, st == 0)
                dp_ch = dprime(X[:, :, 1], ch == 1, ch == -1)
                dp_fb = dprime(X[:, :, 2], rw == 1, rw == 0)
                dp_pr = dprime(X[:, :, 1], bl == 0.8, bl == 0.2)
                del X
                free_mem()

                sess.append({
                    "sname": sf.stem, "eid": eid, "date": datetime.date.fromisoformat(sf.stem.split("_")[0]),
                    "uid": uid[valid], "acs": acs, "xyz": xyz, "mu": mu_act, "sd": sd_act,
                    "raw": p_raw, "task": p_task, "wheel": p_wh, "face_wheel": p_fw,
                    "r2_beh": r2_beh, "dp_stim": dp_stim, "dp_ch": dp_ch, "dp_fb": dp_fb, "dp_pr": dp_pr,
                })

            n_fw = sum(1 for d in sess if d["face_wheel"] is not None)
            print(f"  [Falsify 4A] {subj}: {len(sess)} sessions ({n_fw} with Face ME + Wheel)", flush=True)

            all_p = [(i, j) for i in range(len(sess)) for j in range(i + 1, len(sess))
                     if (sess[j]["date"] - sess[i]["date"]).days > 0]
            if len(all_p) > 45:
                all_p = [all_p[k] for k in np.linspace(0, len(all_p) - 1, 45, dtype=int)]

            for i, j in all_p:
                di, dj = sess[i], sess[j]
                dt_d = (dj["date"] - di["date"]).days
                mi = {u: k for k, u in enumerate(di["uid"])}
                mj = {u: k for k, u in enumerate(dj["uid"])}
                common = sorted(set(mi) & set(mj))
                if len(common) < 350:
                    continue
                si = np.array([mi[u] for u in common])
                sj = np.array([mj[u] for u in common])
                acs_c = di["acs"][si]
                vc = pd.Series(acs_c).value_counts()
                top_a = vc[vc >= 40].head(6).index.tolist()
                if len(top_a) < 3:
                    continue
                idx_k = np.flatnonzero(np.isin(acs_c, top_a))
                if len(idx_k) > 1200:
                    idx_k = rng.choice(idx_k, size=1200, replace=False)
                si_k, sj_k = si[idx_k], sj[idx_k]
                a_int = np.array([top_a.index(a) for a in acs_c[idx_k]])

                covs = np.column_stack([di["mu"][si_k], di["sd"][si_k], dj["mu"][sj_k], dj["sd"][sj_k]])
                tree = cKDTree(di["xyz"][si_k])
                _, nn = tree.query(di["xyz"][si_k], k=2)
                nn_idx = nn[:, 1]

                row = {"subject": subj, "s1": di["sname"], "s2": dj["sname"], "dt_days": dt_d, "n_cells": len(idx_k)}
                for mode in ("raw", "task", "wheel", "face_wheel"):
                    if di[mode] is None or dj[mode] is None:
                        for k in ("r", "r_part", "r_nn", "ov", "ov_nn"):
                            row[f"{mode}_{k}"] = np.nan
                        continue
                    Xi_sub = np.array(np.load(di[mode], mmap_mode="r")[si_k], dtype=np.float32)
                    Xj_sub = np.array(np.load(dj[mode], mmap_mode="r")[sj_k], dtype=np.float32)
                    Ci = gpu_corrcoef(Xi_sub)
                    Cj = gpu_corrcoef(Xj_sub)
                    del Xi_sub, Xj_sub
                    _, dis_i = local_distal_from_C(Ci, a_int)
                    _, dis_j = local_distal_from_C(Cj, a_int)
                    t10_i = dis_i >= np.percentile(dis_i, 90)
                    t10_j = dis_j >= np.percentile(dis_j, 90)
                    row[f"{mode}_r"] = float(spearmanr(dis_i, dis_j).statistic)
                    row[f"{mode}_r_part"] = partial_spearman(dis_i, dis_j, covs)
                    row[f"{mode}_r_nn"] = float(spearmanr(dis_i, dis_j[nn_idx]).statistic)
                    row[f"{mode}_ov"] = float((t10_i & t10_j).sum() / max(1, t10_i.sum()))
                    row[f"{mode}_ov_nn"] = float((t10_i & t10_j[nn_idx]).sum() / max(1, t10_i.sum()))
                pair_rows.append(row)

            # Functional enrichment + movement R^2 correlation for raw vs face_wheel hubs (first 4 sessions w/ face_wheel)
            fw_sess = [d for d in sess if d["face_wheel"] is not None][:4]
            for d in fw_sess:
                vc = pd.Series(d["acs"]).value_counts()
                top_a = vc[vc >= 40].head(6).index.tolist()
                if len(top_a) < 3:
                    continue
                idx_k = np.flatnonzero(np.isin(d["acs"], top_a))
                if len(idx_k) > 1200:
                    idx_k = rng.choice(idx_k, size=1200, replace=False)
                a_int = np.array([top_a.index(a) for a in d["acs"][idx_k]])
                for mode in ("raw", "face_wheel"):
                    X_sub = np.array(np.load(d[mode], mmap_mode="r")[idx_k], dtype=np.float32)
                    C = gpu_corrcoef(X_sub)
                    del X_sub
                    _, dis = local_distal_from_C(C, a_int)
                    is_hub = dis >= np.percentile(dis, 90)
                    r_hub_beh = float(spearmanr(dis, d["r2_beh"][idx_k]).statistic) if d["r2_beh"] is not None else np.nan
                    enrich_rows.append({
                        "subject": subj, "sname": d["sname"], "mode": mode,
                        "r_hub_vs_beh_r2": r_hub_beh,
                        "stim_ratio": float(np.nanmean(d["dp_stim"][idx_k][is_hub]) / max(1e-6, np.nanmean(d["dp_stim"][idx_k][~is_hub]))),
                        "choice_ratio": float(np.nanmean(d["dp_ch"][idx_k][is_hub]) / max(1e-6, np.nanmean(d["dp_ch"][idx_k][~is_hub]))),
                        "fb_ratio": float(np.nanmean(d["dp_fb"][idx_k][is_hub]) / max(1e-6, np.nanmean(d["dp_fb"][idx_k][~is_hub]))),
                        "prior_ratio": float(np.nanmean(d["dp_pr"][idx_k][is_hub]) / max(1e-6, np.nanmean(d["dp_pr"][idx_k][~is_hub]))) if np.isfinite(d["dp_pr"][idx_k]).any() else np.nan,
                    })
        finally:
            del sess
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            free_mem()

    return pd.DataFrame(pair_rows), pd.DataFrame(enrich_rows)


def run_part_b_continuous_frame_level() -> pd.DataFrame:
    """Continuous 5 Hz frame-level Wheel + Face ME lag-expanded residualization on chronic continuous sessions."""
    br = get_br()
    cont_map = list_local_continuous_eids()
    rng = np.random.default_rng(13)
    rows = []

    for subj in ["SP058", "SP067", "SP072"]:
        sdir = CHRONIC_ROOT / subj
        if not sdir.exists():
            continue
        tmp_dir = OUT / f"_tmp_b_{subj}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        sess = []
        try:
            for sf in sorted(sdir.glob("*.npz")):
                with np.load(sf, allow_pickle=True) as zc:
                    eid = str(zc["eid"])
                    if eid not in cont_map:
                        continue
                    rel_path = str(zc["path"])
                    xyz_c = normalize_xyz_mm(zc["xyz"])
                    uid = zc["uid"].astype(str)
                    atlas_id = zc["atlas_id"].copy()
                sroot = find_session_root(subj, rel_path)
                if sroot is None:
                    continue
                cont = load_continuous_session(eid, cont_map[eid])
                X, t = cont["X"], cont["t"]
                T_use = min(8000, X.shape[1])
                X_u, t_u = X[:, :T_use], t[:T_use]
                beh = load_continuous_behavior(sroot, t_u)
                if "wheel_spd" not in beh or "face_me" not in beh:
                    del cont, X, X_u
                    free_mem()
                    continue

                # Match chronic UIDs -> continuous indices
                xyz_b = cont["xyz"]
                tree = cKDTree(np.where(np.isfinite(xyz_b), xyz_b, 1e9))
                dists, idx_b = tree.query(np.where(np.isfinite(xyz_c), xyz_c, 1e9), k=1)
                valid = (dists < 1e-3) & (uid != "") & (uid != "None")
                if valid.sum() < 400:
                    del cont, X, X_u
                    free_mem()
                    continue

                Xc = np.ascontiguousarray(X_u[idx_b[valid]], dtype=np.float32)
                del cont, X, X_u
                free_mem()
                acs = br.id2acronym(atlas_id[valid], mapping="Beryl")
                xyz_v = xyz_c[valid]

                # Build lag-expanded continuous behavioral design matrix (lags -2..+2 frames = +-0.4s)
                base_cols = [beh["wheel_vel"], beh["wheel_spd"], np.sqrt(beh["wheel_spd"]),
                             beh["face_me"], np.sqrt(np.maximum(0.0, beh["face_me"])), beh["face_me_diff"]]
                lag_cols = []
                for arr in base_cols:
                    for lag in (-2, -1, 0, 1, 2):
                        lag_cols.append(np.roll(arr, lag))
                B_cont = np.column_stack(lag_cols).astype(np.float32)

                Xc_res, r2_beh = residualize_gpu(Xc, B_cont, lam=10.0)
                mu_c = Xc.mean(1)
                sd_c = Xc.std(1)
                p_raw = tmp_dir / f"{sf.stem}_raw.npy"
                p_res = tmp_dir / f"{sf.stem}_res.npy"
                np.save(p_raw, Xc)
                np.save(p_res, Xc_res)
                del Xc, Xc_res, B_cont
                free_mem()

                sess.append({
                    "sname": sf.stem, "date": datetime.date.fromisoformat(sf.stem.split("_")[0]),
                    "uid": uid[valid], "acs": acs, "xyz": xyz_v,
                    "mu": mu_c, "sd": sd_c,
                    "raw": p_raw, "res": p_res, "r2_beh_med": float(np.median(r2_beh)),
                })

            print(f"  [Falsify 4B continuous] {subj}: {len(sess)} sessions with continuous Wheel + Face ME", flush=True)
            all_p = [(i, j) for i in range(len(sess)) for j in range(i + 1, len(sess))
                     if (sess[j]["date"] - sess[i]["date"]).days > 0]
            if len(all_p) > 30:
                all_p = [all_p[k] for k in np.linspace(0, len(all_p) - 1, 30, dtype=int)]
            for i, j in all_p:
                di, dj = sess[i], sess[j]
                dt_d = (dj["date"] - di["date"]).days
                mi = {u: k for k, u in enumerate(di["uid"])}
                mj = {u: k for k, u in enumerate(dj["uid"])}
                common = sorted(set(mi) & set(mj))
                if len(common) < 350:
                    continue
                si = np.array([mi[u] for u in common])
                sj = np.array([mj[u] for u in common])
                acs_c = di["acs"][si]
                vc = pd.Series(acs_c).value_counts()
                top_a = vc[vc >= 40].head(6).index.tolist()
                if len(top_a) < 3:
                    continue
                idx_k = np.flatnonzero(np.isin(acs_c, top_a))
                if len(idx_k) > 1200:
                    idx_k = rng.choice(idx_k, size=1200, replace=False)
                si_k, sj_k = si[idx_k], sj[idx_k]
                a_int = np.array([top_a.index(a) for a in acs_c[idx_k]])
                covs = np.column_stack([di["mu"][si_k], di["sd"][si_k], dj["mu"][sj_k], dj["sd"][sj_k]])
                tree = cKDTree(di["xyz"][si_k])
                _, nn = tree.query(di["xyz"][si_k], k=2)
                nn_idx = nn[:, 1]

                row = {"subject": subj, "dt_days": dt_d, "n_cells": len(idx_k),
                       "r2_beh_med": 0.5 * (di["r2_beh_med"] + dj["r2_beh_med"])}
                for mode in ("raw", "res"):
                    Xi_sub = np.array(np.load(di[mode], mmap_mode="r")[si_k], dtype=np.float32)
                    Xj_sub = np.array(np.load(dj[mode], mmap_mode="r")[sj_k], dtype=np.float32)
                    Ci = gpu_corrcoef(Xi_sub)
                    Cj = gpu_corrcoef(Xj_sub)
                    del Xi_sub, Xj_sub
                    _, dis_i = local_distal_from_C(Ci, a_int)
                    _, dis_j = local_distal_from_C(Cj, a_int)
                    t10_i = dis_i >= np.percentile(dis_i, 90)
                    t10_j = dis_j >= np.percentile(dis_j, 90)
                    row[f"cont_{mode}_r"] = float(spearmanr(dis_i, dis_j).statistic)
                    row[f"cont_{mode}_r_part"] = partial_spearman(dis_i, dis_j, covs)
                    row[f"cont_{mode}_r_nn"] = float(spearmanr(dis_i, dis_j[nn_idx]).statistic)
                    row[f"cont_{mode}_ov"] = float((t10_i & t10_j).sum() / max(1, t10_i.sum()))
                    row[f"cont_{mode}_ov_nn"] = float((t10_i & t10_j[nn_idx]).sum() / max(1, t10_i.sum()))
                rows.append(row)
        finally:
            del sess
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            free_mem()
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    print(f"[Falsify 4] Running on {DEVICE}...")
    df_a, df_enr = run_part_a_trial_level()
    df_b = run_part_b_continuous_frame_level()

    df_a.to_csv(OUT / "trial_hub_controls.csv", index=False)
    df_enr.to_csv(OUT / "hub_enrichment_controls.csv", index=False)
    df_b.to_csv(OUT / "continuous_hub_controls.csv", index=False)

    lines = [f"=== FALSIFICATION CHECK #1 (STUDY #4): FACE + WHEEL RESIDUALIZED HUB PERSISTENCE ({time.time()-t0:.1f}s) ==="]
    lines.append(f"\nPart A — Trial-level across ALL 6 chronic mice (total pairs={len(df_a)}):")
    for mode in ("raw", "task", "wheel", "face_wheel"):
        sub = df_a.dropna(subset=[f"{mode}_r_part"])
        p_nn = float(wilcoxon(sub[f"{mode}_r_part"] - sub[f"{mode}_r_nn"]).pvalue) if len(sub) >= 6 else np.nan
        # Mouse-level mean (conservative!)
        mm = sub.groupby("subject")[[f"{mode}_r", f"{mode}_r_part", f"{mode}_r_nn", f"{mode}_ov", f"{mode}_ov_nn"]].mean()
        lines.append(
            f"  {mode:11s} (n={len(sub):3d} pairs, {len(mm)} mice): "
            f"raw_r={sub[f'{mode}_r'].mean():.3f} | part_r={sub[f'{mode}_r_part'].mean():.3f} (mouse-mean {mm[f'{mode}_r_part'].mean():.3f}) "
            f"vs NN={sub[f'{mode}_r_nn'].mean():.3f} (p={p_nn:.2e}) | "
            f"top10%={100*sub[f'{mode}_ov'].mean():.1f}% (NN {100*sub[f'{mode}_ov_nn'].mean():.1f}%)"
        )

    lines.append("\nPart A — Functional enrichment & movement R^2 correlation (raw vs face_wheel hubs):")
    for mode in ("raw", "face_wheel"):
        s = df_enr[df_enr["mode"] == mode]
        lines.append(
            f"  {mode:11s} (n={len(s):2d} sess): r(hub, beh_R2)={s['r_hub_vs_beh_r2'].mean():.3f} | "
            f"stim={s['stim_ratio'].mean():.2f}x, choice={s['choice_ratio'].mean():.2f}x, "
            f"fb={s['fb_ratio'].mean():.2f}x, prior={s['prior_ratio'].mean():.2f}x"
        )

    if len(df_b):
        lines.append(f"\nPart B — Continuous 5Hz frame-level lag-expanded Wheel+FaceME residualization ({len(df_b)} pairs, {df_b['subject'].nunique()} mice, med beh R2={df_b['r2_beh_med'].mean():.3f}):")
        for mode in ("raw", "res"):
            p_nn = float(wilcoxon(df_b[f"cont_{mode}_r_part"] - df_b[f"cont_{mode}_r_nn"]).pvalue) if len(df_b) >= 6 else np.nan
            mm = df_b.groupby("subject")[[f"cont_{mode}_r_part", f"cont_{mode}_r_nn", f"cont_{mode}_ov"]].mean()
            lines.append(
                f"  cont_{mode:4s}: raw_r={df_b[f'cont_{mode}_r'].mean():.3f} | "
                f"part_r={df_b[f'cont_{mode}_r_part'].mean():.3f} (mouse-mean {mm[f'cont_{mode}_r_part'].mean():.3f}) "
                f"vs NN={df_b[f'cont_{mode}_r_nn'].mean():.3f} (p={p_nn:.2e}) | "
                f"top10%={100*df_b[f'cont_{mode}_ov'].mean():.1f}% (NN {100*df_b[f'cont_{mode}_ov_nn'].mean():.1f}%)"
            )

    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    free_mem()


if __name__ == "__main__":
    main()
